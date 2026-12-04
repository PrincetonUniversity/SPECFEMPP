#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/execution.hpp"
#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/mesh_entity.hpp"
#include "specfem/point.hpp"
#include "specfem/tags.hpp"
#include "stiffness_kernels.hpp"
#include <Kokkos_Core.hpp>
#include <limits>
#include <string>

namespace specfem::compute::impl {

/**
 * @brief Compute stiffness interaction for a single element-tag combination.
 *
 * Dispatches the appropriate stiffness kernel (gather or scatter) for all
 * elements matching the compile-time tag combination in Tags.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam Tags Compile-time tags (dimension, medium, property, attenuation,
 *              boundary, wavefield, and mpi)
 * @param assembly The assembly object containing the mesh
 * @param istep Current time step
 * @return Number of elements processed
 */
template <int NGLL, typename Tags>
int compute_stiffness_interaction_core(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int &istep) {

  constexpr auto medium_tag = Tags::medium_tag;
  constexpr auto property_tag = Tags::property_tag;
  constexpr auto boundary_tag = Tags::boundary_tag;
  constexpr auto attenuation_tag = Tags::attenuation_tag;
  constexpr auto dimension_tag = Tags::dimension_tag;
  constexpr auto mpi_tag = Tags::mpi_tag;

  const auto elements = assembly.element_types.get_elements_on_device(
      medium_tag, property_tag, attenuation_tag, boundary_tag, mpi_tag);

  const int nelements = elements.extent(0);

  if (nelements == 0)
    return 0;

  if (assembly.mesh.element_grid != NGLL) {
    throw std::runtime_error(
        "The number of GLL points in the mesh elements must match "
        "the template parameter NGLL.");
  }

  specfem::mesh_entity::element_grid<dimension_tag,
                                     specfem::mesh_entity::Grid<NGLL>>
      element_grid{};

  using ParallelConfig = typename gather_kernel<NGLL, Tags>::ParallelConfig;

  specfem::execution::ChunkedDomainIterator chunk(ParallelConfig(), elements,
                                                  element_grid);

  Kokkos::Profiling::pushRegion("Compute Stiffness Interaction");

  if constexpr ((Tags::boundary_tag == specfem::element::boundary_tag::stacey ||
                 Tags::boundary_tag == specfem::element::boundary_tag::
                                           composite_stacey_dirichlet) &&
                Tags::wavefield_tag ==
                    specfem::simulation::field_type::backward) {

    const auto &field =
        assembly.fields.template get_simulation_field<Tags::wavefield_tag>();
    const auto &boundary_values =
        assembly.boundary_values.template get_container<boundary_tag>();

    using PointAccelerationType =
        typename gather_kernel<NGLL, Tags>::PointAccelerationType;

    if (istep > 0) {
      const int boundary_istep = istep - 1;
      specfem::execution::for_all(
          "specfem::compute::compute_stiffness_interaction", chunk,
          KOKKOS_LAMBDA(
              const typename decltype(chunk)::base_index_type &iterator_index) {
            const auto index = iterator_index.get_index();
            PointAccelerationType acceleration;
            specfem::assembly::load_on_device(boundary_istep, index,
                                              boundary_values, acceleration);
            specfem::assembly::atomic_add_on_device(index, field, acceleration);
          });
    }

  } else {

    // Gather kernel uses more scratch but avoids atomics (~7% faster).
    // Scatter kernel uses less scratch via atomic accumulation.
    // Prefer level-0 (team shared memory); fall back to level-1
    // (global-memory scratch) when neither kernel fits in level 0. The same
    // level is passed to the policy and to the kernel so that every scratch
    // view is built on the level that was actually reserved.
    auto launch_with_gravity = [&]<specfem::element::gravity_tag GravityTag>() {
      using Gather = gather_kernel<NGLL, Tags, GravityTag>;
      using Scatter = scatter_kernel<NGLL, Tags, GravityTag>;

      auto launch = [&]<typename Kernel>(const int level) {
        Kernel{ assembly, istep, level }(chunk.set_scratch_size(
            level, Kokkos::PerTeam(Kernel::shmem_size())));
      };

      if (Gather::shmem_size() <= chunk.scratch_size_max(0)) {
        launch.template operator()<Gather>(0);
      } else if (Scatter::shmem_size() <= chunk.scratch_size_max(0)) {
        launch.template operator()<Scatter>(0);
      } else if (Gather::shmem_size() <= chunk.scratch_size_max(1)) {
        launch.template operator()<Gather>(1);
      } else if (Scatter::shmem_size() <= chunk.scratch_size_max(1)) {
        launch.template operator()<Scatter>(1);
      } else {
        throw std::runtime_error(
            "Not enough scratch memory for stiffness interaction kernels "
            "(gather needs " +
            std::to_string(Gather::shmem_size()) + " B, scatter needs " +
            std::to_string(Scatter::shmem_size()) + " B; level-0 max " +
            std::to_string(chunk.scratch_size_max(0)) + " B, level-1 max " +
            std::to_string(chunk.scratch_size_max(1)) + " B).");
      }
    };

    using attrs = specfem::element::attributes<dimension_tag, medium_tag>;
    if constexpr (attrs::has_cowling_solid_gravity ||
                  attrs::has_cowling_fluid_gravity) {
      if (assembly.gravity.is_enabled()) {
        launch_with_gravity
            .template operator()<specfem::element::gravity_tag::cowling>();
      } else {
        launch_with_gravity
            .template operator()<specfem::element::gravity_tag::none>();
      }
    } else {
      launch_with_gravity
          .template operator()<specfem::element::gravity_tag::none>();
    }
  }

  Kokkos::Profiling::popRegion();

  return nelements;
}

/**
 * @brief Compute stiffness interaction for one inner/outer element subset.
 *
 * Iterates all tag combinations for the medium and wavefield identified by
 * @p Tags, restricted to the inner or outer element
 * subset carried by `Tags::mpi_tag`.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam Tags Compile-time tags (dimension, medium, wavefield, mpi)
 * @param assembly The assembly object containing the mesh
 * @param istep Current time step
 * @return Number of elements updated in this inner/outer subset
 */
template <int NGLL, typename Tags>
int compute_stiffness_interaction(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int istep) {

  int elements_updated = 0;

  constexpr auto element_combinations =
      specfem::tag_dispatch::dimension_set<Tags::dimension_tag>{} *
      specfem::tag_dispatch::medium_set<Tags::medium_tag>{} *
      specfem::tag_dispatch::wavefield_set<Tags::wavefield_tag>{} *
      specfem::tag_dispatch::mpi_set<Tags::mpi_tag>{} *
      PROPERTY_SET(isotropic, anisotropic, isotropic_cosserat) *
      ATTENUATION_SET(none, constant_isotropic) *
      BOUNDARY_SET(none, stacey, acoustic_free_surface,
                   composite_stacey_dirichlet);

  auto compute_stiffness = [&]<typename ElementTags>() {
    // Append the wavefield tag, then the mpi (inner/outer) tag, to the
    // per-combo element tags before dispatching the kernel.
    elements_updated +=
        compute_stiffness_interaction_core<NGLL, ElementTags>(assembly, istep);
  };

  specfem::tag_dispatch::for_each(element_combinations, compute_stiffness);

  return elements_updated;
}

} // namespace specfem::compute::impl
