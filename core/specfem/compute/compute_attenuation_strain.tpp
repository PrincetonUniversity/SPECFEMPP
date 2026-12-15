#pragma once

#include "compute_attenuation_strain.hpp"
#include "specfem/algorithms.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/chunk_element.hpp"
#include "specfem/execution.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/mesh_entity.hpp"
#include "specfem/parallel_configuration.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <stdexcept>

template <int NGLL, typename Tags, typename FieldType>
void specfem::compute::impl::compute_attenuation_strain(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const FieldType &field) {

  constexpr auto dimension_tag = Tags::dimension_tag;
  constexpr auto medium_tag = Tags::medium_tag;
  constexpr auto property_tag = Tags::property_tag;
  constexpr auto attenuation_tag = Tags::attenuation_tag;

  const auto elements = assembly.element_types.get_elements_on_device(
      medium_tag, property_tag, attenuation_tag);

  if (elements.extent(0) == 0) {
    return;
  }

  if (assembly.mesh.element_grid != NGLL) {
    throw std::runtime_error("The number of GLL points in the mesh elements "
                             "must match the template parameter NGLL.");
  }

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
  constexpr bool using_simd = false;
#else
  constexpr bool using_simd = true;
#endif

  using simd = specfem::datatype::simd<type_real, using_simd>;
  using ParallelConfig = specfem::parallel_configuration::default_chunk_config<
      dimension_tag, simd, Kokkos::DefaultExecutionSpace>;

  using ChunkElementFieldType = specfem::chunk_element::displacement<
      ParallelConfig::chunk_size, NGLL, dimension_tag, medium_tag, using_simd>;

  using ElementQuadratureType = specfem::quadrature::lagrange_derivative<
      NGLL, dimension_tag, Kokkos::DefaultExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using PointTags = specfem::tags::Tags<dimension_tag, medium_tag, property_tag,
                                        attenuation_tag, using_simd>;

  using PointFieldDerivativesType =
      specfem::point::field_derivatives<PointTags>;

  const auto &mesh = assembly.mesh;
  const auto &jacobian_matrix = assembly.jacobian_matrix;
  const auto &attenuation = assembly.attenuation;

  const int scratch_size = ChunkElementFieldType::shmem_size() +
                           ElementQuadratureType::shmem_size();

  specfem::mesh_entity::element_grid<dimension_tag,
                                     specfem::mesh_entity::Grid<NGLL>>
      element_grid{};

  specfem::execution::ChunkedDomainIterator chunk(ParallelConfig(), elements,
                                                  element_grid);

  specfem::execution::for_each_level(
      "specfem::compute::compute_attenuation_strain",
      chunk.set_scratch_size(0, Kokkos::PerTeam(scratch_size)),
      KOKKOS_LAMBDA(
          const typename decltype(chunk)::index_type &chunk_iterator_index) {
        const auto &chunk_index = chunk_iterator_index.get_index();
        const auto team = chunk_index.get_policy_index();
        ChunkElementFieldType element_field(team.team_scratch(0));
        ElementQuadratureType lagrange_derivative(team);
        specfem::assembly::load_on_device(team, mesh, lagrange_derivative);
        specfem::assembly::load_on_device(chunk_index, field, element_field);
        team.team_barrier();

        specfem::algorithms::gradient(
            chunk_index, jacobian_matrix, lagrange_derivative, element_field,
            [&](const auto &iterator_index,
                const typename PointFieldDerivativesType::value_type &du) {
              specfem::medium_physics::compute_attenuation_strain<PointTags>(
                  iterator_index.get_index(), PointFieldDerivativesType(du),
                  attenuation);
            });
      });

  Kokkos::fence();
}
