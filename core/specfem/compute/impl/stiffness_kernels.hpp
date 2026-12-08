#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/boundary_conditions.hpp"
#include "specfem/chunk_element.hpp"
#include "specfem/datatype.hpp"
#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/execution.hpp"
#include "specfem/macros.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/parallel_configuration.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::compute::impl {

/// @brief Empty placeholder passed when a kernel has no gravity container.
struct NoGravity {};

/// @brief Bind the assembly gravity container by reference without copying
/// views (returns a static empty placeholder when GravityTag is none or dim2).
template <specfem::element::gravity_tag GravityTag,
          specfem::element::dimension_tag DimensionTag>
const auto &
gravity_ref(const specfem::assembly::assembly<DimensionTag> &assembly) {
  if constexpr (GravityTag == specfem::element::gravity_tag::cowling &&
                DimensionTag == specfem::element::dimension_tag::dim3) {
    return assembly.gravity;
  } else {
    static constexpr NoGravity none{};
    return none;
  }
}

/// @brief Recover physical stress T from stored stress integrand F = J * T *
/// dxi/dx.
template <typename PointStressType, typename StressIntegrandType,
          typename PointJacobianMatrixType>
KOKKOS_INLINE_FUNCTION PointStressType
recover_physical_stress(const StressIntegrandType &F,
                        const PointJacobianMatrixType &point_jacobian_matrix) {
  return PointStressType(
      F * specfem::algorithms::inverse(point_jacobian_matrix.tensor()) /
      point_jacobian_matrix.jacobian());
}

// ---------------------------------------------------------------------------
// Gather kernel: two-pass (gradient → store F, divergence → accumulate accel)
// Uses more shared memory than scatter but avoids atomic operations.
// ---------------------------------------------------------------------------

template <int NGLL, typename Tags,
          specfem::element::gravity_tag GravityTag =
              specfem::element::gravity_tag::none>
class gather_kernel {
public:
  constexpr static auto medium_tag = Tags::medium_tag;
  constexpr static auto property_tag = Tags::property_tag;
  constexpr static auto boundary_tag = Tags::boundary_tag;
  constexpr static auto attenuation_tag = Tags::attenuation_tag;
  constexpr static auto dimension_tag = Tags::dimension_tag;
  constexpr static int ngll = NGLL;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) ||               \
    defined(KOKKOS_ENABLE_SYCL)
  constexpr static bool using_simd = false;
#else
  constexpr static bool using_simd = true;
#endif

  using simd = specfem::datatype::simd<type_real, using_simd>;

  using ParallelConfig = specfem::parallel_configuration::default_chunk_config<
      Tags::dimension_tag, simd, Kokkos::DefaultExecutionSpace>;

  using ChunkFieldPackType = specfem::chunk_element::stiffness_field_pack<
      attenuation_tag, ParallelConfig::chunk_size, ngll, dimension_tag,
      medium_tag, using_simd>;

  using ChunkStressIntegrandType = specfem::chunk_element::stress_integrand<
      ParallelConfig::chunk_size, ngll, Tags::dimension_tag, Tags::medium_tag,
      Kokkos::DefaultExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>, using_simd>;

  using ElementQuadratureType = specfem::quadrature::lagrange_derivative<
      ngll, Tags::dimension_tag,
      Kokkos::DefaultExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using PointTags = specfem::tags::Tags<Tags::dimension_tag, Tags::medium_tag,
                                        Tags::property_tag,
                                        Tags::attenuation_tag, using_simd>;

  using PointBoundaryType =
      specfem::point::boundary<Tags::boundary_tag, Tags::dimension_tag,
                               using_simd>;
  using PointDisplacementType = specfem::point::displacement<PointTags>;
  using PointVelocityType = specfem::point::velocity<PointTags>;
  using PointAccelerationType = specfem::point::acceleration<PointTags>;
  using PointJacobianMatrixType =
      specfem::point::jacobian_matrix<Tags::dimension_tag, true, using_simd>;
  using PointPropertyType = specfem::point::properties<PointTags>;
  using PointFieldDerivativesType =
      specfem::point::field_derivatives<PointTags>;
  using PointStressType = specfem::point::stress<PointTags>;

  using GradientPackType = specfem::point::stiffness_gradient_pack<
      attenuation_tag, typename PointFieldDerivativesType::value_type>;

  using PointWeightsType = specfem::point::weights<Tags::dimension_tag>;

  constexpr static int ncomp =
      specfem::element::attributes<dimension_tag, medium_tag>::components;

  constexpr static bool has_cosserat_couple_stress =
      specfem::element::attributes<dimension_tag,
                                   medium_tag>::has_cosserat_couple_stress;

  using PointGravityType = specfem::point::gravity<PointTags, GravityTag>;

  constexpr static bool has_gravity = PointGravityType::is_enabled;

  using AssemblyType = specfem::assembly::assembly<Tags::dimension_tag>;

  /**
   * @brief Construct the kernel.
   *
   * @param assembly Assembly holding mesh, fields and material data
   * @param istep Current time step
   * @param scratch_level Kokkos scratch level on which the launch policy
   * reserved shmem_size() bytes per team; every scratch view is built from
   * this level.
   */
  gather_kernel(const AssemblyType &assembly, int istep, int scratch_level)
      : assembly_(assembly), istep_(istep), scratch_level_(scratch_level) {}

  static int shmem_size() {
    return ChunkFieldPackType::shmem_size() +
           ChunkStressIntegrandType::shmem_size() +
           ElementQuadratureType::shmem_size();
  }

  template <typename ChunkType> void operator()(ChunkType &chunk) const {
    const auto &mesh = assembly_.mesh;
    const auto &jacobian_matrix = assembly_.jacobian_matrix;
    const auto &properties = assembly_.properties;
    const auto &boundaries = assembly_.boundaries;
    const auto &attenuation = assembly_.attenuation;
    const auto &gravity = gravity_ref<GravityTag>(assembly_);
    const auto &field =
        assembly_.fields.template get_simulation_field<Tags::wavefield_tag>();
    const auto &boundary_values =
        assembly_.boundary_values.template get_container<boundary_tag>();
    const int istep = istep_;
    const int scratch_level = scratch_level_;

    specfem::execution::for_each_level(
        "specfem::compute::compute_stiffness_interaction::gather", chunk,
        KOKKOS_LAMBDA(
            const typename ChunkType::index_type &chunk_iterator_index) {
          const auto &chunk_index = chunk_iterator_index.get_index();
          const auto team = chunk_index.get_policy_index();

          ChunkFieldPackType field_pack(team.team_scratch(scratch_level));
          ElementQuadratureType lagrange_derivative(team, scratch_level);
          ChunkStressIntegrandType stress_integrand(team, scratch_level);

          specfem::assembly::load_on_device(team, mesh, lagrange_derivative);
          specfem::assembly::load_on_device(chunk_index, field, field_pack);

          team.team_barrier();

          specfem::algorithms::gradient(
              chunk_index, jacobian_matrix, lagrange_derivative, field_pack,
              [&](const auto &iterator_index,
                  const GradientPackType &grad_pack) {
                const auto &index = iterator_index.get_index();
                const auto &local_index = iterator_index.get_local_index();

                PointJacobianMatrixType point_jacobian_matrix;
                specfem::assembly::load_on_device(index, jacobian_matrix,
                                                  point_jacobian_matrix);

                PointPropertyType point_property;
                specfem::assembly::load_on_device(index, properties,
                                                  point_property);
                point_property =
                    specfem::medium_physics::effective_properties<GravityTag>(
                        point_property);

                PointDisplacementType point_displacement;
                specfem::assembly::load_on_device(index, field,
                                                  point_displacement);

                PointGravityType point_gravity;
                specfem::assembly::load_on_device(index, gravity,
                                                  point_gravity);

                auto point_stress =
                    specfem::medium_physics::compute_stress<PointTags>(
                        point_property, grad_pack.template get_du<PointTags>());

                specfem::medium_physics::compute_attenuation<PointTags>(
                    index, point_stress, grad_pack, attenuation);

                specfem::medium_physics::compute_cosserat_stress(
                    point_property, point_displacement, point_stress);

                specfem::medium_physics::compute_gravity_stress(
                    point_gravity, point_displacement, point_stress);

                stress_integrand.F(local_index) =
                    point_stress * point_jacobian_matrix;
              });

          team.team_barrier();

          specfem::algorithms::divergence(
              chunk_index, mesh.weights, lagrange_derivative,
              stress_integrand.F,
              [&](const auto &iterator_index,
                  const typename PointAccelerationType::value_type &result) {
                const auto &index = iterator_index.get_index();
                const auto &local_index = iterator_index.get_local_index();

                PointAccelerationType acceleration(result);
                acceleration *= static_cast<type_real>(-1.0);

                PointPropertyType point_property;
                specfem::assembly::load_on_device(index, properties,
                                                  point_property);
                point_property =
                    specfem::medium_physics::effective_properties<GravityTag>(
                        point_property);

                PointVelocityType velocity;
                specfem::assembly::load_on_device(index, field, velocity);

                PointBoundaryType point_boundary;
                specfem::assembly::load_on_device(index, boundaries,
                                                  point_boundary);

                PointWeightsType point_weights;
                specfem::assembly::load_on_device(index, mesh.weights,
                                                  point_weights);

                PointJacobianMatrixType point_jacobian_matrix;
                specfem::assembly::load_on_device(index, jacobian_matrix,
                                                  point_jacobian_matrix);

                const auto factor =
                    point_weights.product() * point_jacobian_matrix.jacobian();

                specfem::medium_physics::compute_damping_force<decltype(factor),
                                                               PointTags>(
                    factor, point_property, velocity, acceleration);

                // The stress is not in scope after the divergence; recover it
                // from F (the scatter kernel adds this term in pass 1).
                if constexpr (has_gravity) {
                  PointDisplacementType point_displacement;
                  specfem::assembly::load_on_device(index, field,
                                                    point_displacement);
                  PointGravityType point_gravity;
                  specfem::assembly::load_on_device(index, gravity,
                                                    point_gravity);
                  specfem::medium_physics::compute_gravity_force(
                      factor, point_gravity, point_displacement,
                      recover_physical_stress<PointStressType>(
                          stress_integrand.F(local_index),
                          point_jacobian_matrix),
                      acceleration);
                }

                // Recover physical stress T from stored stress integrand F.
                // F[i][k] = J*(T[i][0]*xix + T[i][1]*xiz) for k=0,
                //            J*(T[i][0]*gammax + T[i][1]*gammaz) for k=1.
                // Inverting: T[i][0] = F[i][0]*gammaz - F[i][1]*xiz
                //            T[i][1] = -F[i][0]*gammax + F[i][1]*xix
                if constexpr (has_cosserat_couple_stress) {
                  const auto T_recovered =
                      recover_physical_stress<PointStressType>(
                          stress_integrand.F(local_index),
                          point_jacobian_matrix);

                  // acceleration is already negated;
                  // compute_cosserat_couple_stress accumulates positively, so
                  // subtract delta to stay consistent.
                  PointAccelerationType cosserat_delta;
                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    cosserat_delta(icomp) = static_cast<type_real>(0);
                  specfem::medium_physics::compute_cosserat_couple_stress(
                      point_property, factor, T_recovered, cosserat_delta);
                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    acceleration(icomp) -= cosserat_delta(icomp);
                }

                specfem::boundary_conditions::apply_boundary_conditions(
                    point_boundary, point_property, velocity, acceleration);

                if (Tags::wavefield_tag ==
                    specfem::simulation::field_type::forward) {
                  specfem::assembly::store_on_device(istep, index, acceleration,
                                                     boundary_values);
                }

                specfem::assembly::atomic_add_on_device(index, field,
                                                        acceleration);
              });
        });
  }

private:
  const AssemblyType &assembly_;
  int istep_;
  int scratch_level_;
};

// ---------------------------------------------------------------------------
// Scatter kernel: single-pass with atomic accumulation into acceleration
// scratch. Uses less shared memory than gather but has atomic operation
// overhead.
// ---------------------------------------------------------------------------

template <int NGLL, typename Tags,
          specfem::element::gravity_tag GravityTag =
              specfem::element::gravity_tag::none>
class scatter_kernel {
public:
  constexpr static auto medium_tag = Tags::medium_tag;
  constexpr static auto property_tag = Tags::property_tag;
  constexpr static auto boundary_tag = Tags::boundary_tag;
  constexpr static auto attenuation_tag = Tags::attenuation_tag;
  constexpr static auto dimension_tag = Tags::dimension_tag;
  constexpr static int ngll = NGLL;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) ||               \
    defined(KOKKOS_ENABLE_SYCL)
  constexpr static bool using_simd = false;
#else
  constexpr static bool using_simd = true;
#endif

  using simd = specfem::datatype::simd<type_real, using_simd>;

  using ParallelConfig = specfem::parallel_configuration::default_chunk_config<
      Tags::dimension_tag, simd, Kokkos::DefaultExecutionSpace>;

  using ChunkFieldPackType = specfem::chunk_element::stiffness_field_pack<
      attenuation_tag, ParallelConfig::chunk_size, ngll, dimension_tag,
      medium_tag, using_simd>;

  using ChunkAccelerationType = specfem::chunk_element::acceleration<
      ParallelConfig::chunk_size, ngll, dimension_tag, medium_tag, using_simd>;

  using ElementQuadratureType = specfem::quadrature::lagrange_derivative<
      ngll, Tags::dimension_tag,
      Kokkos::DefaultExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using PointTags = specfem::tags::Tags<Tags::dimension_tag, Tags::medium_tag,
                                        Tags::property_tag,
                                        Tags::attenuation_tag, using_simd>;

  using PointBoundaryType =
      specfem::point::boundary<Tags::boundary_tag, Tags::dimension_tag,
                               using_simd>;
  using PointDisplacementType = specfem::point::displacement<PointTags>;
  using PointVelocityType = specfem::point::velocity<PointTags>;
  using PointAccelerationType = specfem::point::acceleration<PointTags>;
  using PointJacobianMatrixType =
      specfem::point::jacobian_matrix<Tags::dimension_tag, true, using_simd>;
  using PointPropertyType = specfem::point::properties<PointTags>;
  using PointFieldDerivativesType =
      specfem::point::field_derivatives<PointTags>;
  using PointStressType = specfem::point::stress<PointTags>;

  using GradientPackType = specfem::point::stiffness_gradient_pack<
      attenuation_tag, typename PointFieldDerivativesType::value_type>;

  using PointWeightsType = specfem::point::weights<Tags::dimension_tag>;

  constexpr static int ncomp =
      specfem::element::attributes<dimension_tag, medium_tag>::components;

  constexpr static bool has_cosserat_couple_stress =
      specfem::element::attributes<dimension_tag,
                                   medium_tag>::has_cosserat_couple_stress;

  using PointGravityType = specfem::point::gravity<PointTags, GravityTag>;

  constexpr static bool has_gravity = PointGravityType::is_enabled;

  using AssemblyType = specfem::assembly::assembly<Tags::dimension_tag>;

  /**
   * @brief Construct the kernel.
   *
   * @param assembly Assembly holding mesh, fields and material data
   * @param istep Current time step
   * @param scratch_level Kokkos scratch level on which the launch policy
   * reserved shmem_size() bytes per team; every scratch view is built from
   * this level.
   */
  scatter_kernel(const AssemblyType &assembly, int istep, int scratch_level)
      : assembly_(assembly), istep_(istep), scratch_level_(scratch_level) {}

  static int shmem_size() {
    return ChunkFieldPackType::shmem_size() +
           ChunkAccelerationType::shmem_size() +
           ElementQuadratureType::shmem_size();
  }

  template <typename ChunkType> void operator()(ChunkType &chunk) const {
    const auto &mesh = assembly_.mesh;
    const auto &jacobian_matrix = assembly_.jacobian_matrix;
    const auto &properties = assembly_.properties;
    const auto &boundaries = assembly_.boundaries;
    const auto &attenuation = assembly_.attenuation;
    const auto &gravity = gravity_ref<GravityTag>(assembly_);
    const auto &field =
        assembly_.fields.template get_simulation_field<Tags::wavefield_tag>();
    const auto &boundary_values =
        assembly_.boundary_values.template get_container<boundary_tag>();
    const int istep = istep_;
    const int scratch_level = scratch_level_;

    specfem::execution::for_each_level(
        "specfem::compute::compute_stiffness_interaction::scatter", chunk,
        KOKKOS_LAMBDA(
            const typename ChunkType::index_type &chunk_iterator_index) {
          const auto &chunk_index = chunk_iterator_index.get_index();
          const auto team = chunk_index.get_policy_index();

          ChunkFieldPackType field_pack(team.team_scratch(scratch_level));
          ElementQuadratureType lagrange_derivative(team, scratch_level);
          ChunkAccelerationType scratch_acc(team.team_scratch(scratch_level));

          // Kokkos scratch is NOT zero-initialized — explicit init pass
          specfem::execution::for_each_level(
              chunk_index.get_iterator(), [&](const auto &iterator_index) {
                const auto &local_index = iterator_index.get_local_index();
                for (int icomp = 0; icomp < ncomp; ++icomp)
                  scratch_acc(local_index, icomp) = static_cast<type_real>(0);
              });

          specfem::assembly::load_on_device(team, mesh, lagrange_derivative);
          specfem::assembly::load_on_device(chunk_index, field, field_pack);

          team.team_barrier();

          specfem::algorithms::gradient(
              chunk_index, jacobian_matrix, lagrange_derivative, field_pack,
              [&](const auto &iterator_index,
                  const GradientPackType &grad_pack) {
                const auto &index = iterator_index.get_index();
                const auto &local_index = iterator_index.get_local_index();

                PointJacobianMatrixType point_jacobian_matrix;
                specfem::assembly::load_on_device(index, jacobian_matrix,
                                                  point_jacobian_matrix);

                PointPropertyType point_property;
                specfem::assembly::load_on_device(index, properties,
                                                  point_property);
                point_property =
                    specfem::medium_physics::effective_properties<GravityTag>(
                        point_property);

                PointWeightsType point_weights;
                specfem::assembly::load_on_device(index, mesh.weights,
                                                  point_weights);

                PointDisplacementType point_displacement;
                specfem::assembly::load_on_device(index, field,
                                                  point_displacement);

                PointGravityType point_gravity;
                specfem::assembly::load_on_device(index, gravity,
                                                  point_gravity);

                auto point_stress =
                    specfem::medium_physics::compute_stress<PointTags>(
                        point_property, grad_pack.template get_du<PointTags>());

                specfem::medium_physics::compute_attenuation<PointTags>(
                    index, point_stress, grad_pack, attenuation);

                specfem::medium_physics::compute_cosserat_stress(
                    point_property, point_displacement, point_stress);

                specfem::medium_physics::compute_gravity_stress(
                    point_gravity, point_displacement, point_stress);

                const auto F = point_stress * point_jacobian_matrix;

                specfem::algorithms::impl::scattered_divergence(
                    F, local_index, point_weights.product(),
                    lagrange_derivative, scratch_acc);

                // A force that needs the stress is accumulated here, where the
                // stress is in scope (negated, like the divergence).
                if constexpr (PointGravityType::force_uses_stress) {
                  PointAccelerationType gravity_force;
                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    gravity_force(icomp) = static_cast<type_real>(0);

                  specfem::medium_physics::compute_gravity_force(
                      point_weights.product() *
                          point_jacobian_matrix.jacobian(),
                      point_gravity, point_displacement, point_stress,
                      gravity_force);

                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    Kokkos::atomic_add(&scratch_acc(local_index, icomp),
                                       -gravity_force(icomp));
                }

                if constexpr (has_cosserat_couple_stress) {
                  PointAccelerationType cosserat_delta;
                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    cosserat_delta(icomp) = static_cast<type_real>(0);

                  specfem::medium_physics::compute_cosserat_couple_stress(
                      point_property,
                      point_weights.product() *
                          point_jacobian_matrix.jacobian(),
                      point_stress, cosserat_delta);

                  for (int icomp = 0; icomp < ncomp; ++icomp)
                    Kokkos::atomic_add(&scratch_acc(local_index, icomp),
                                       cosserat_delta(icomp));
                }
              });

          team.team_barrier();

          specfem::execution::for_each_level(
              chunk_index.get_iterator(), [&](const auto &iterator_index) {
                const auto &index = iterator_index.get_index();
                const auto &local_index = iterator_index.get_local_index();

                PointAccelerationType acceleration;
                for (int icomp = 0; icomp < ncomp; ++icomp)
                  acceleration(icomp) = -scratch_acc(local_index, icomp);

                PointPropertyType point_property;
                specfem::assembly::load_on_device(index, properties,
                                                  point_property);
                point_property =
                    specfem::medium_physics::effective_properties<GravityTag>(
                        point_property);

                PointVelocityType velocity;
                specfem::assembly::load_on_device(index, field, velocity);

                PointBoundaryType point_boundary;
                specfem::assembly::load_on_device(index, boundaries,
                                                  point_boundary);

                PointWeightsType point_weights;
                specfem::assembly::load_on_device(index, mesh.weights,
                                                  point_weights);

                specfem::point::jacobian_matrix<dimension_tag, true, using_simd>
                    point_jacobian_matrix;
                specfem::assembly::load_on_device(index, jacobian_matrix,
                                                  point_jacobian_matrix);

                const auto factor =
                    point_weights.product() * point_jacobian_matrix.jacobian();

                specfem::medium_physics::compute_damping_force<decltype(factor),
                                                               PointTags>(
                    factor, point_property, velocity, acceleration);

                // A force that needs only the displacement is added here,
                // without atomics.
                if constexpr (has_gravity &&
                              !PointGravityType::force_uses_stress) {
                  PointDisplacementType point_displacement;
                  specfem::assembly::load_on_device(index, field,
                                                    point_displacement);
                  PointGravityType point_gravity;
                  specfem::assembly::load_on_device(index, gravity,
                                                    point_gravity);
                  specfem::medium_physics::compute_gravity_force(
                      factor, point_gravity, point_displacement,
                      PointStressType{}, acceleration);
                }

                specfem::boundary_conditions::apply_boundary_conditions(
                    point_boundary, point_property, velocity, acceleration);

                if (Tags::wavefield_tag ==
                    specfem::simulation::field_type::forward) {
                  specfem::assembly::store_on_device(istep, index, acceleration,
                                                     boundary_values);
                }

                specfem::assembly::atomic_add_on_device(index, field,
                                                        acceleration);
              });
        });
  }

private:
  const AssemblyType &assembly_;
  int istep_;
  int scratch_level_;
};

} // namespace specfem::compute::impl
