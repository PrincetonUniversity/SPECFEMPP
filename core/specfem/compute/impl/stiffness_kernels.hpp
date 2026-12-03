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

// ---------------------------------------------------------------------------
// Gather kernel: two-pass (gradient → store F, divergence → accumulate accel)
// Uses more shared memory than scatter but avoids atomic operations.
// ---------------------------------------------------------------------------

template <int NGLL, typename Tags> class gather_kernel {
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
    const auto gravity = [&]() {
      if constexpr (dimension_tag == specfem::element::dimension_tag::dim3) {
        return assembly_.gravity;
      } else {
        return 0;
      }
    }();
    const bool gravity_enabled = [&]() {
      if constexpr (dimension_tag == specfem::element::dimension_tag::dim3) {
        return assembly_.gravity.is_enabled();
      } else {
        return false;
      }
    }();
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
          (void)gravity;
          (void)gravity_enabled;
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

                const auto field_derivatives =
                    grad_pack.template get_du<PointTags>();

                const auto field_derivatives_velocity =
                    grad_pack.template get_dv<PointTags>();

                PointDisplacementType point_displacement;
                specfem::assembly::load_on_device(index, field,
                                                  point_displacement);

                auto point_stress = [&]() {
                  if constexpr (dimension_tag ==
                                    specfem::element::dimension_tag::dim3 &&
                                medium_tag ==
                                    specfem::element::medium_tag::acoustic) {
                    if (gravity_enabled) {
                      // Cowling outer-core potential: u = grad(chi_G), so the
                      // stiffness integrand uses grad(chi_G) without 1/rho.
                      return PointStressType(field_derivatives.du);
                    }
                  }
                  return specfem::medium_physics::compute_stress<PointTags>(
                      point_property, field_derivatives);
                }();

                specfem::medium_physics::compute_attenuation<PointTags>(
                    index, point_stress, grad_pack, attenuation);

                specfem::medium_physics::compute_cosserat_stress(
                    point_property, point_displacement, point_stress);

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::elastic &&
                              property_tag != specfem::element::property_tag::
                                                  isotropic_cosserat) {
                  if (gravity_enabled) {
                    typename simd::datatype g[3];
                    specfem::assembly::load_solid_gravity_on_device(
                        index, field, gravity, g);
                    const auto sx = point_displacement(0);
                    const auto sy = point_displacement(1);
                    const auto sz = point_displacement(2);
                    // Non-symmetric Cowling gravity stress G(s, g) in
                    // SPECFEM++'s F = T * J convention (T(i, j) = sigma_{j,i}
                    // in SPECFEM3D_GLOBE notation).
                    point_stress.T(0, 0) += sy * g[1] + sz * g[2];
                    point_stress.T(1, 1) += sx * g[0] + sz * g[2];
                    point_stress.T(2, 2) += sx * g[0] + sy * g[1];
                    point_stress.T(0, 1) -= sy * g[0];
                    point_stress.T(1, 0) -= sx * g[1];
                    point_stress.T(0, 2) -= sz * g[0];
                    point_stress.T(2, 0) -= sx * g[2];
                    point_stress.T(1, 2) -= sz * g[1];
                    point_stress.T(2, 1) -= sy * g[2];
                  }
                }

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

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::elastic &&
                              property_tag != specfem::element::property_tag::
                                                  isotropic_cosserat) {
                  if (gravity_enabled) {
                    PointDisplacementType point_displacement;
                    specfem::assembly::load_on_device(index, field,
                                                      point_displacement);
                    typename simd::datatype H[6];
                    specfem::assembly::load_solid_gravity_gradient_on_device(
                        index, field, gravity, H);
                    const auto sx = point_displacement(0);
                    const auto sy = point_displacement(1);
                    const auto sz = point_displacement(2);
                    acceleration(0) +=
                        factor * (sx * H[0] + sy * H[3] + sz * H[4]);
                    acceleration(1) +=
                        factor * (sx * H[3] + sy * H[1] + sz * H[5]);
                    acceleration(2) +=
                        factor * (sx * H[4] + sy * H[5] + sz * H[2]);
                  }
                }

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::acoustic) {
                  if (gravity_enabled) {
                    const PointStressType T_recovered(
                        stress_integrand.F(local_index) *
                        specfem::algorithms::inverse(
                            point_jacobian_matrix.tensor()) /
                        point_jacobian_matrix.jacobian());
                    typename simd::datatype vec[3];
                    specfem::assembly::load_fluid_gravity_on_device(
                        index, field, gravity, vec);
                    acceleration(0) += factor * (T_recovered.T(0, 0) * vec[0] +
                                                 T_recovered.T(0, 1) * vec[1] +
                                                 T_recovered.T(0, 2) * vec[2]);
                  }
                }

                // Recover physical stress T from stored stress integrand F.
                // F[i][k] = J*(T[i][0]*xix + T[i][1]*xiz) for k=0,
                //            J*(T[i][0]*gammax + T[i][1]*gammaz) for k=1.
                // Inverting: T[i][0] = F[i][0]*gammaz - F[i][1]*xiz
                //            T[i][1] = -F[i][0]*gammax + F[i][1]*xix
                if constexpr (has_cosserat_couple_stress) {
                  PointStressType T_recovered =
                      stress_integrand.F(local_index) *
                      specfem::algorithms::inverse(
                          point_jacobian_matrix.tensor()) /
                      point_jacobian_matrix.jacobian();
                  // divide by jacobian to match the behavior of multiplication
                  // by a PointJacobianMatrixType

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

template <int NGLL, typename Tags> class scatter_kernel {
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
    const auto gravity = [&]() {
      if constexpr (dimension_tag == specfem::element::dimension_tag::dim3) {
        return assembly_.gravity;
      } else {
        return 0;
      }
    }();
    const bool gravity_enabled = [&]() {
      if constexpr (dimension_tag == specfem::element::dimension_tag::dim3) {
        return assembly_.gravity.is_enabled();
      } else {
        return false;
      }
    }();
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
          (void)gravity;
          (void)gravity_enabled;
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

                PointWeightsType point_weights;
                specfem::assembly::load_on_device(index, mesh.weights,
                                                  point_weights);

                const auto field_derivatives =
                    grad_pack.template get_du<PointTags>();

                const auto field_derivatives_velocity =
                    grad_pack.template get_dv<PointTags>();

                PointDisplacementType point_displacement;
                specfem::assembly::load_on_device(index, field,
                                                  point_displacement);

                auto point_stress = [&]() {
                  if constexpr (dimension_tag ==
                                    specfem::element::dimension_tag::dim3 &&
                                medium_tag ==
                                    specfem::element::medium_tag::acoustic) {
                    if (gravity_enabled) {
                      return PointStressType(field_derivatives.du);
                    }
                  }
                  return specfem::medium_physics::compute_stress<PointTags>(
                      point_property, field_derivatives);
                }();

                specfem::medium_physics::compute_attenuation<PointTags>(
                    index, point_stress, grad_pack, attenuation);

                specfem::medium_physics::compute_cosserat_stress(
                    point_property, point_displacement, point_stress);

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::elastic &&
                              property_tag != specfem::element::property_tag::
                                                  isotropic_cosserat) {
                  if (gravity_enabled) {
                    typename simd::datatype g[3];
                    specfem::assembly::load_solid_gravity_on_device(
                        index, field, gravity, g);
                    const auto sx = point_displacement(0);
                    const auto sy = point_displacement(1);
                    const auto sz = point_displacement(2);
                    point_stress.T(0, 0) += sy * g[1] + sz * g[2];
                    point_stress.T(1, 1) += sx * g[0] + sz * g[2];
                    point_stress.T(2, 2) += sx * g[0] + sy * g[1];
                    point_stress.T(0, 1) -= sy * g[0];
                    point_stress.T(1, 0) -= sx * g[1];
                    point_stress.T(0, 2) -= sz * g[0];
                    point_stress.T(2, 0) -= sx * g[2];
                    point_stress.T(1, 2) -= sz * g[1];
                    point_stress.T(2, 1) -= sy * g[2];
                  }
                }

                const auto F = point_stress * point_jacobian_matrix;

                specfem::algorithms::impl::scattered_divergence(
                    F, local_index, point_weights.product(),
                    lagrange_derivative, scratch_acc);

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::acoustic) {
                  if (gravity_enabled) {
                    typename simd::datatype vec[3];
                    specfem::assembly::load_fluid_gravity_on_device(
                        index, field, gravity, vec);
                    const auto factor = point_weights.product() *
                                        point_jacobian_matrix.jacobian();
                    const auto grav =
                        factor * (field_derivatives.du(0, 0) * vec[0] +
                                  field_derivatives.du(0, 1) * vec[1] +
                                  field_derivatives.du(0, 2) * vec[2]);
                    // scratch_acc is negated in pass 2, so subtract grav here.
                    Kokkos::atomic_add(&scratch_acc(local_index, 0), -grav);
                  }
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

                if constexpr (dimension_tag ==
                                  specfem::element::dimension_tag::dim3 &&
                              medium_tag ==
                                  specfem::element::medium_tag::elastic &&
                              property_tag != specfem::element::property_tag::
                                                  isotropic_cosserat) {
                  if (gravity_enabled) {
                    PointDisplacementType point_displacement;
                    specfem::assembly::load_on_device(index, field,
                                                      point_displacement);
                    typename simd::datatype H[6];
                    specfem::assembly::load_solid_gravity_gradient_on_device(
                        index, field, gravity, H);
                    const auto sx = point_displacement(0);
                    const auto sy = point_displacement(1);
                    const auto sz = point_displacement(2);
                    acceleration(0) +=
                        factor * (sx * H[0] + sy * H[3] + sz * H[4]);
                    acceleration(1) +=
                        factor * (sx * H[3] + sy * H[1] + sz * H[5]);
                    acceleration(2) +=
                        factor * (sx * H[4] + sy * H[5] + sz * H[2]);
                  }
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
