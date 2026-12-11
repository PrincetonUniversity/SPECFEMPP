#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/element.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/point.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::compute::impl {

/**
 * @brief Recover physical stress T from the stored stress integrand
 * \f$ F = J\, T\, \partial\xi/\partial x \f$.
 *
 * @tparam PointStressType Point stress type to build.
 * @tparam StressIntegrandType Stored stress integrand type.
 * @tparam PointJacobianMatrixType Point Jacobian matrix type.
 * @param F Stress integrand at the point.
 * @param point_jacobian_matrix Jacobian matrix at the point.
 * @return Physical point stress.
 */
template <typename PointStressType, typename StressIntegrandType,
          typename PointJacobianMatrixType>
KOKKOS_INLINE_FUNCTION PointStressType
recover_physical_stress(const StressIntegrandType &F,
                        const PointJacobianMatrixType &point_jacobian_matrix) {
  return PointStressType(
      F * specfem::algorithms::inverse(point_jacobian_matrix.tensor()) /
      point_jacobian_matrix.jacobian());
}

/**
 * @brief Gather kernel, after the divergence: add the gravity body force.
 *
 * Loads the displacement and gravity at the point and, for forces that need
 * it, recovers the stress from @p F. No-op without gravity.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam PointTags Point tags.
 * @param index Point index.
 * @param field Simulation field.
 * @param mesh Assembly mesh holding the GLL coordinates.
 * @param gravity Gravity container from @c assembly::kernel_gravity.
 * @param factor Integration factor \f$ w\, J \f$.
 * @param F Stress integrand at the point.
 * @param point_jacobian_matrix Jacobian matrix at the point.
 * @param[in,out] acceleration Negated divergence at the point.
 */
template <specfem::element::gravity_tag GravityTag, typename PointTags,
          typename IndexType, typename FieldType, typename MeshType,
          typename GravityContainer, typename FactorType,
          typename StressIntegrandType, typename PointJacobianMatrixType,
          typename AccelerationType>
KOKKOS_INLINE_FUNCTION void
add_gravity_force(const IndexType &index, const FieldType &field,
                  const MeshType &mesh, const GravityContainer &gravity,
                  const FactorType &factor, const StressIntegrandType &F,
                  const PointJacobianMatrixType &point_jacobian_matrix,
                  AccelerationType &acceleration) {
  using PointGravityType = specfem::point::gravity<PointTags, GravityTag>;
  using PointStressType = specfem::point::stress<PointTags>;
  if constexpr (PointGravityType::is_enabled) {
    specfem::point::displacement<PointTags> displacement;
    specfem::assembly::load_on_device(index, field, displacement);
    PointGravityType point_gravity;
    specfem::assembly::load_on_device(index, mesh, gravity, point_gravity);
    if constexpr (PointGravityType::force_uses_stress) {
      specfem::medium_physics::compute_gravity_force(
          factor, point_gravity, displacement,
          recover_physical_stress<PointStressType>(F, point_jacobian_matrix),
          acceleration);
    } else {
      specfem::medium_physics::compute_gravity_force(
          factor, point_gravity, displacement, PointStressType{}, acceleration);
    }
  }
}

/**
 * @brief Scatter kernel, while the stress is in scope: accumulate gravity
 * body forces that need the stress (fluids).
 *
 * The force is subtracted, because the scratch accumulator is negated
 * afterwards like the divergence. No-op for forces that need only the
 * displacement; see add_gravity_force_without_stress.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam PointTags Point tags.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 * @tparam LocalIndexType Chunk-local point index type.
 * @tparam ScratchType Scratch acceleration accumulator type.
 * @param factor Integration factor \f$ w\, J \f$.
 * @param point_gravity Point gravity coefficients.
 * @param displacement Point displacement.
 * @param stress Physical point stress.
 * @param local_index Chunk-local point index.
 * @param[in,out] scratch_acc Scratch acceleration accumulator.
 */
template <specfem::element::gravity_tag GravityTag, typename PointTags,
          typename FactorType, typename DisplacementType, typename StressType,
          typename LocalIndexType, typename ScratchType>
KOKKOS_INLINE_FUNCTION void accumulate_gravity_force_with_stress(
    const FactorType &factor,
    const specfem::point::gravity<PointTags, GravityTag> &point_gravity,
    const DisplacementType &displacement, const StressType &stress,
    const LocalIndexType &local_index, ScratchType &scratch_acc) {
  if constexpr (specfem::point::gravity<PointTags,
                                        GravityTag>::force_uses_stress) {
    specfem::point::acceleration<PointTags> gravity_force;
    constexpr int ncomp = decltype(gravity_force)::components;
    for (int icomp = 0; icomp < ncomp; ++icomp)
      gravity_force(icomp) = static_cast<type_real>(0);

    specfem::medium_physics::compute_gravity_force(
        factor, point_gravity, displacement, stress, gravity_force);

    for (int icomp = 0; icomp < ncomp; ++icomp)
      Kokkos::atomic_add(&scratch_acc(local_index, icomp),
                         -gravity_force(icomp));
  }
}

/**
 * @brief Scatter kernel, after the accumulation: add gravity body forces
 * that need only the displacement (solids), without atomics.
 *
 * No-op without gravity and for forces that need the stress; see
 * accumulate_gravity_force_with_stress.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam PointTags Point tags.
 * @param index Point index.
 * @param field Simulation field.
 * @param mesh Assembly mesh holding the GLL coordinates.
 * @param gravity Gravity container from @c assembly::kernel_gravity.
 * @param factor Integration factor \f$ w\, J \f$.
 * @param[in,out] acceleration Point acceleration.
 */
template <specfem::element::gravity_tag GravityTag, typename PointTags,
          typename IndexType, typename FieldType, typename MeshType,
          typename GravityContainer, typename FactorType,
          typename AccelerationType>
KOKKOS_INLINE_FUNCTION void add_gravity_force_without_stress(
    const IndexType &index, const FieldType &field, const MeshType &mesh,
    const GravityContainer &gravity, const FactorType &factor,
    AccelerationType &acceleration) {
  using PointGravityType = specfem::point::gravity<PointTags, GravityTag>;
  if constexpr (PointGravityType::is_enabled &&
                !PointGravityType::force_uses_stress) {
    specfem::point::displacement<PointTags> displacement;
    specfem::assembly::load_on_device(index, field, displacement);
    PointGravityType point_gravity;
    specfem::assembly::load_on_device(index, mesh, gravity, point_gravity);
    specfem::medium_physics::compute_gravity_force(
        factor, point_gravity, displacement,
        specfem::point::stress<PointTags>{}, acceleration);
  }
}

} // namespace specfem::compute::impl
