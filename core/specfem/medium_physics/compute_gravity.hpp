#pragma once

#include "specfem/element.hpp"
#include "specfem/medium/dim3/acoustic/gravity.hpp"
#include "specfem/medium/dim3/elastic/gravity.hpp"
#include "specfem/point/gravity.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::medium_physics {

/**
 * @brief Add the gravity stress to a point stress.
 *
 * No-op when the point carries no gravity data; otherwise forwards to the
 * medium-specific @c impl_compute_gravity_stress.
 *
 * @tparam PropertiesType Point properties type.
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 * @param properties Physical point material properties.
 * @param gravity Point gravity coefficients.
 * @param displacement Point displacement (or acoustic potential).
 * @param[in,out] stress Point stress.
 */
template <typename PropertiesType, typename Tags,
          specfem::element::gravity_tag GravityTag, typename DisplacementType,
          typename StressType>
KOKKOS_INLINE_FUNCTION void
compute_gravity_stress(const PropertiesType &properties,
                       const specfem::point::gravity<Tags, GravityTag> &gravity,
                       const DisplacementType &displacement,
                       StressType &stress) {
  if constexpr (specfem::point::gravity<Tags, GravityTag>::is_enabled) {
    impl_compute_gravity_stress(properties, gravity, displacement, stress);
  }
}

/**
 * @brief Add the gravity body force to a point acceleration.
 *
 * No-op when the point carries no gravity data; otherwise forwards to the
 * medium-specific @c impl_compute_gravity_force. Solids use the
 * displacement, fluids the stress (see @c point::gravity::force_uses_stress).
 *
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 * @tparam AccelerationType Point acceleration type.
 * @param factor Integration factor \f$ w\, J \f$.
 * @param gravity Point gravity coefficients.
 * @param displacement Point displacement.
 * @param stress Physical point stress.
 * @param[in,out] acceleration Point acceleration.
 */
template <typename Tags, specfem::element::gravity_tag GravityTag,
          typename FactorType, typename DisplacementType, typename StressType,
          typename AccelerationType>
KOKKOS_INLINE_FUNCTION void
compute_gravity_force(const FactorType &factor,
                      const specfem::point::gravity<Tags, GravityTag> &gravity,
                      const DisplacementType &displacement,
                      const StressType &stress,
                      AccelerationType &acceleration) {
  if constexpr (specfem::point::gravity<Tags, GravityTag>::is_enabled) {
    impl_compute_gravity_force(factor, gravity, displacement, stress,
                               acceleration);
  }
}

} // namespace specfem::medium_physics
