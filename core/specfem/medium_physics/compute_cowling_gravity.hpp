#pragma once

#include <Kokkos_Core.hpp>

namespace specfem::medium_physics {

/**
 * @brief Add the non-symmetric Cowling gravity stress to a solid stress.
 *
 * Adds \f$ T_{ij} \mathrel{+}= (\mathbf{s} \cdot \rho\mathbf{g})
 * \delta_{ij} - s_j \rho g_i \f$, written in SPECFEM++'s
 * \f$ F = T J \f$ convention where \f$ T(i, j) = \sigma_{j,i} \f$ in
 * SPECFEM3D_GLOBE notation.
 *
 * @tparam DisplacementType Point displacement type (3 components).
 * @tparam ValueType Scalar or SIMD value type.
 * @tparam StressType Point stress type with a 3-by-3 tensor @c T.
 * @param displacement Solid displacement \f$ \mathbf{s} \f$.
 * @param density_gravity Density-weighted gravity \f$ \rho \mathbf{g} \f$.
 * @param[in,out] stress Stress to which the gravity term is added.
 */
template <typename DisplacementType, typename ValueType, typename StressType>
KOKKOS_FORCEINLINE_FUNCTION void
add_cowling_gravity_stress(const DisplacementType &displacement,
                           const ValueType (&density_gravity)[3],
                           StressType &stress) {
  static_assert(DisplacementType::components == 3 &&
                    StressType::components == 3 && StressType::dimension == 3,
                "Cowling stress requires a 3-vector and a 3-by-3 tensor");
  const auto sx = displacement(0);
  const auto sy = displacement(1);
  const auto sz = displacement(2);
  const auto &g = density_gravity;
  stress.T(0, 0) += sy * g[1] + sz * g[2];
  stress.T(1, 1) += sx * g[0] + sz * g[2];
  stress.T(2, 2) += sx * g[0] + sy * g[1];
  stress.T(0, 1) -= sy * g[0];
  stress.T(1, 0) -= sx * g[1];
  stress.T(0, 2) -= sz * g[0];
  stress.T(2, 0) -= sx * g[2];
  stress.T(1, 2) -= sz * g[1];
  stress.T(2, 1) -= sy * g[2];
}

/**
 * @brief Add the Cowling gravity-gradient body force \f$ f\, H \mathbf{s} \f$
 * to a solid acceleration.
 *
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type (3 components).
 * @tparam ValueType Scalar or SIMD value type.
 * @tparam AccelerationType Point acceleration type (3 components).
 * @param factor Integration factor \f$ w\, J \f$.
 * @param displacement Solid displacement \f$ \mathbf{s} \f$.
 * @param gradient Density-weighted gravity gradient \f$ H \f$ in
 * xx, yy, zz, xy, xz, yz order.
 * @param[in,out] acceleration Acceleration to which the term is added.
 */
template <typename FactorType, typename DisplacementType, typename ValueType,
          typename AccelerationType>
KOKKOS_FORCEINLINE_FUNCTION void add_cowling_gravity_gradient(
    const FactorType &factor, const DisplacementType &displacement,
    const ValueType (&gradient)[6], AccelerationType &acceleration) {
  static_assert(DisplacementType::components == 3 &&
                    AccelerationType::components == 3,
                "Cowling body force requires two 3-component vectors");
  const auto sx = displacement(0);
  const auto sy = displacement(1);
  const auto sz = displacement(2);
  const auto &H = gradient;
  acceleration(0) += factor * (sx * H[0] + sy * H[3] + sz * H[4]);
  acceleration(1) += factor * (sx * H[3] + sy * H[1] + sz * H[5]);
  acceleration(2) += factor * (sx * H[4] + sy * H[5] + sz * H[2]);
}

/**
 * @brief Cowling outer-core gravity projection
 * \f$ \nabla\chi_G \cdot \mathbf{v} \f$.
 *
 * @tparam GradientType 1-by-3 tensor of physical scalar-potential derivatives.
 * @tparam ValueType Scalar or SIMD value type.
 * @param gradient Physical gradient \f$ \nabla\chi_G \f$.
 * @param fluid_gravity Fluid gravity vector
 * \f$ \mathbf{v} = -\rho g / \kappa\, \hat{\mathbf{r}} \f$.
 * @return \f$ \nabla\chi_G \cdot \mathbf{v} \f$.
 */
template <typename GradientType, typename ValueType>
KOKKOS_FORCEINLINE_FUNCTION ValueType cowling_fluid_gravity(
    const GradientType &gradient, const ValueType (&fluid_gravity)[3]) {
  static_assert(GradientType::components == 1 && GradientType::dimensions == 3,
                "Cowling fluid gravity requires a 1-by-3 scalar gradient");
  return gradient(0, 0) * fluid_gravity[0] + gradient(0, 1) * fluid_gravity[1] +
         gradient(0, 2) * fluid_gravity[2];
}

} // namespace specfem::medium_physics
