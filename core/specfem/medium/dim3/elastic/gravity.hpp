#pragma once

#include "specfem/element.hpp"
#include "specfem/point/gravity.hpp"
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
 * @brief Cowling gravity stress for a 3D solid point.
 *
 * @tparam Tags Point tags of a 3D elastic medium.
 * @tparam DisplacementType Point displacement type (3 components).
 * @tparam StressType Point stress type (3-by-3).
 * @param gravity Point gravity coefficients.
 * @param displacement Solid displacement \f$ \mathbf{s} \f$.
 * @param[in,out] stress Stress to which the gravity term is added.
 */
template <typename Tags, typename DisplacementType, typename StressType>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_stress(
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, StressType &stress) {
  add_cowling_gravity_stress(displacement, gravity.density_gravity, stress);
}

template <typename PropertiesType, typename Tags, typename DisplacementType,
          typename StressType>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_stress(
    const PropertiesType & /*properties*/,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, StressType &stress) {
  add_cowling_gravity_stress(displacement, gravity.density_gravity, stress);
}

/**
 * @brief Cowling gravity-gradient body force
 * \f$ f\, \rho\nabla\mathbf{g}\, \mathbf{s} \f$ for a 3D solid point.
 *
 * @tparam Tags Point tags of a 3D elastic medium.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type (3 components).
 * @tparam StressType Point stress type (unused for solids).
 * @tparam AccelerationType Point acceleration type (3 components).
 * @param factor Integration factor \f$ w\, J \f$.
 * @param gravity Point gravity coefficients.
 * @param displacement Solid displacement \f$ \mathbf{s} \f$.
 * @param stress Physical point stress (unused).
 * @param[in,out] acceleration Acceleration to which the term is added.
 */
template <typename Tags, typename FactorType, typename DisplacementType,
          typename StressType, typename AccelerationType>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_force(
    const FactorType &factor,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, const StressType & /*stress*/,
    AccelerationType &acceleration) {
  add_cowling_gravity_gradient(factor, displacement,
                               gravity.density_gravity_gradient, acceleration);
}

} // namespace specfem::medium_physics
