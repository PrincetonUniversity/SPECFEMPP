#pragma once

#include "specfem/element.hpp"
#include "specfem/point/gravity.hpp"
#include "specfem/point/properties.hpp"
#include "specfem/point/stress.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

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

// ---------------------------------------------------------------------------
// Compile-time gravity-dispatched hooks (analogous to compute_attenuation.hpp)
// ---------------------------------------------------------------------------

/**
 * @brief Effective material properties for the stiffness, mass and
 * boundary terms.
 *
 * With Cowling gravity the outer-core field is \f$ \chi_G \f$ with
 * \f$ \mathbf{u} = \nabla\chi_G \f$ (SPECFEM3D_GLOBE), so its equation
 * \f$ (\rho/\kappa)\,\ddot\chi_G = \nabla\cdot\nabla\chi_G \f$ is the
 * default acoustic operator with \f$ \rho \to 1 \f$ and
 * \f$ \kappa \to \kappa/\rho \f$. Passing these effective properties to
 * the unchanged acoustic functions gives the stress \f$ \nabla\chi_G \f$,
 * the mass \f$ \rho/\kappa \f$ and the Stacey coefficient \f$ 1/c \f$.
 * Other media, and runs without gravity, get the properties unchanged.
 *
 * Use the physical properties for source injection and pressure recovery.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam PropertiesType Point properties type (provides @c dimension_tag
 * and @c medium_tag).
 * @param properties Physical point material properties.
 * @return Properties for the stiffness, mass and boundary terms.
 */
template <specfem::element::gravity_tag GravityTag, typename PropertiesType>
KOKKOS_INLINE_FUNCTION PropertiesType
effective_properties(const PropertiesType &properties) {
  if constexpr (specfem::point::uses_cowling_potential<GravityTag,
                                                       PropertiesType>) {
    PropertiesType effective = properties;
    effective.kappa() = properties.kappa() * properties.rho_inverse();
    effective.rho_inverse() = static_cast<type_real>(1.0);
    return effective;
  } else {
    return properties;
  }
}

/**
 * @brief No-op gravity stress when the point carries no gravity data or the
 * medium has no gravity stress (the Cowling fluid stress
 * \f$ \nabla\chi_G \f$ comes from effective_properties).
 *
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 */
template <typename Tags, specfem::element::gravity_tag GravityTag,
          typename DisplacementType, typename StressType>
  requires(!specfem::point::gravity<Tags, GravityTag>::is_enabled ||
           Tags::medium_tag != specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void compute_gravity_stress(
    const specfem::point::gravity<Tags, GravityTag> & /*gravity*/,
    const DisplacementType & /*displacement*/, StressType & /*stress*/) {}

/**
 * @brief Add the Cowling gravity stress to a 3D solid point stress.
 *
 * @tparam Tags Point tags of a 3D elastic medium.
 * @tparam DisplacementType Point displacement type (3 components).
 * @tparam StressType Point stress type (3-by-3).
 * @param gravity Point gravity coefficients.
 * @param displacement Solid displacement \f$ \mathbf{s} \f$.
 * @param[in,out] stress Stress to which the gravity term is added.
 */
template <typename Tags, typename DisplacementType, typename StressType>
  requires(Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void compute_gravity_stress(
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, StressType &stress) {
  add_cowling_gravity_stress(displacement, gravity.density_gravity, stress);
}

/**
 * @brief No-op gravity body force when the point carries no gravity data.
 *
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 * @tparam AccelerationType Point acceleration type.
 */
template <typename Tags, specfem::element::gravity_tag GravityTag,
          typename FactorType, typename DisplacementType, typename StressType,
          typename AccelerationType>
  requires(!specfem::point::gravity<Tags, GravityTag>::is_enabled)
KOKKOS_INLINE_FUNCTION void compute_gravity_force(
    const FactorType & /*factor*/,
    const specfem::point::gravity<Tags, GravityTag> & /*gravity*/,
    const DisplacementType & /*displacement*/, const StressType & /*stress*/,
    AccelerationType & /*acceleration*/) {}

/**
 * @brief Add the Cowling gravity-gradient body force
 * \f$ f\, \rho\nabla\mathbf{g}\, \mathbf{s} \f$ to a 3D solid point.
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
  requires(Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_INLINE_FUNCTION void compute_gravity_force(
    const FactorType &factor,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, const StressType & /*stress*/,
    AccelerationType &acceleration) {
  add_cowling_gravity_gradient(factor, displacement,
                               gravity.density_gravity_gradient, acceleration);
}

/**
 * @brief Add the Cowling outer-core body force
 * \f$ f\, \nabla\chi_G \cdot \mathbf{v} \f$ to a 3D fluid point.
 *
 * The gradient is taken from the physical point stress, so both stiffness
 * kernels build the term from the same quantity.
 *
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type (unused for fluids).
 * @tparam StressType Point stress type (1-by-3).
 * @tparam AccelerationType Point acceleration type (1 component).
 * @param factor Integration factor \f$ w\, J \f$.
 * @param gravity Point gravity coefficients.
 * @param displacement Fluid potential (unused).
 * @param stress Physical point stress \f$ T = \nabla\chi_G \f$.
 * @param[in,out] acceleration Acceleration to which the term is added.
 */
template <typename Tags, typename FactorType, typename DisplacementType,
          typename StressType, typename AccelerationType>
  requires(Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION void compute_gravity_force(
    const FactorType &factor,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType & /*displacement*/, const StressType &stress,
    AccelerationType &acceleration) {
  acceleration(0) +=
      factor * cowling_fluid_gravity(stress.T, gravity.fluid_gravity);
}

} // namespace specfem::medium_physics
