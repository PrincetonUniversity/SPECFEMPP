#pragma once

#include "specfem/element.hpp"
#include "specfem/point/gravity.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::medium_physics {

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

/**
 * @brief Cowling outer-core pressure.
 *
 * \f$ p = -\rho\,\ddot\chi_G + \rho\,\mathbf{g}\cdot\mathbf{u}
 *      = -\rho\,\ddot\chi_G + \kappa\,(\nabla\chi_G \cdot \mathbf{v}) \f$
 * with \f$ \mathbf{v} = -\rho g/\kappa\,\hat{\mathbf{r}} \f$.
 *
 * @tparam PropertiesType 3D acoustic point properties type (physical values).
 * @tparam ValueType Scalar or SIMD value type.
 * @tparam GradientType 1-by-3 tensor of physical potential derivatives.
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @param properties Physical point material properties.
 * @param chi_ddot Second time derivative \f$ \ddot\chi_G \f$.
 * @param gradient Physical gradient \f$ \nabla\chi_G \f$.
 * @param gravity Point gravity coefficients.
 * @return Pressure \f$ p \f$.
 */
template <typename PropertiesType, typename ValueType, typename GradientType,
          typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION ValueType cowling_pressure(
    const PropertiesType &properties, const ValueType &chi_ddot,
    const GradientType &gradient,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity) {
  return -properties.rho() * chi_ddot +
         properties.kappa() *
             cowling_fluid_gravity(gradient, gravity.fluid_gravity);
}

/**
 * @brief Effective properties of the Cowling outer-core potential.
 *
 * With \f$ \mathbf{u} = \nabla\chi_G \f$ the outer-core equation
 * \f$ (\rho/\kappa)\,\ddot\chi_G = \nabla\cdot\nabla\chi_G \f$ is the
 * default acoustic operator with \f$ \rho \to 1 \f$ and
 * \f$ \kappa \to \kappa/\rho \f$.
 *
 * @tparam PropertiesType 3D acoustic point properties type.
 * @param properties Physical point material properties.
 * @return Properties with \f$ \rho^{-1} = 1 \f$ and \f$ \kappa/\rho \f$.
 */
template <typename PropertiesType>
  requires(PropertiesType::dimension_tag ==
               specfem::element::dimension_tag::dim3 &&
           PropertiesType::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION PropertiesType
impl_effective_properties(const PropertiesType &properties) {
  PropertiesType effective = properties;
  effective.kappa() = properties.kappa() * properties.rho_inverse();
  effective.rho_inverse() = static_cast<type_real>(1.0);
  return effective;
}

/**
 * @brief No gravity stress for a 3D fluid point: the Cowling stress
 * \f$ \nabla\chi_G \f$ comes from the effective properties.
 *
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @tparam DisplacementType Point displacement type.
 * @tparam StressType Point stress type.
 */
template <typename PropertiesType, typename Tags, typename DisplacementType,
          typename StressType>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_stress(
    const PropertiesType &properties,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType &displacement, StressType &stress) {
  const auto factor = displacement(0) * properties.rho_inverse();
  stress.T(0, 0) -= factor * gravity.fluid_gravity[0];
  stress.T(0, 1) -= factor * gravity.fluid_gravity[1];
  stress.T(0, 2) -= factor * gravity.fluid_gravity[2];
}

template <typename Tags, typename DisplacementType, typename StressType>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_stress(
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        & /*gravity*/,
    const DisplacementType & /*displacement*/, StressType & /*stress*/) {}

/**
 * @brief Cowling outer-core body force
 * \f$ f\, \nabla\chi_G \cdot \mathbf{v} \f$ for a 3D fluid point.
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
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION void impl_compute_gravity_force(
    const FactorType &factor,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity,
    const DisplacementType & /*displacement*/, const StressType &stress,
    AccelerationType &acceleration) {
  acceleration(0) +=
      factor * cowling_fluid_gravity(stress.T, gravity.fluid_gravity);
}

} // namespace specfem::medium_physics
