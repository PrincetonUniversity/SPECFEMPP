#pragma once

#include "specfem/element.hpp"
#include "specfem/point/gravity.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::medium_physics {

/**
 * @brief Cowling outer-core gravity projection
 * \f$ \mathbf{u} \cdot \mathbf{v} \f$.
 *
 * @tparam StressTensorType 1-by-3 fluid displacement/stress tensor.
 * @tparam VectorType Point vector type with three components.
 * @param stress_tensor Physical fluid stress tensor
 * \f$ T = \mathbf{u} = \rho^{-1}\nabla\chi - (\chi/\kappa)\mathbf{g} \f$.
 * @param fluid_gravity Fluid gravity vector
 * \f$ \mathbf{v} = -\rho g / \kappa\, \hat{\mathbf{r}} =
 * (\rho/\kappa)\mathbf{g} \f$.
 * @return \f$ \mathbf{u} \cdot \mathbf{v} \f$.
 */
template <typename StressTensorType, typename VectorType>
KOKKOS_FORCEINLINE_FUNCTION typename VectorType::value_type
cowling_fluid_gravity(const StressTensorType &stress_tensor,
                      const VectorType &fluid_gravity) {
  static_assert(StressTensorType::components == 1 &&
                    StressTensorType::dimensions == 3,
                "Cowling fluid gravity requires a 1-by-3 scalar gradient");
  return stress_tensor(0, 0) * fluid_gravity(0) +
         stress_tensor(0, 1) * fluid_gravity(1) +
         stress_tensor(0, 2) * fluid_gravity(2);
}

/**
 * @brief Cowling outer-core pressure.
 *
 * \f$ p = -\ddot\chi + \rho\,\mathbf{g}\cdot\mathbf{u}
 *      = -\ddot\chi + \kappa\,(\mathbf{u} \cdot \mathbf{v}) \f$
 * with \f$ \mathbf{v} = -\rho g/\kappa\,\hat{\mathbf{r}} \f$ and
 * \f$ \mathbf{u} = \rho^{-1}\nabla\chi - (\chi/\kappa)\mathbf{g} \f$.
 *
 * @tparam PropertiesType 3D acoustic point properties type.
 * @tparam ValueType Scalar or SIMD value type.
 * @tparam StressType 1-by-3 physical fluid stress type (\f$ T = \mathbf{u}
 * \f$).
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @param properties Physical point material properties.
 * @param chi_ddot Second time derivative \f$ \ddot\chi \f$.
 * @param stress Physical point stress \f$ T = \mathbf{u} \f$.
 * @param gravity Point gravity coefficients.
 * @return Pressure \f$ p \f$.
 */
template <typename PropertiesType, typename ValueType, typename StressType,
          typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_INLINE_FUNCTION ValueType cowling_pressure(
    const PropertiesType &properties, const ValueType &chi_ddot,
    const StressType &stress,
    const specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &gravity) {
  return -chi_ddot + properties.kappa() *
                         cowling_fluid_gravity(stress.T, gravity.fluid_gravity);
}

/**
 * @brief Cowling gravity stress for a 3D fluid point.
 *
 * Under neutral stratification (\f$ N^2 = 0 \f$),
 * \f$ \nabla(\ln\rho) = (\rho/\kappa)\mathbf{g} = \mathbf{v} \f$, so
 * \f$ \mathbf{u} = \nabla(\chi/\rho) = \rho^{-1}\nabla\chi -
 * (\chi/\kappa)\mathbf{g} = \rho^{-1}\nabla\chi - \chi\rho^{-1}\mathbf{v} \f$.
 *
 * @tparam PropertiesType 3D acoustic point properties type.
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @tparam DisplacementType Point acoustic potential type (1 component).
 * @tparam StressType Point stress type (1-by-3).
 * @param properties Physical point material properties.
 * @param gravity Point gravity coefficients.
 * @param displacement Acoustic potential \f$ \chi \f$.
 * @param[in,out] stress Stress to which \f$ -\chi\rho^{-1}\mathbf{v} \f$ is
 * added.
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
  stress.T(0, 0) -= factor * gravity.fluid_gravity(0);
  stress.T(0, 1) -= factor * gravity.fluid_gravity(1);
  stress.T(0, 2) -= factor * gravity.fluid_gravity(2);
}

/**
 * @brief Cowling outer-core body force
 * \f$ f\, \mathbf{u} \cdot \mathbf{v} \f$ for a 3D fluid point.
 *
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @tparam FactorType Integration factor type.
 * @tparam DisplacementType Point displacement type (unused for fluids).
 * @tparam StressType Point stress type (1-by-3).
 * @tparam AccelerationType Point acceleration type (1 component).
 * @param factor Integration factor \f$ w\, J \f$.
 * @param gravity Point gravity coefficients.
 * @param displacement Fluid potential (unused).
 * @param stress Physical point stress
 * \f$ T = \mathbf{u} = \rho^{-1}\nabla\chi - (\chi/\kappa)\mathbf{g} \f$.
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
