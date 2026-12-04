#pragma once

#include "specfem/assembly/fields/data_access/load_on_device.hpp"
#include "specfem/assembly/gravity/load_on_device.hpp"
#include "specfem/element.hpp"
#include "specfem/medium_physics/compute_stress.hpp"
#include "specfem/point.hpp"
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
 * @brief Base stress computation when Cowling acoustic potential scaling does
 * not apply.
 */
template <specfem::element::gravity_tag GravityTag, typename Tags,
          typename GradientPackType,
          std::enable_if_t<GravityTag == specfem::element::gravity_tag::none ||
                               !specfem::element::attributes<
                                   Tags::dimension_tag,
                                   Tags::medium_tag>::has_cowling_fluid_gravity,
                           int> = 0>
KOKKOS_INLINE_FUNCTION specfem::point::stress<Tags>
compute_stress(const specfem::point::properties<Tags> &properties,
               const GradientPackType &grad_pack) {
  return specfem::medium_physics::compute_stress<Tags>(
      properties, grad_pack.template get_du<Tags>());
}

/**
 * @brief Cowling outer-core stress uses \f$ \nabla\chi_G \f$ without
 * \f$ 1/\rho \f$.
 */
template <
    specfem::element::gravity_tag GravityTag, typename Tags,
    typename GradientPackType,
    std::enable_if_t<GravityTag == specfem::element::gravity_tag::cowling &&
                         specfem::element::attributes<
                             Tags::dimension_tag,
                             Tags::medium_tag>::has_cowling_fluid_gravity,
                     int> = 0>
KOKKOS_INLINE_FUNCTION specfem::point::stress<Tags>
compute_stress(const specfem::point::properties<Tags> & /*properties*/,
               const GradientPackType &grad_pack) {
  return specfem::point::stress<Tags>(grad_pack.du);
}

/**
 * @brief No-op solid Cowling gravity stress when disabled or non-solid medium.
 */
template <specfem::element::gravity_tag GravityTag, typename Tags,
          typename IndexType, typename FieldType, typename GravityContainer,
          std::enable_if_t<GravityTag == specfem::element::gravity_tag::none ||
                               !specfem::element::attributes<
                                   Tags::dimension_tag,
                                   Tags::medium_tag>::has_cowling_solid_gravity,
                           int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_gravity_stress(const IndexType & /*index*/, const FieldType & /*field*/,
                       const GravityContainer & /*gravity*/,
                       specfem::point::stress<Tags> & /*stress*/) {}

/**
 * @brief Add solid Cowling gravity stress to a 3D elastic point stress.
 */
template <
    specfem::element::gravity_tag GravityTag, typename Tags, typename IndexType,
    typename FieldType, typename GravityContainer,
    std::enable_if_t<GravityTag == specfem::element::gravity_tag::cowling &&
                         specfem::element::attributes<
                             Tags::dimension_tag,
                             Tags::medium_tag>::has_cowling_solid_gravity,
                     int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_gravity_stress(const IndexType &index, const FieldType &field,
                       const GravityContainer &gravity,
                       specfem::point::stress<Tags> &stress) {
  specfem::point::displacement<Tags> displacement;
  specfem::assembly::load_on_device(index, field, displacement);
  typename specfem::point::stress<Tags>::simd::datatype g[3];
  specfem::assembly::load_solid_gravity_on_device(index, field, gravity, g);
  add_cowling_gravity_stress(displacement, g, stress);
}

/**
 * @brief No-op solid Cowling body force when disabled or non-solid medium.
 */
template <specfem::element::gravity_tag GravityTag, typename Tags,
          typename IndexType, typename FieldType, typename GravityContainer,
          typename FactorType,
          std::enable_if_t<GravityTag == specfem::element::gravity_tag::none ||
                               !specfem::element::attributes<
                                   Tags::dimension_tag,
                                   Tags::medium_tag>::has_cowling_solid_gravity,
                           int> = 0>
KOKKOS_INLINE_FUNCTION void compute_solid_gravity_force(
    const IndexType & /*index*/, const FieldType & /*field*/,
    const GravityContainer & /*gravity*/, const FactorType & /*factor*/,
    specfem::point::acceleration<Tags> & /*accel*/) {}

/**
 * @brief Add the solid Cowling gravity-gradient body force to acceleration.
 */
template <
    specfem::element::gravity_tag GravityTag, typename Tags, typename IndexType,
    typename FieldType, typename GravityContainer, typename FactorType,
    std::enable_if_t<GravityTag == specfem::element::gravity_tag::cowling &&
                         specfem::element::attributes<
                             Tags::dimension_tag,
                             Tags::medium_tag>::has_cowling_solid_gravity,
                     int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_solid_gravity_force(const IndexType &index, const FieldType &field,
                            const GravityContainer &gravity,
                            const FactorType &factor,
                            specfem::point::acceleration<Tags> &acceleration) {
  specfem::point::displacement<Tags> displacement;
  specfem::assembly::load_on_device(index, field, displacement);
  typename specfem::point::stress<Tags>::simd::datatype gradient[6];
  specfem::assembly::load_solid_gravity_gradient_on_device(index, field,
                                                           gravity, gradient);
  add_cowling_gravity_gradient(factor, displacement, gradient, acceleration);
}

/**
 * @brief Load fluid gravity vector and evaluate
 * \f$ \nabla\chi_G \cdot \mathbf{v} \f$ for 3D acoustic Cowling elements.
 */
template <typename Tags, typename IndexType, typename FieldType,
          typename GravityContainer, typename GradientType>
KOKKOS_INLINE_FUNCTION
    typename specfem::datatype::simd<type_real, Tags::using_simd>::datatype
    compute_fluid_gravity_term(const IndexType &index, const FieldType &field,
                               const GravityContainer &gravity,
                               const GradientType &grad_chi) {
  typename specfem::datatype::simd<type_real, Tags::using_simd>::datatype
      vec[3];
  specfem::assembly::load_fluid_gravity_on_device(index, field, gravity, vec);
  return cowling_fluid_gravity(grad_chi, vec);
}

} // namespace specfem::medium_physics
