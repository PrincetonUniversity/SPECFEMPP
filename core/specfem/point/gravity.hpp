#pragma once

#include "specfem/datatype/simd.hpp"
#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::point {

/**
 * @brief Whether the field is the Cowling outer-core potential
 * \f$ \chi_G \f$ (\f$ \mathbf{u} = \nabla\chi_G \f$) instead of the default
 * acoustic potential (\f$ \mathbf{u} = \rho^{-1}\nabla\chi \f$).
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam Tags Point tags.
 */
template <specfem::element::gravity_tag GravityTag, typename Tags>
inline constexpr bool uses_cowling_potential =
    GravityTag == specfem::element::gravity_tag::cowling &&
    Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
    Tags::medium_tag == specfem::element::medium_tag::acoustic;

/**
 * @brief Background gravity coefficients at a quadrature point.
 *
 * The primary template carries no data: it is used when gravity is disabled
 * (@c GravityTag is @c none) or when the medium has no gravity terms. Loading
 * it and passing it to the @c medium_physics gravity functions is a no-op.
 *
 * With @c GravityTag::cowling in 3D, two specializations carry data:
 * - elastic: @c density_gravity (\f$ \rho\mathbf{g} \f$, 3 Cartesian
 *   components) and @c density_gravity_gradient
 *   (\f$ \rho\nabla\mathbf{g} \f$, xx, yy, zz, xy, xz, yz);
 * - acoustic: @c fluid_gravity
 *   (\f$ -\rho g/\kappa\,\hat{\mathbf{r}} \f$, 3 Cartesian components).
 *
 * @tparam Tags Point tags (dimension, medium, SIMD).
 * @tparam GravityTag Gravity approximation for this kernel instantiation.
 */
template <typename Tags, specfem::element::gravity_tag GravityTag>
struct gravity {
  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = false;
  /// @brief Whether the gravity body force needs the point stress.
  static constexpr bool force_uses_stress = false;
};

/**
 * @brief Cowling gravity coefficients at a 3D solid point.
 *
 * @tparam Tags Point tags of a 3D elastic medium.
 */
template <typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::elastic)
struct gravity<Tags, specfem::element::gravity_tag::cowling> {
  /// @brief SIMD wrapper for the point value type.
  using simd = specfem::datatype::simd<type_real, Tags::using_simd>;
  /// @brief Scalar or SIMD value type.
  using value_type = typename simd::datatype;

  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = true;
  /// @brief The solid body force \f$ \rho\nabla\mathbf{g}\,\mathbf{s} \f$
  /// needs only the displacement.
  static constexpr bool force_uses_stress = false;

  /// @brief Density times signed inward gravity \f$ \rho \mathbf{g} \f$,
  /// Cartesian components, kg/(m^2 s^2).
  value_type density_gravity[3] = {};
  /// @brief Density times gravity gradient \f$ \rho \nabla\mathbf{g} \f$ in
  /// xx, yy, zz, xy, xz, yz order, kg/(m^3 s^2).
  value_type density_gravity_gradient[6] = {};
};

/**
 * @brief Cowling gravity coefficients at a 3D fluid point.
 *
 * @tparam Tags Point tags of a 3D acoustic medium.
 */
template <typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
           Tags::medium_tag == specfem::element::medium_tag::acoustic)
struct gravity<Tags, specfem::element::gravity_tag::cowling> {
  /// @brief SIMD wrapper for the point value type.
  using simd = specfem::datatype::simd<type_real, Tags::using_simd>;
  /// @brief Scalar or SIMD value type.
  using value_type = typename simd::datatype;

  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = true;
  /// @brief The fluid body force \f$ \nabla\chi_G \cdot \mathbf{v} \f$
  /// needs the point stress.
  static constexpr bool force_uses_stress = true;

  /// @brief Fluid gravity vector
  /// \f$ -\rho g / \kappa \, \hat{\mathbf{r}} \f$, 1/m.
  value_type fluid_gravity[3] = {};
};

} // namespace specfem::point
