#pragma once

#include "specfem/element_coupling.hpp"
#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::point {

/**
 * @brief Gravity data of a point on a conforming interface.
 *
 * The primary template carries no data: it is used when the self element
 * has no gravity (@c GravityTag is @c none) or when the interface has no
 * boundary-gravity term. Loading it and passing it to
 * `specfem::medium_physics::compute_gravity_coupling` is a no-op.
 *
 * With @c gravity_tag::cowling, the 3D elastic-acoustic specialization
 * carries the boundary factor of the solid traction.
 *
 * @tparam DimensionTag Spatial dimension.
 * @tparam InterfaceTag Interface type; its self medium receives the term.
 * @tparam GravityTag Gravity approximation of the self element.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::gravity_tag GravityTag>
struct interface_gravity {
  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = false;
};

/**
 * @brief Cowling boundary factor at a point on the solid side of a 3D
 * fluid-solid face.
 */
template <>
struct interface_gravity<
    specfem::element::dimension_tag::dim3,
    specfem::element_coupling::interface_tag::elastic_acoustic,
    specfem::element::gravity_tag::cowling> {
  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = true;

  /// @brief Signed outer-core density times gravity at the boundary,
  /// kg/(m^2 s^2); see `specfem::assembly::Gravity::solid_boundary_factor`.
  type_real gravity_factor = 0;

  /// @brief Zero boundary factor.
  KOKKOS_INLINE_FUNCTION interface_gravity() = default;

  /**
   * @brief Construct from a boundary factor.
   * @param gravity_factor_ Signed density times gravity at the boundary.
   */
  KOKKOS_INLINE_FUNCTION interface_gravity(const type_real gravity_factor_)
      : gravity_factor(gravity_factor_) {}
};

} // namespace specfem::point
