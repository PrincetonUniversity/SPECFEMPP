#pragma once

#include "specfem/enums.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;

/**
 * @brief 2D assemblies carry no gravity.
 *
 * Present so every assembly has a @c gravity member; it holds no data and is
 * never enabled.
 */
template <> struct Gravity<specfem::element::dimension_tag::dim2> {
  /// @brief Spatial dimension.
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;

  /// @brief Always false: 2D simulations have no gravity.
  KOKKOS_INLINE_FUNCTION bool is_enabled() const { return false; }
};

} // namespace specfem::assembly
