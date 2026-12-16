#pragma once

#include "specfem/datatype/simd.hpp"
#include "specfem/enums.hpp"
#include "specfem/macros.hpp"
#include "specfem/setup.hpp"
#include "specfem/utilities.hpp"
#include <Kokkos_Core.hpp>
#include <boost/preprocessor.hpp>
#include <sstream>
#include <string>
#include <type_traits>

namespace specfem::medium_container::gravity {

/**
 * @brief Stored gravity values of one quadrature point.
 *
 * Point counterpart of @ref data_container: holds the values the element-wise
 * gravity container stores at a GLL point, in the same order. Specialized for
 * each (medium, gravity) combination that carries gravity terms.
 *
 * @tparam DimensionTag Spatial dimension.
 * @tparam MediumTag Medium owning the point.
 * @tparam GravityTag Gravity approximation.
 * @tparam UseSIMD Whether the values are SIMD vectors.
 * @see POINT_CONTAINER macro for generated storage and access functions.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::gravity_tag GravityTag, bool UseSIMD,
          typename Enable = void>
struct point_container;

/**
 * @brief Stored Cowling gravity coefficients of a 3D elastic point.
 *
 * Holds \f$ b = \rho g / r \f$ (@c g_over_r) and
 * \f$ d = \rho (g' - g/r) / r^2 \f$ (@c slope_over_r2).
 *
 * @tparam UseSIMD Whether the values are SIMD vectors.
 */
template <bool UseSIMD>
struct point_container<specfem::element::dimension_tag::dim3,
                       specfem::element::medium_tag::elastic,
                       specfem::element::gravity_tag::cowling, UseSIMD> {
  /// @brief SIMD wrapper for the point value type.
  using simd = specfem::datatype::simd<type_real, UseSIMD>;
  /// @brief Scalar or SIMD value type.
  using value_type = typename simd::datatype;

  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;
  constexpr static auto medium_tag = specfem::element::medium_tag::elastic;
  constexpr static auto gravity_tag = specfem::element::gravity_tag::cowling;

  POINT_CONTAINER(g_over_r, slope_over_r2)
};

/**
 * @brief Stored Cowling gravity coefficient of a 3D acoustic point.
 *
 * Holds \f$ -\rho g / (\kappa r) \f$ (@c factor_over_r).
 *
 * @tparam UseSIMD Whether the values are SIMD vectors.
 */
template <bool UseSIMD>
struct point_container<specfem::element::dimension_tag::dim3,
                       specfem::element::medium_tag::acoustic,
                       specfem::element::gravity_tag::cowling, UseSIMD> {
  /// @brief SIMD wrapper for the point value type.
  using simd = specfem::datatype::simd<type_real, UseSIMD>;
  /// @brief Scalar or SIMD value type.
  using value_type = typename simd::datatype;

  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;
  constexpr static auto medium_tag = specfem::element::medium_tag::acoustic;
  constexpr static auto gravity_tag = specfem::element::gravity_tag::cowling;

  POINT_CONTAINER(factor_over_r)
};

} // namespace specfem::medium_container::gravity
