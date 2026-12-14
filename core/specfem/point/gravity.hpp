#pragma once

#include "specfem/datatype.hpp"
#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/medium_container/point_gravity.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::point {

/**
 * @brief Background gravity terms at a quadrature point.
 *
 * The primary template carries no data: it is used when gravity is disabled
 * (@c GravityTag is @c none) or when the medium has no gravity terms. Loading
 * it and passing it to the @c medium_physics gravity functions is a no-op.
 *
 * With @c GravityTag::cowling in 3D, two specializations carry data:
 * - elastic: @c density_gravity (\f$ \rho\mathbf{g} \f$) and
 *   @c density_gravity_gradient (\f$ \rho\nabla\mathbf{g} \f$);
 * - acoustic: @c fluid_gravity (\f$ -\rho g/\kappa\,\hat{\mathbf{r}} \f$).
 *
 * Each specialization is built from the values stored in the gravity
 * container (@c stored_type) and the position of the point.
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
 * @brief Cowling gravity terms at a 3D solid point.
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
  /// @brief Values stored in the gravity container at this point.
  using stored_type = specfem::medium_container::gravity::point_container<
      Tags::dimension_tag, Tags::medium_tag,
      specfem::element::gravity_tag::cowling, Tags::using_simd>;
  /// @brief Cartesian vector at the point.
  using vector_type =
      specfem::datatype::VectorPointViewType<type_real, 3, Tags::using_simd>;
  /// @brief Cartesian second-order tensor at the point.
  using tensor_type =
      specfem::datatype::TensorPointViewType<type_real, 3, 3, Tags::using_simd>;

  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = true;
  /// @brief The solid body force \f$ \rho\nabla\mathbf{g}\,\mathbf{s} \f$
  /// needs only the displacement.
  static constexpr bool force_uses_stress = false;

  /// @brief Density times signed inward gravity \f$ \rho \mathbf{g} \f$,
  /// Cartesian components, kg/(m^2 s^2).
  vector_type density_gravity;
  /// @brief Density times gravity gradient \f$ \rho \nabla\mathbf{g} \f$
  /// (symmetric), kg/(m^3 s^2).
  tensor_type density_gravity_gradient;

  /// @brief Zero gravity terms.
  KOKKOS_INLINE_FUNCTION gravity() = default;

  /**
   * @brief Build the gravity terms from the stored coefficients.
   *
   * With stored \f$ b \f$ and \f$ d \f$ and position \f$ \mathbf{x} \f$,
   * \f$ \rho\mathbf{g} = b\,\mathbf{x} \f$ and
   * \f$ \rho\nabla\mathbf{g} = b\,\mathbf{I} + d\,\mathbf{x}\mathbf{x}^T \f$.
   *
   * @param stored Coefficients stored in the gravity container.
   * @param position Cartesian position of the point, m.
   */
  KOKKOS_INLINE_FUNCTION gravity(const stored_type &stored,
                                 const vector_type &position) {
    const value_type b = stored.g_over_r();
    const value_type d = stored.slope_over_r2();
    for (int i = 0; i < 3; ++i) {
      density_gravity(i) = b * position(i);
      const value_type dx = d * position(i);
      density_gravity_gradient(i, i) = b + dx * position(i);
      // Fill both triangles from one product so the tensor is exactly
      // symmetric.
      for (int j = i + 1; j < 3; ++j) {
        const value_type off_diagonal = dx * position(j);
        density_gravity_gradient(i, j) = off_diagonal;
        density_gravity_gradient(j, i) = off_diagonal;
      }
    }
  }
};

/**
 * @brief Cowling gravity terms at a 3D fluid point.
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
  /// @brief Values stored in the gravity container at this point.
  using stored_type = specfem::medium_container::gravity::point_container<
      Tags::dimension_tag, Tags::medium_tag,
      specfem::element::gravity_tag::cowling, Tags::using_simd>;
  /// @brief Cartesian vector at the point.
  using vector_type =
      specfem::datatype::VectorPointViewType<type_real, 3, Tags::using_simd>;

  /// @brief Whether this point carries gravity data.
  static constexpr bool is_enabled = true;
  /// @brief The fluid body force \f$ \mathbf{u} \cdot \mathbf{v} \f$
  /// needs the point stress \f$ T = \mathbf{u} \f$.
  static constexpr bool force_uses_stress = true;

  /// @brief Fluid gravity vector
  /// \f$ -\rho g / \kappa \, \hat{\mathbf{r}} \f$, 1/m.
  vector_type fluid_gravity;

  /// @brief Zero gravity terms.
  KOKKOS_INLINE_FUNCTION gravity() = default;

  /**
   * @brief Build the fluid gravity vector from the stored coefficient.
   *
   * The vector is the stored \f$ -\rho g / (\kappa r) \f$ times the position.
   *
   * @param stored Coefficient stored in the gravity container.
   * @param position Cartesian position of the point, m.
   */
  KOKKOS_INLINE_FUNCTION gravity(const stored_type &stored,
                                 const vector_type &position) {
    const value_type factor = stored.factor_over_r();
    for (int i = 0; i < 3; ++i) {
      fluid_gravity(i) = factor * position(i);
    }
  }
};

} // namespace specfem::point
