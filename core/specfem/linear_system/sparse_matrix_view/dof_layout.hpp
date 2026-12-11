#pragma once

#include <Kokkos_Macros.hpp>

namespace specfem {
namespace linear_system {

/// How the degrees of freedom of one medium are numbered.
enum class DofOrdering {
  by_point,    ///< components of a point are adjacent: point * ncomp + comp
  by_component ///< one block per component: comp * npoints + point
};

/**
 * @brief Numbering of the degrees of freedom of one medium.
 *
 * The only place a global dof id is computed. Has the shape of a rank-2
 * `(point, component)` layout with run-time strides, so both orderings are one
 * type.
 *
 * @tparam GlobalOrdinal Integer type of the dof id
 */
template <typename GlobalOrdinal> class DofLayout {
public:
  /// Integer type of the dof id
  using global_ordinal_type = GlobalOrdinal;

  /**
   * @param ordering How the dofs are numbered
   * @param number_of_points Number of mesh points
   * @param number_of_components Number of field components per point
   */
  KOKKOS_INLINE_FUNCTION constexpr DofLayout(
      const DofOrdering ordering, const GlobalOrdinal number_of_points,
      const int number_of_components)
      : ordering_(ordering), number_of_points_(number_of_points),
        number_of_components_(number_of_components),
        point_stride_(ordering == DofOrdering::by_point
                          ? static_cast<GlobalOrdinal>(number_of_components)
                          : GlobalOrdinal{ 1 }),
        component_stride_(ordering == DofOrdering::by_point
                              ? GlobalOrdinal{ 1 }
                              : number_of_points) {}

  /**
   * @brief Global dof id of one component at one mesh point.
   *
   * @param point Mesh point index in `[0, number_of_points())`
   * @param component Field component in `[0, number_of_components())`
   * @return Dof id in `[0, size())`
   */
  KOKKOS_INLINE_FUNCTION constexpr GlobalOrdinal
  offset(const GlobalOrdinal point, const int component) const {
    return point * point_stride_ +
           static_cast<GlobalOrdinal>(component) * component_stride_;
  }

  /// Number of mesh points
  KOKKOS_INLINE_FUNCTION constexpr GlobalOrdinal number_of_points() const {
    return number_of_points_;
  }

  /// Number of field components per point
  KOKKOS_INLINE_FUNCTION constexpr int number_of_components() const {
    return number_of_components_;
  }

  /// Number of dofs: `number_of_points() * number_of_components()`
  KOKKOS_INLINE_FUNCTION constexpr GlobalOrdinal size() const {
    return number_of_points_ *
           static_cast<GlobalOrdinal>(number_of_components_);
  }

  /// How the dofs are numbered
  KOKKOS_INLINE_FUNCTION constexpr DofOrdering ordering() const {
    return ordering_;
  }

private:
  DofOrdering ordering_ = DofOrdering::by_point;
  GlobalOrdinal number_of_points_ = 0;
  int number_of_components_ = 0;
  GlobalOrdinal point_stride_ = 0;
  GlobalOrdinal component_stride_ = 0;
};

} // namespace linear_system
} // namespace specfem
