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
 * @brief Global dof id of one component at one mesh point.
 *
 * The only place a global dof id is computed.
 *
 * @tparam GlobalOrdinal Integer type of the dof id
 * @param ordering How the dofs are numbered
 * @param point Mesh point index in `[0, number_of_points)`
 * @param component Field component in `[0, number_of_components)`
 * @param number_of_points Number of mesh points
 * @param number_of_components Number of field components per point
 * @return Dof id in `[0, number_of_points * number_of_components)`
 */
template <typename GlobalOrdinal>
KOKKOS_INLINE_FUNCTION constexpr GlobalOrdinal
dof_index(const DofOrdering ordering, const GlobalOrdinal point,
          const int component, const GlobalOrdinal number_of_points,
          const int number_of_components) {
  return ordering == DofOrdering::by_point
             ? point * number_of_components + component
             : component * number_of_points + point;
}

} // namespace linear_system
} // namespace specfem
