#pragma once

#include "specfem/program/abort.hpp"
#include "specfem/quadrature/basis.hpp"
#include "specfem/setup.hpp"
#include <string>

namespace specfem {
namespace assembly {
namespace compute_source_array_impl {

/**
 * @brief Evaluate the basis at a source coordinate, or end the run.
 *
 * A rejected input aborts every rank through
 * specfem::program::abort_on_exception instead of throwing.
 *
 * @tparam NodeView Node view accepted by specfem::quadrature::evaluate_basis
 * @tparam LocalCoordinates Local coordinate type with a `print()` method
 * @param nodes Interpolation nodes along one axis
 * @param x Source coordinate along that axis
 * @param local_coordinates Source location, quoted in the abort message
 * @return Basis values and reference derivatives at `x`
 */
template <typename NodeView, typename LocalCoordinates>
specfem::quadrature::BasisValues<typename NodeView::non_const_value_type>
evaluate_source_basis(const NodeView &nodes, const type_real x,
                      const LocalCoordinates &local_coordinates) {
  return specfem::program::abort_on_exception(
      "Source (" + local_coordinates.print() + ")",
      [&] { return specfem::quadrature::evaluate_basis(nodes, x); });
}

} // namespace compute_source_array_impl
} // namespace assembly
} // namespace specfem
