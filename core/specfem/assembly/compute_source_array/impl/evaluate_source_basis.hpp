#pragma once

#include "specfem/program/abort.hpp"
#include "specfem/quadrature/basis.hpp"
#include "specfem/setup.hpp"
#include <exception>
#include <stdexcept>
#include <string>

namespace specfem {
namespace assembly {
namespace compute_source_array_impl {

/**
 * @brief Evaluate the basis at a source coordinate, or end the run.
 *
 * Source setup runs on one rank while other ranks may already wait in a
 * collective call. An exception there would leave them waiting, so a rejected
 * input or an unrepresentable result aborts every rank through
 * specfem::program::abort instead.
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
  try {
    return specfem::quadrature::evaluate_basis(nodes, x);
  } catch (const std::exception &e) {
    specfem_abort("Source (" + local_coordinates.print() + "): " + e.what(),
                  30);
  }
}

} // namespace compute_source_array_impl
} // namespace assembly
} // namespace specfem
