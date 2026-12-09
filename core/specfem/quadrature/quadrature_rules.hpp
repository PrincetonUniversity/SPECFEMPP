#pragma once

#include "specfem/quadrature/gll_rule.hpp"

namespace specfem::quadrature {

/**
 * @brief Instantiated host quadrature rules for a simulation.
 * @tparam Real Storage precision, float or double.
 */
template <GllReal Real> struct QuadratureRules {
  GllRule<Real> gll; ///< Rule shared by the mesh axes.
};

} // namespace specfem::quadrature
