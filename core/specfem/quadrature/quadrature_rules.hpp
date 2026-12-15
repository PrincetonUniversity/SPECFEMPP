#pragma once

#include "specfem/quadrature/gll_rule.hpp"
#include <sstream>
#include <string>

namespace specfem::quadrature {

/**
 * @brief Instantiated host quadrature rules for a simulation.
 * @tparam Real Storage precision, float or double.
 */
template <GllReal Real> struct QuadratureRules {
  GllRule<Real> gll; ///< Rule shared by the mesh axes.

  /**
   * @brief Format the quadrature rules for logging.
   * @return A description of the GLL rule and its node count.
   */
  std::string to_string() const {
    std::ostringstream out;
    out << "GLL Quadratures:\n"
        << "- GLL\n"
        << "    Number of GLL points = " << gll.count() << "\n\n";
    return out.str();
  }
};

} // namespace specfem::quadrature
