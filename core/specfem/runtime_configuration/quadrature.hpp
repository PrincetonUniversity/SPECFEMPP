#pragma once

#include "specfem/quadrature.hpp"
#include "specfem/setup.hpp"
#include "yaml-cpp/yaml.h"
#include <tuple>

namespace specfem {
namespace runtime_configuration {
/**
 * @brief Quadrature object is used to read and instantiate the
 * specfem::quadrature::quadrature classes in different dimensions
 *
 */
class quadrature {
public:
  /**
   * @brief Construct a new quadrature object
   *
   * @param alpha alpha value used to instantiate a
   * specfem::quadrature::quadrature class
   * @param beta beta value used to instantiate a
   * specfem::quadrature::quadrature class
   * @param ngllx number of quadrature points
   */
  quadrature(type_real alpha, type_real beta, int ngll)
      : alpha(alpha), beta(beta), ngll(ngll) {};
  /**
   * @brief Construct a new quadrature object
   *
   * @param Node YAML node describing the quadrature
   */
  quadrature(const YAML::Node &Node);
  /**
   * @brief Construct a new quadrature object
   *
   * @param quadrature pre-defined quadratures. e.g. GLL4 for 4th order GLL
   * quadrature
   */
  quadrature(const std::string &quadrature);
  /**
   * @brief Instantiate quadrature objects in x and z dimensions
   *
   * @return std::tuple<specfem::quadrature::quadrature,
   * specfem::quadrature::quadrature> Quadrature objects in x and z dimensions
   */
  specfem::quadrature::quadratures instantiate();

  /**
   * @brief Generate the host GLL rule for mesh assembly.
   * @return The rule selected by the mesh quadrature settings.
   * @throws std::runtime_error A Jacobi parameter is nonzero.
   */
  specfem::quadrature::GllRule<type_real> instantiate_gll() const;

  /**
   * @brief Returns the number of quadrature points.
   *
   * @return int number of quadrature points.
   */
  int get_ngll() const { return ngll; }

private:
  type_real alpha; ///< alpha value used to instantiate a
                   ///< specfem::quadrature::quadrature class
  type_real beta;  ///< beta value used to instantiate a
                   ///< specfem::quadrature::quadrature class
  int ngll;        ///< number of quadrature points
};

} // namespace runtime_configuration
} // namespace specfem
