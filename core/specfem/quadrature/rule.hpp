#pragma once

#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::quadrature {

/// @brief Precisions provided by the compiled rule factory.
template <typename Real>
concept RuleReal = std::is_same_v<Real, float> || std::is_same_v<Real, double>;

/**
 * @brief Families of one-dimensional quadrature rules on [-1, 1].
 */
enum class rule_family {
  gll, ///< Gauss-Lobatto-Legendre: both endpoints, 3 to 32 nodes, exact
       ///< through degree 2N-3.
};

template <rule_family Family, RuleReal Real> class Rule;

/**
 * @brief Generate a one-dimensional quadrature rule on [-1, 1] in host memory.
 *
 * @tparam Family Rule family.
 * @tparam Real Storage precision, float or double.
 * @param count Number of nodes, within the family's range (see rule_family).
 * @return The nodes, integration weights, and nodal derivatives.
 * @throws std::out_of_range The count is outside the family's range.
 * @throws std::runtime_error The built-in node iteration failed to converge,
 * or either generator produced invalid output.
 * @note Builds with `SPECFEM_ENABLE_TRILINOS` generate the nodes and weights
 * with Intrepid2. An Intrepid2 convergence failure terminates the process
 * through `Kokkos::abort` instead of throwing.
 */
template <rule_family Family, RuleReal Real>
Rule<Family, Real> make_rule(int count);

/**
 * @brief Read-only host data for a quadrature rule.
 *
 * Copies and assignments share the underlying Kokkos allocations.
 *
 * @tparam Family Rule family.
 * @tparam Real Storage precision, float or double.
 */
template <rule_family Family, RuleReal Real> class Rule {
public:
  using vector_type =
      Kokkos::View<const Real *, Kokkos::LayoutRight, Kokkos::HostSpace>;
  using matrix_type =
      Kokkos::View<const Real **, Kokkos::LayoutRight, Kokkos::HostSpace>;

  /**
   * @brief Get the node count.
   * @return The number of nodes in the rule.
   */
  int count() const { return nodes_.extent_int(0); }

  /**
   * @brief Get the reference nodes.
   * @return The nodes in ascending order, including the family's endpoints.
   */
  vector_type nodes() const { return nodes_; }

  /**
   * @brief Get the reference integration weights.
   * @return The integration weights in node order.
   */
  vector_type weights() const { return weights_; }

  /**
   * @brief Get the nodal differentiation matrix.
   * @return The derivative of basis function j at node i in entry (i, j).
   */
  matrix_type derivatives() const { return derivatives_; }

private:
  friend Rule make_rule<Family, Real>(int count);

  Rule(vector_type nodes, vector_type weights, matrix_type derivatives)
      : nodes_(nodes), weights_(weights), derivatives_(derivatives) {}

  vector_type nodes_;
  vector_type weights_;
  matrix_type derivatives_;
};

/// @brief GLL rule, the rule the mesh assembly accepts.
template <RuleReal Real> using GllRule = Rule<rule_family::gll, Real>;

/**
 * @brief Generate a one-dimensional GLL rule on [-1, 1] in host memory.
 *
 * Same as `make_rule<rule_family::gll, Real>(count)`.
 *
 * @tparam Real Storage precision, float or double.
 * @param count Number of nodes, from 3 through 32.
 * @return The nodes, integration weights, and nodal derivatives.
 * @throws std::out_of_range The count is outside the supported range.
 * @throws std::runtime_error See make_rule.
 */
template <RuleReal Real> GllRule<Real> make_gll(int count) {
  return make_rule<rule_family::gll, Real>(count);
}

} // namespace specfem::quadrature
