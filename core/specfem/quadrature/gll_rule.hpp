#pragma once

#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::quadrature {

/// @brief Precisions provided by the compiled GLL factory.
template <typename Real>
concept GllReal = std::is_same_v<Real, float> || std::is_same_v<Real, double>;

template <GllReal Real> class GllRule;

/**
 * @brief Generate a one-dimensional GLL rule on [-1, 1] in host memory.
 *
 * @tparam Real Storage precision, float or double.
 * @param count Number of nodes, from 3 through 32.
 * @return The nodes, integration weights, and nodal derivatives.
 * @throws std::out_of_range The count is outside the supported range.
 * @throws std::runtime_error The built-in node iteration failed to converge,
 * or either generator produced invalid output.
 * @note Builds with `SPECFEM_ENABLE_TRILINOS` generate the nodes and weights
 * with Intrepid2. An Intrepid2 convergence failure terminates the process
 * through `Kokkos::abort` instead of throwing.
 */
template <GllReal Real> GllRule<Real> make_gll(int count);

/**
 * @brief Read-only host data for a GLL rule.
 *
 * Copies and assignments share the underlying Kokkos allocations.
 *
 * @tparam Real Storage precision, float or double.
 */
template <GllReal Real> class GllRule {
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
   * @return The nodes in ascending order, including both endpoints.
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
  friend GllRule<Real> make_gll<Real>(int count);

  GllRule(vector_type nodes, vector_type weights, matrix_type derivatives)
      : nodes_(nodes), weights_(weights), derivatives_(derivatives) {}

  vector_type nodes_;
  vector_type weights_;
  matrix_type derivatives_;
};

} // namespace specfem::quadrature
