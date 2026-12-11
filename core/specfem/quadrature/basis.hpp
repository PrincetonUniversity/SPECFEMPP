#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace specfem {
namespace quadrature {

/**
 * @brief Nodal Lagrange basis and its reference derivatives at one coordinate.
 *
 * Both views have one entry per supplied node, in supplied-node order. They
 * own their storage and share none of it with the node view passed to
 * @ref evaluate_basis. Copying a `BasisValues` is shallow.
 *
 * @tparam Real `float` or `double`
 */
template <typename Real> struct BasisValues {
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                "BasisValues: Real must be float or double");

  /// Host view type of both members.
  using ViewType =
      Kokkos::View<const Real *, Kokkos::LayoutRight, Kokkos::HostSpace>;

  ViewType values;      ///< \f$ l_j(x) \f$ for each node \f$ j \f$
  ViewType derivatives; ///< \f$ dl_j/dx \f$ in the reference coordinate
};

} // namespace quadrature

namespace quadrature_impl {

/**
 * @brief Evaluate the basis directly on the caller's node view.
 *
 * Implementation of @ref specfem::quadrature::evaluate_basis, which checks
 * the view type before calling this. Reads `nodes(i)` in place.
 *
 * @tparam Real `float` or `double`
 * @tparam NodeView Rank-one host-accessible view of `Real`, any layout
 * @param nodes Distinct, finite interpolation nodes
 * @param x Reference coordinate
 * @return Basis values and derivatives in newly allocated host views
 * @throws std::invalid_argument if `nodes` is empty or `x` is not finite, and
 * in debug builds if a node is not finite or two nodes are equal
 */
template <typename Real, typename NodeView>
specfem::quadrature::BasisValues<Real> evaluate_basis(const NodeView &nodes,
                                                      const Real x) {
  const std::size_t n = nodes.extent(0);

  if (n == 0) {
    throw std::invalid_argument("evaluate_basis: node view is empty");
  }
  if (!std::isfinite(x)) {
    std::ostringstream message;
    message << "evaluate_basis: coordinate is not finite: " << x;
    throw std::invalid_argument(message.str());
  }
#ifndef NDEBUG
  // The nodes are the same on every call, so release builds skip these
  // checks. Equal nodes would make a spacing of zero.
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(nodes(i))) {
      std::ostringstream message;
      message << "evaluate_basis: node " << i << " is not finite: " << nodes(i);
      throw std::invalid_argument(message.str());
    }
    for (std::size_t k = 0; k < i; ++k) {
      if (nodes(i) == nodes(k)) {
        std::ostringstream message;
        message << "evaluate_basis: nodes " << k << " and " << i << " are both "
                << nodes(i);
        throw std::invalid_argument(message.str());
      }
    }
  }
#endif

  Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace> values(
      "specfem::quadrature::evaluate_basis::values", n);
  Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace> derivatives(
      "specfem::quadrature::evaluate_basis::derivatives", n);

  // l_j(x) = prod_{k != j} (x - x_k) / (x_j - x_k). Accumulate the product
  // and its derivative together with the product rule, so the calculation
  // never divides by (x - x_k). Each factor is a true quotient, so at x = x_j
  // it is exactly one and at x = x_k it is exactly zero. With one node the
  // inner loop is empty, which gives a value of one and a derivative of zero.
  for (std::size_t j = 0; j < n; ++j) {
    Real value = 1;
    Real derivative = 0;
    for (std::size_t k = 0; k < n; ++k) {
      if (k == j) {
        continue;
      }
      const Real spacing = nodes(j) - nodes(k);
      const Real factor = (x - nodes(k)) / spacing;
      derivative = derivative * factor + value / spacing;
      value = value * factor;
    }
    values(j) = value;
    derivatives(j) = derivative;
  }

  return { values, derivatives };
}

} // namespace quadrature_impl

namespace quadrature {

/**
 * @brief Evaluate the nodal Lagrange basis and its reference derivatives at
 * one coordinate.
 *
 * Basis function \f$ l_j \f$ is the polynomial of degree \f$ N - 1 \f$ that
 * equals one at node \f$ j \f$ and zero at every other node, where \f$ N \f$
 * is the extent of `nodes`. Coordinates outside the node interval are
 * extrapolated. A single node gives a value of one and a derivative of zero.
 *
 * The node view is read in place, without a copy, and is not retained. Node
 * order is preserved.
 *
 * @tparam NodeView Rank-one Kokkos view whose memory space the host can
 * access and whose value type is `float` or `double` (const or not, any
 * layout). Other views fail to compile.
 * @param nodes Distinct, finite interpolation nodes. Debug builds check this
 * and throw. Release builds do not, and there equal nodes give non-finite
 * results.
 * @param x Reference coordinate, converted to the node value type before it is
 * checked
 * @return Basis values and derivatives in newly allocated host views
 * @throws std::invalid_argument if `nodes` is empty or `x` is not finite after
 * conversion, and in debug builds if a node is not finite or two nodes are
 * equal
 */
template <typename NodeView>
BasisValues<typename NodeView::non_const_value_type> evaluate_basis(
    const NodeView &nodes,
    std::type_identity_t<typename NodeView::non_const_value_type> x) {
  using Real = typename NodeView::non_const_value_type;
  static_assert(Kokkos::is_view_v<NodeView>,
                "evaluate_basis: nodes must be a Kokkos::View");
  static_assert(NodeView::rank() == 1,
                "evaluate_basis: node view must be rank one");
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                "evaluate_basis: node value type must be float or double");
  static_assert(
      Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 typename NodeView::memory_space>::accessible,
      "evaluate_basis: node view must be host-accessible");
  static_assert(std::numeric_limits<Real>::is_iec559,
                "evaluate_basis: Real must be an IEC 559 floating type");

  return specfem::quadrature_impl::evaluate_basis<Real>(nodes, x);
}

} // namespace quadrature
} // namespace specfem
