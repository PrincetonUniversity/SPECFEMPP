#pragma once

#include <Kokkos_Core.hpp>
#include <limits>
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
 * @brief Evaluate the basis on contiguous host nodes.
 *
 * Implementation of @ref specfem::quadrature::evaluate_basis, explicitly
 * instantiated for `float` and `double`.
 *
 * @throws std::invalid_argument for empty input, a non-finite or duplicate
 * node, or a non-finite coordinate.
 * @throws std::overflow_error if a result is too large to represent.
 */
template <typename Real>
specfem::quadrature::BasisValues<Real>
evaluate_basis(const Kokkos::View<const Real *, Kokkos::LayoutRight,
                                  Kokkos::HostSpace> &nodes,
               Real x);

extern template specfem::quadrature::BasisValues<float> evaluate_basis(
    const Kokkos::View<const float *, Kokkos::LayoutRight, Kokkos::HostSpace> &,
    float);
extern template specfem::quadrature::BasisValues<double> evaluate_basis(
    const Kokkos::View<const double *, Kokkos::LayoutRight, Kokkos::HostSpace>
        &,
    double);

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
 * The node view is read before the call returns and is not retained. Node
 * order is preserved.
 *
 * @tparam NodeView Rank-one Kokkos view whose memory space the host can
 * access and whose value type is `float` or `double` (const or not, any
 * layout). Other views fail to compile.
 * @param nodes Distinct, finite interpolation nodes
 * @param x Reference coordinate, converted to the node value type before it is
 * checked
 * @return Basis values and derivatives in newly allocated host views
 * @throws std::invalid_argument if `nodes` is empty, holds a non-finite or
 * duplicate value, or if `x` is not finite after conversion
 * @throws std::overflow_error if a basis value or derivative at `x` is too
 * large to represent in `Real`, for example far outside the nodes or for
 * nearly coincident nodes. Nodes anywhere in the finite range of `Real` are
 * accepted; their differences do not need to be representable.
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

  using ContiguousView =
      Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace>;
  ContiguousView contiguous(
      Kokkos::view_alloc(Kokkos::WithoutInitializing,
                         "specfem::quadrature::evaluate_basis::nodes"),
      nodes.extent(0));
  for (std::size_t i = 0; i < nodes.extent(0); ++i) {
    contiguous(i) = nodes(i);
  }
  return specfem::quadrature_impl::evaluate_basis<Real>(contiguous, x);
}

} // namespace quadrature
} // namespace specfem
