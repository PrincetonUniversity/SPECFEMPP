#include "specfem/quadrature/basis.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

template <typename Real>
specfem::quadrature::BasisValues<Real> specfem::quadrature_impl::evaluate_basis(
    const Kokkos::View<const Real *, Kokkos::LayoutRight, Kokkos::HostSpace>
        &nodes,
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

  Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace> values(
      "specfem::quadrature::evaluate_basis::values", n);
  Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace> derivatives(
      "specfem::quadrature::evaluate_basis::derivatives", n);

  if (n == 1) {
    values(0) = 1;
    derivatives(0) = 0;
    return { values, derivatives };
  }

  // The basis is invariant under an affine change of variable, so map the
  // nodes and x with t(y) = (y - lo) / (hi - lo) and divide the t-derivative
  // by (hi - lo). Differences of finite nodes can overflow Real, for example
  // with nodes near +-max(); halving every term first keeps them finite. Both
  // forms map x and the nodes with the same arithmetic, so t(x) == t(x_j)
  // whenever x == x_j.
  Real lo = nodes(0);
  Real hi = nodes(0);
  for (std::size_t i = 1; i < n; ++i) {
    lo = std::min(lo, nodes(i));
    hi = std::max(hi, nodes(i));
  }
  const bool halve = !std::isfinite(hi - lo) || !std::isfinite(x - lo);
  const Real half_scale = hi / 2 - lo / 2;
  const auto map = [&](const Real y) {
    return halve ? (y / 2 - lo / 2) / half_scale : (y - lo) / (hi - lo);
  };
  // dl/dx = (dl/dt) / (hi - lo), with (hi - lo) = 2 * half_scale.
  const auto to_reference_derivative = [&](const Real derivative) {
    return halve ? (derivative / half_scale) / 2 : derivative / (hi - lo);
  };

  const Real t = map(x);
  // l_j(t) = prod_{k != j} (t - t_k) / (t_j - t_k). Accumulate the product
  // and its derivative together with the product rule, so the calculation
  // never divides by (t - t_k). Each factor is a true quotient, so at t = t_j
  // it is exactly one and at t = t_k it is exactly zero.
  for (std::size_t j = 0; j < n; ++j) {
    const Real t_j = map(nodes(j));
    Real value = 1;
    Real derivative = 0;
    for (std::size_t k = 0; k < n; ++k) {
      if (k == j) {
        continue;
      }
      const Real t_k = map(nodes(k));
      const Real spacing = t_j - t_k;
      const Real factor = (t - t_k) / spacing;
      derivative = derivative * factor + value / spacing;
      value = value * factor;
    }
    derivative = to_reference_derivative(derivative);
    if (!std::isfinite(value) || !std::isfinite(derivative)) {
      std::ostringstream message;
      message << "evaluate_basis: basis function " << j << " or its derivative"
              << " at x = " << x << " is too large to represent";
      throw std::overflow_error(message.str());
    }
    values(j) = value;
    derivatives(j) = derivative;
  }

  return { values, derivatives };
}

template specfem::quadrature::BasisValues<float>
specfem::quadrature_impl::evaluate_basis(
    const Kokkos::View<const float *, Kokkos::LayoutRight, Kokkos::HostSpace> &,
    float);
template specfem::quadrature::BasisValues<double>
specfem::quadrature_impl::evaluate_basis(
    const Kokkos::View<const double *, Kokkos::LayoutRight, Kokkos::HostSpace>
        &,
    double);
