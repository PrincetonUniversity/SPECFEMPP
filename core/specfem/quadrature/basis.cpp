#include "specfem/quadrature/basis.hpp"

#include <Kokkos_Core.hpp>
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

  // l_j(x) = prod_{k != j} (x - x_k) / (x_j - x_k). Accumulate the product
  // and its derivative together with the product rule, so the calculation
  // never divides by (x - x_k). Each factor is a true quotient, so at x = x_j
  // it is exactly one and at x = x_k it is exactly zero.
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

template specfem::quadrature::BasisValues<float>
specfem::quadrature_impl::evaluate_basis(
    const Kokkos::View<const float *, Kokkos::LayoutRight, Kokkos::HostSpace> &,
    float);
template specfem::quadrature::BasisValues<double>
specfem::quadrature_impl::evaluate_basis(
    const Kokkos::View<const double *, Kokkos::LayoutRight, Kokkos::HostSpace>
        &,
    double);
