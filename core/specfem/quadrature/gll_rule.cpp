#include "specfem/quadrature/gll_rule.hpp"
#ifdef SPECFEM_ENABLE_TRILINOS
#include <Intrepid2_Polylib.hpp>
#endif
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace specfem::quadrature::gll_rule_impl {

constexpr int min_count = 3;
constexpr int max_count = 32;

#ifndef SPECFEM_ENABLE_TRILINOS
static std::pair<double, double> legendre_pair(int degree, double x);
static double find_positive_node(int degree, int index);
static double integration_weight(int degree, double x);
#endif
template <typename NodeView, typename DerivativeView>
static void differentiate_at_nodes(const NodeView &nodes,
                                   const DerivativeView &derivatives);
template <typename NodeView, typename WeightView>
static void generate_half(int count, const NodeView &nodes,
                          const WeightView &weights);
template <typename NodeView, typename WeightView>
static void finalize(int count, const NodeView &nodes,
                     const WeightView &weights);

} // namespace specfem::quadrature::gll_rule_impl

#ifndef SPECFEM_ENABLE_TRILINOS

// Evaluate P_degree and P_(degree - 1) with the Legendre recurrence.
std::pair<double, double>
specfem::quadrature::gll_rule_impl::legendre_pair(int degree, double x) {
  double previous = 1.0;
  double current = x;
  for (int k = 2; k <= degree; ++k) {
    const double next = ((2 * k - 1) * x * current - (k - 1) * previous) / k;
    previous = current;
    current = next;
  }
  return { current, previous };
}

double specfem::quadrature::gll_rule_impl::find_positive_node(int degree,
                                                              int index) {
  constexpr int max_iterations = 32;
  constexpr double tolerance = 4.0 * std::numeric_limits<double>::epsilon();

  double x = std::cos(std::numbers::pi * index / degree);
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    const auto [p, previous] = legendre_pair(degree, x);
    // In the interior, q = x P_degree - P_(degree - 1) vanishes
    // where P'_degree does. The Legendre equation gives q' = (degree + 1)
    // P_degree.
    const double correction = (x * p - previous) / ((degree + 1) * p);
    x -= correction;
    if (!std::isfinite(x)) {
      break;
    }
    if (std::abs(correction) <= tolerance) {
      return x;
    }
  }
  throw std::runtime_error("GLL node iteration did not converge");
}

double specfem::quadrature::gll_rule_impl::integration_weight(int degree,
                                                              double x) {
  const double p = legendre_pair(degree, x).first;
  return 2.0 / (degree * (degree + 1) * p * p);
}

#endif

template <typename NodeView, typename DerivativeView>
void specfem::quadrature::gll_rule_impl::differentiate_at_nodes(
    const NodeView &nodes, const DerivativeView &derivatives) {
  const int count = nodes.extent_int(0);
  std::array<double, max_count> barycentric_weights{};
  for (int i = 0; i < count; ++i) {
    double product = 1.0;
    for (int j = 0; j < count; ++j) {
      if (i != j) {
        product *= static_cast<double>(nodes(i)) - nodes(j);
      }
    }
    barycentric_weights[i] = 1.0 / product;
  }

  for (int i = 0; i < count; ++i) {
    double row_sum = 0.0;
    for (int j = 0; j < count; ++j) {
      if (i != j) {
        const double difference = static_cast<double>(nodes(i)) - nodes(j);
        const double value =
            barycentric_weights[j] / (barycentric_weights[i] * difference);
        derivatives(i, j) = value;
        row_sum += value;
      }
    }
    derivatives(i, i) = -row_sum;
  }
}

#ifdef SPECFEM_ENABLE_TRILINOS

// Intrepid2 computes in the views' value type, so make_gll<float> runs in
// float and make_gll<double> in double. It fills all count entries, but its
// left half is not an exact reflection of the right half; finalize replaces it.
template <typename NodeView, typename WeightView>
void specfem::quadrature::gll_rule_impl::generate_half(
    int count, const NodeView &nodes, const WeightView &weights) {
  // getCubature finds the count - 2 interior zeros in a fixed stack buffer of
  // MaxPolylibPoint entries and does not check the bound.
  static_assert(Intrepid2::Polylib::MaxPolylibPoint >= max_count - 2,
                "Intrepid2's Gauss-Lobatto buffer is smaller than the largest "
                "supported GLL count");
  Intrepid2::Polylib::Serial::getCubature(nodes, weights, count, 0.0, 0.0,
                                          Intrepid2::POLYTYPE_GAUSS_LOBATTO);
}

#else

// The built-in generator computes the right half only, in double, and stores
// it in the views' value type.
template <typename NodeView, typename WeightView>
void specfem::quadrature::gll_rule_impl::generate_half(
    int count, const NodeView &nodes, const WeightView &weights) {
  using Real = typename NodeView::value_type;
  const int degree = count - 1;
  nodes(degree) = 1;
  weights(degree) = static_cast<Real>(integration_weight(degree, 1.0));
  for (int i = 1; i < count / 2; ++i) {
    const double node = find_positive_node(degree, i);
    nodes(degree - i) = static_cast<Real>(node);
    weights(degree - i) = static_cast<Real>(integration_weight(degree, node));
  }
  if (count % 2 == 1) {
    nodes(count / 2) = 0;
    weights(count / 2) = static_cast<Real>(integration_weight(degree, 0.0));
  }
}

#endif

// Shared by both generators: exact endpoints and center, a check of the
// right half, then an exact reflection onto the left half.
template <typename NodeView, typename WeightView>
void specfem::quadrature::gll_rule_impl::finalize(int count,
                                                  const NodeView &nodes,
                                                  const WeightView &weights) {
  const int first = count / 2;
  nodes(count - 1) = 1;
  if (count % 2 == 1) {
    nodes(first) = 0;
  }

  bool valid = count % 2 == 1 || nodes(first) > 0;
  for (int i = first; i < count; ++i) {
    valid = valid && std::isfinite(nodes(i)) && std::isfinite(weights(i)) &&
            weights(i) > 0 && (i == first || nodes(i) > nodes(i - 1));
  }
  if (!valid) {
    throw std::runtime_error("GLL generator produced invalid nodes or weights");
  }

  for (int i = first; i < count; ++i) {
    nodes(count - 1 - i) = -nodes(i);
    weights(count - 1 - i) = weights(i);
  }
}

template <specfem::quadrature::GllReal Real>
specfem::quadrature::GllRule<Real> specfem::quadrature::make_gll(int count) {
  if (count < gll_rule_impl::min_count || count > gll_rule_impl::max_count) {
    throw std::out_of_range("GLL node count must be between 3 and 32");
  }

  typename GllRule<Real>::vector_type::non_const_type nodes("GLL nodes", count);
  typename GllRule<Real>::vector_type::non_const_type weights("GLL weights",
                                                              count);
  typename GllRule<Real>::matrix_type::non_const_type derivatives(
      "GLL derivatives", count, count);

  gll_rule_impl::generate_half(count, nodes, weights);
  gll_rule_impl::finalize(count, nodes, weights);
  gll_rule_impl::differentiate_at_nodes(nodes, derivatives);
  return GllRule<Real>(nodes, weights, derivatives);
}

template specfem::quadrature::GllRule<float>
specfem::quadrature::make_gll<float>(int);
template specfem::quadrature::GllRule<double>
specfem::quadrature::make_gll<double>(int);
