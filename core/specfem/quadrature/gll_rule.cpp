#include "specfem/quadrature/gll_rule.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace specfem::quadrature::gll_rule_impl {

constexpr int min_count = 3;
constexpr int max_count = 32;

static std::pair<double, double> legendre_pair(int degree, double x);
static double find_positive_node(int degree, int index);
static double integration_weight(int degree, double x);
template <typename NodeView, typename DerivativeView>
static void differentiate_at_nodes(const NodeView &nodes,
                                   const DerivativeView &derivatives);

} // namespace specfem::quadrature::gll_rule_impl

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

  const int degree = count - 1;
  nodes(0) = -1;
  nodes(degree) = 1;
  weights(0) = weights(degree) = gll_rule_impl::integration_weight(degree, 1.0);

  for (int i = 1; i < count / 2; ++i) {
    const double node = gll_rule_impl::find_positive_node(degree, i);
    const auto stored_node = static_cast<Real>(node);
    if (!(stored_node > 0 && stored_node < nodes(degree - i + 1))) {
      throw std::runtime_error("GLL iteration produced invalid interior nodes");
    }
    nodes(i) = -stored_node;
    nodes(degree - i) = stored_node;
    weights(i) = weights(degree - i) =
        gll_rule_impl::integration_weight(degree, node);
  }
  if (count % 2 == 1) {
    nodes(count / 2) = 0;
    weights(count / 2) = gll_rule_impl::integration_weight(degree, 0.0);
  }

  gll_rule_impl::differentiate_at_nodes(nodes, derivatives);
  return GllRule<Real>(nodes, weights, derivatives);
}

template specfem::quadrature::GllRule<float>
specfem::quadrature::make_gll<float>(int);
template specfem::quadrature::GllRule<double>
specfem::quadrature::make_gll<double>(int);
