#include "specfem/quadrature/rule.hpp"
#ifdef SPECFEM_ENABLE_TRILINOS
#include <Intrepid2_Polylib.hpp>
#endif
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace specfem::quadrature::rule_impl {

constexpr int max_count = 32;

#ifndef SPECFEM_ENABLE_TRILINOS
static std::pair<double, double> legendre_pair(int degree, double x);
template <typename Correction>
static double find_root(double guess, const Correction &correction,
                        const char *family);
template <typename NodeView, typename WeightView>
static void generate_gll(int count, const NodeView &nodes,
                         const WeightView &weights);
#endif
template <typename NodeView, typename DerivativeView>
static void differentiate_at_nodes(const NodeView &nodes,
                                   const DerivativeView &derivatives);

/**
 * Everything make_rule needs to know about one family. Adding a family means
 * adding a rule_family value, one specialization here, and its explicit
 * instantiations at the end of this file.
 *
 * - name: used in error messages.
 * - min_count: smallest supported node count. The largest is max_count.
 * - fixes_left, fixes_right: the rule contains -1 or 1, stored exactly.
 * - symmetric: the generator fills the right half (count / 2 onwards) and
 *   finalize mirrors it onto the left half.
 * - polytype (Trilinos builds): the Intrepid2 polynomial type.
 * - generate (other builds): the built-in generator. It fills the entries that
 *   finalize keeps.
 */
template <rule_family Family> struct family_traits;

template <> struct family_traits<rule_family::gll> {
  static constexpr const char *name = "GLL";
  static constexpr int min_count = 3;
  static constexpr bool fixes_left = true;
  static constexpr bool fixes_right = true;
  static constexpr bool symmetric = true;
#ifdef SPECFEM_ENABLE_TRILINOS
  static constexpr auto polytype = Intrepid2::POLYTYPE_GAUSS_LOBATTO;
#else
  template <typename NodeView, typename WeightView>
  static void generate(int count, const NodeView &nodes,
                       const WeightView &weights) {
    generate_gll(count, nodes, weights);
  }
#endif
};

template <rule_family Family, typename NodeView, typename WeightView>
static void generate(int count, const NodeView &nodes,
                     const WeightView &weights);
template <rule_family Family, typename NodeView, typename WeightView>
static void finalize(int count, const NodeView &nodes,
                     const WeightView &weights);

} // namespace specfem::quadrature::rule_impl

#ifndef SPECFEM_ENABLE_TRILINOS

// Evaluate P_degree and P_(degree - 1) with the Legendre recurrence.
std::pair<double, double>
specfem::quadrature::rule_impl::legendre_pair(int degree, double x) {
  double previous = 1.0;
  double current = x;
  for (int k = 2; k <= degree; ++k) {
    const double next = ((2 * k - 1) * x * current - (k - 1) * previous) / k;
    previous = current;
    current = next;
  }
  return { current, previous };
}

// Newton iteration from guess. correction(x) returns f(x) / f'(x).
template <typename Correction>
double specfem::quadrature::rule_impl::find_root(double guess,
                                                 const Correction &correction,
                                                 const char *family) {
  constexpr int max_iterations = 32;
  constexpr double tolerance = 4.0 * std::numeric_limits<double>::epsilon();

  double x = guess;
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    const double step = correction(x);
    x -= step;
    if (!std::isfinite(x)) {
      break;
    }
    if (std::abs(step) <= tolerance) {
      return x;
    }
  }
  throw std::runtime_error(std::string(family) +
                           " node iteration did not converge");
}

// The right half of the GLL rule, computed in double and stored in the views'
// value type.
template <typename NodeView, typename WeightView>
void specfem::quadrature::rule_impl::generate_gll(int count,
                                                  const NodeView &nodes,
                                                  const WeightView &weights) {
  using Real = typename NodeView::value_type;
  const int degree = count - 1;
  const auto weight = [degree](double x) {
    const double p = legendre_pair(degree, x).first;
    return 2.0 / (degree * (degree + 1) * p * p);
  };
  // In the interior, q = x P_degree - P_(degree - 1) vanishes where
  // P'_degree does. The Legendre equation gives q' = (degree + 1) P_degree.
  const auto correction = [degree](double x) {
    const auto [p, previous] = legendre_pair(degree, x);
    return (x * p - previous) / ((degree + 1) * p);
  };

  nodes(degree) = 1;
  weights(degree) = static_cast<Real>(weight(1.0));
  for (int i = 1; i < count / 2; ++i) {
    const double node =
        find_root(std::cos(std::numbers::pi * i / degree), correction, "GLL");
    nodes(degree - i) = static_cast<Real>(node);
    weights(degree - i) = static_cast<Real>(weight(node));
  }
  if (count % 2 == 1) {
    nodes(count / 2) = 0;
    weights(count / 2) = static_cast<Real>(weight(0.0));
  }
}

template <specfem::quadrature::rule_family Family, typename NodeView,
          typename WeightView>
void specfem::quadrature::rule_impl::generate(int count, const NodeView &nodes,
                                              const WeightView &weights) {
  family_traits<Family>::generate(count, nodes, weights);
}

#else

// Intrepid2 computes in the views' value type, so make_rule<F, float> runs in
// float and make_rule<F, double> in double. For symmetric families it fills
// all count entries, but its left half is not an exact reflection of the right
// half; finalize replaces it.
template <specfem::quadrature::rule_family Family, typename NodeView,
          typename WeightView>
void specfem::quadrature::rule_impl::generate(int count, const NodeView &nodes,
                                              const WeightView &weights) {
  using traits = family_traits<Family>;
  // getCubature finds the free nodes as Jacobi zeros in a fixed stack buffer
  // of MaxPolylibPoint entries and does not check the bound.
  static_assert(Intrepid2::Polylib::MaxPolylibPoint >=
                    max_count - int(traits::fixes_left) -
                        int(traits::fixes_right),
                "Intrepid2's quadrature buffer is smaller than the largest "
                "supported node count");
  Intrepid2::Polylib::Serial::getCubature(nodes, weights, count, 0.0, 0.0,
                                          traits::polytype);
}

#endif

template <typename NodeView, typename DerivativeView>
void specfem::quadrature::rule_impl::differentiate_at_nodes(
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

// Shared by every family and generator: exact fixed nodes, a check of the
// entries that are kept, then for symmetric families an exact reflection onto
// the left half.
template <specfem::quadrature::rule_family Family, typename NodeView,
          typename WeightView>
void specfem::quadrature::rule_impl::finalize(int count, const NodeView &nodes,
                                              const WeightView &weights) {
  using traits = family_traits<Family>;
  const int first = traits::symmetric ? count / 2 : 0;
  if (traits::fixes_left && !traits::symmetric) {
    nodes(0) = -1;
  }
  if (traits::fixes_right) {
    nodes(count - 1) = 1;
  }
  if (traits::symmetric && count % 2 == 1) {
    nodes(first) = 0;
  }

  bool valid = nodes(first) >= -1 && nodes(count - 1) <= 1;
  if (traits::symmetric && count % 2 == 0) {
    valid = valid && nodes(first) > 0;
  }
  for (int i = first; i < count; ++i) {
    valid = valid && std::isfinite(nodes(i)) && std::isfinite(weights(i)) &&
            weights(i) > 0 && (i == first || nodes(i) > nodes(i - 1));
  }
  if (!valid) {
    throw std::runtime_error(std::string(traits::name) +
                             " generator produced invalid nodes or weights");
  }

  if (traits::symmetric) {
    for (int i = first; i < count; ++i) {
      nodes(count - 1 - i) = -nodes(i);
      weights(count - 1 - i) = weights(i);
    }
  }
}

template <specfem::quadrature::rule_family Family,
          specfem::quadrature::RuleReal Real>
specfem::quadrature::Rule<Family, Real>
specfem::quadrature::make_rule(int count) {
  using traits = rule_impl::family_traits<Family>;
  if (count < traits::min_count || count > rule_impl::max_count) {
    throw std::out_of_range(std::string(traits::name) +
                            " node count must be between " +
                            std::to_string(traits::min_count) + " and " +
                            std::to_string(rule_impl::max_count));
  }

  using rule_type = Rule<Family, Real>;
  typename rule_type::vector_type::non_const_type nodes("rule nodes", count);
  typename rule_type::vector_type::non_const_type weights("rule weights",
                                                          count);
  typename rule_type::matrix_type::non_const_type derivatives(
      "rule derivatives", count, count);

  rule_impl::generate<Family>(count, nodes, weights);
  rule_impl::finalize<Family>(count, nodes, weights);
  rule_impl::differentiate_at_nodes(nodes, derivatives);
  return rule_type(nodes, weights, derivatives);
}

template specfem::quadrature::Rule<specfem::quadrature::rule_family::gll, float>
specfem::quadrature::make_rule<specfem::quadrature::rule_family::gll, float>(
    int);
template specfem::quadrature::Rule<specfem::quadrature::rule_family::gll,
                                   double>
specfem::quadrature::make_rule<specfem::quadrature::rule_family::gll, double>(
    int);
