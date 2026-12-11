#include "../SPECFEM_Environment.hpp"
#include "specfem/quadrature.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>

using specfem::quadrature::rule_family;

template <typename Real>
concept CanMakeGll = requires { specfem::quadrature::make_gll<Real>(5); };

static_assert(CanMakeGll<float> && CanMakeGll<double>);
static_assert(!CanMakeGll<int> && !CanMakeGll<long double>);
static_assert(
    std::is_same_v<specfem::quadrature::GllRule<double>,
                   specfem::quadrature::Rule<rule_family::gll, double>>);

// Expected properties of each family, stated independently of the library.
// Specialize for each new family.
template <rule_family Family> struct FamilyExpectations;

template <> struct FamilyExpectations<rule_family::gll> {
  static constexpr int min_count = 3;
  static constexpr int max_count = 32;
  static constexpr bool fixes_left = true;
  static constexpr bool fixes_right = true;
  static constexpr bool symmetric = true;
  static constexpr int exact_degree(int count) { return 2 * count - 3; }
};

template <rule_family Family, typename Real>
struct RuleCase : FamilyExpectations<Family> {
  using real_type = Real;
  static auto make(int count) {
    return specfem::quadrature::make_rule<Family, Real>(count);
  }
};

template <typename Case> class RuleTests : public testing::Test {};

// Add a row per family and precision when a family is added.
using rule_cases = testing::Types<RuleCase<rule_family::gll, float>,
                                  RuleCase<rule_family::gll, double>>;
TYPED_TEST_SUITE(RuleTests, rule_cases);

TYPED_TEST(RuleTests, IntegratesMonomialsAtEverySupportedCount) {
  using Case = TypeParam;
  using Real = typename Case::real_type;
  const double tolerance = 16.0 * std::numeric_limits<Real>::epsilon();
  for (int count = Case::min_count; count <= Case::max_count; ++count) {
    SCOPED_TRACE(count);
    const auto rule = Case::make(count);
    const auto nodes = rule.nodes();
    const auto weights = rule.weights();
    ASSERT_EQ(rule.count(), count);
    ASSERT_EQ(nodes.extent_int(0), count);
    ASSERT_EQ(weights.extent_int(0), count);
    if (Case::fixes_left) {
      EXPECT_NEAR(nodes(0), Real(-1), 0.0);
    } else {
      EXPECT_GT(nodes(0), Real(-1));
    }
    if (Case::fixes_right) {
      EXPECT_NEAR(nodes(count - 1), Real(1), 0.0);
    } else {
      EXPECT_LT(nodes(count - 1), Real(1));
    }
    if (Case::symmetric && count % 2 == 1) {
      EXPECT_NEAR(nodes(count / 2), Real(0), 0.0);
    }
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(std::isfinite(weights(i)));
      EXPECT_GT(weights(i), Real(0));
      if (Case::symmetric) {
        EXPECT_NEAR(weights(i), weights(count - 1 - i), 0.0);
        EXPECT_NEAR(nodes(i), -nodes(count - 1 - i), 0.0);
      }
      if (i > 0) {
        EXPECT_GT(nodes(i), nodes(i - 1));
      }
    }
    for (int degree = 0; degree <= Case::exact_degree(count); ++degree) {
      SCOPED_TRACE(degree);
      double integral = 0;
      for (int i = 0; i < count; ++i) {
        integral += weights(i) * std::pow(double(nodes(i)), degree);
      }
      const double exact = degree % 2 == 0 ? 2.0 / (degree + 1) : 0.0;
      EXPECT_NEAR(integral, exact, tolerance);
    }
  }
}

TYPED_TEST(RuleTests, DifferentiatesPolynomialsAtTheirNodes) {
  using Case = TypeParam;
  using Real = typename Case::real_type;
  for (int count = Case::min_count; count <= Case::max_count; ++count) {
    SCOPED_TRACE(count);
    const auto rule = Case::make(count);
    const auto nodes = rule.nodes();
    const auto derivatives = rule.derivatives();
    ASSERT_EQ(derivatives.extent_int(0), count);
    ASSERT_EQ(derivatives.extent_int(1), count);

    for (int degree = 0; degree < count; ++degree) {
      SCOPED_TRACE(degree);
      for (int i = 0; i < count; ++i) {
        SCOPED_TRACE(i);
        double derivative = 0.0;
        double magnitude = 0.0;
        for (int j = 0; j < count; ++j) {
          const double term =
              derivatives(i, j) * std::pow(double(nodes(j)), degree);
          derivative += term;
          magnitude += std::abs(term);
        }
        const double exact =
            degree == 0 ? 0.0 : degree * std::pow(double(nodes(i)), degree - 1);
        // At the endpoints, large terms in the dot product can cancel.
        const double tolerance = 8.0 * std::numeric_limits<Real>::epsilon() *
                                 std::max(1.0, magnitude);
        EXPECT_NEAR(derivative, exact, tolerance);
      }
    }
  }
}

TYPED_TEST(RuleTests, RejectsUnsupportedCounts) {
  using Case = TypeParam;
  EXPECT_THROW(Case::make(Case::min_count - 1), std::out_of_range);
  EXPECT_THROW(Case::make(Case::max_count + 1), std::out_of_range);
}

TYPED_TEST(RuleTests, CopiesAndAssignmentsShareAllViews) {
  using Case = TypeParam;
  const auto rule = Case::make(8);
  const auto copy = rule;
  auto assigned = Case::make(3);
  assigned = rule;
  for (const auto &other : { copy, assigned }) {
    EXPECT_EQ(other.count(), 8);
    EXPECT_EQ(other.nodes().data(), rule.nodes().data());
    EXPECT_EQ(other.weights().data(), rule.weights().data());
    EXPECT_EQ(other.derivatives().data(), rule.derivatives().data());
  }
}
