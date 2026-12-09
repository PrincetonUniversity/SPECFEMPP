#include "../SPECFEM_Environment.hpp"
#include "specfem/quadrature.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

template <typename Real>
concept CanMakeGll = requires { specfem::quadrature::make_gll<Real>(5); };

static_assert(CanMakeGll<float> && CanMakeGll<double>);
static_assert(!CanMakeGll<int> && !CanMakeGll<long double>);

template <typename Real> class GllRuleTests : public testing::Test {};

using gll_precisions = testing::Types<float, double>;
TYPED_TEST_SUITE(GllRuleTests, gll_precisions);

TYPED_TEST(GllRuleTests, IntegratesMonomialsAtEverySupportedCount) {
  using Real = TypeParam;
  const double tolerance = 16.0 * std::numeric_limits<Real>::epsilon();
  for (int count = 3; count <= 32; ++count) {
    SCOPED_TRACE(count);
    const auto rule = specfem::quadrature::make_gll<Real>(count);
    const auto nodes = rule.nodes();
    const auto weights = rule.weights();
    ASSERT_EQ(rule.count(), count);
    ASSERT_EQ(nodes.extent_int(0), count);
    ASSERT_EQ(weights.extent_int(0), count);
    EXPECT_NEAR(nodes(0), Real(-1), 0.0);
    EXPECT_NEAR(nodes(count - 1), Real(1), 0.0);
    if (count % 2 == 1) {
      EXPECT_NEAR(nodes(count / 2), Real(0), 0.0);
    }
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(std::isfinite(weights(i)));
      EXPECT_GT(weights(i), Real(0));
      EXPECT_NEAR(weights(i), weights(count - 1 - i), 0.0);
      EXPECT_NEAR(nodes(i), -nodes(count - 1 - i), 0.0);
      if (i > 0) {
        EXPECT_GT(nodes(i), nodes(i - 1));
      }
    }
    for (int degree = 0; degree <= 2 * count - 3; ++degree) {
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

TYPED_TEST(GllRuleTests, DifferentiatesPolynomialsAtTheirNodes) {
  using Real = TypeParam;
  for (int count = 3; count <= 32; ++count) {
    SCOPED_TRACE(count);
    const auto rule = specfem::quadrature::make_gll<Real>(count);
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

TYPED_TEST(GllRuleTests, RejectsUnsupportedCounts) {
  EXPECT_THROW(specfem::quadrature::make_gll<TypeParam>(2), std::out_of_range);
  EXPECT_THROW(specfem::quadrature::make_gll<TypeParam>(33), std::out_of_range);
}

TYPED_TEST(GllRuleTests, CopiesAndAssignmentsShareAllViews) {
  const auto rule = specfem::quadrature::make_gll<TypeParam>(8);
  const auto copy = rule;
  auto assigned = specfem::quadrature::make_gll<TypeParam>(3);
  assigned = rule;
  for (const auto &other : { copy, assigned }) {
    EXPECT_EQ(other.count(), 8);
    EXPECT_EQ(other.nodes().data(), rule.nodes().data());
    EXPECT_EQ(other.weights().data(), rule.weights().data());
    EXPECT_EQ(other.derivatives().data(), rule.derivatives().data());
  }
}
