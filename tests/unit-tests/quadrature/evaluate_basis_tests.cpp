#include "specfem/quadrature/basis.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

template <typename Real> class EvaluateBasisTest : public ::testing::Test {
protected:
  using HostView = Kokkos::View<Real *, Kokkos::LayoutRight, Kokkos::HostSpace>;

  static HostView make_nodes(const std::vector<Real> &values) {
    HostView nodes("nodes", values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      nodes(i) = values[i];
    }
    return nodes;
  }

  // Chebyshev-Lobatto nodes cos(pi k / (n - 1)), listed from +1 down to -1.
  static HostView chebyshev_nodes(const int n) {
    HostView nodes("nodes", n);
    for (int k = 0; k < n; ++k) {
      nodes(k) = static_cast<Real>(
          std::cos(M_PI * static_cast<double>(k) / static_cast<double>(n - 1)));
    }
    return nodes;
  }

  // Error-bound constant from the #2293 spec: |error| <= C * N * eps * scale.
  static constexpr Real bound_constant = 16;

  static Real bound(const int n, const Real scale) {
    return bound_constant * static_cast<Real>(n) *
           std::numeric_limits<Real>::epsilon() * scale;
  }

  static HostView equispaced_nodes(const int n) {
    HostView nodes("nodes", n);
    for (int k = 0; k < n; ++k) {
      nodes(k) = (n == 1) ? Real(0)
                          : Real(-1) + Real(2) * static_cast<Real>(k) /
                                           static_cast<Real>(n - 1);
    }
    return nodes;
  }

  // Coordinates that exercise endpoints, interior off-node points, points
  // within a few ulps of a node, and extrapolation on both sides.
  static std::vector<Real> probe_points(const HostView &nodes) {
    std::vector<Real> points = { Real(-1),    Real(1),   Real(0.3),
                                 Real(-0.71), Real(1.5), Real(-1.5) };
    const Real eps = std::numeric_limits<Real>::epsilon();
    for (std::size_t i = 0; i < nodes.extent(0); ++i) {
      points.push_back(nodes(i) + Real(4) * eps);
      points.push_back(nodes(i) - Real(4) * eps);
    }
    return points;
  }
};

using RealTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(EvaluateBasisTest, RealTypes);

TYPED_TEST(EvaluateBasisTest, IsCardinalAtExactNodes) {
  using Real = TypeParam;
  for (int n = 2; n <= 10; ++n) {
    const auto nodes = TestFixture::chebyshev_nodes(n);
    for (int i = 0; i < n; ++i) {
      const auto basis = specfem::quadrature::evaluate_basis(nodes, nodes(i));
      ASSERT_EQ(basis.values.extent(0), static_cast<std::size_t>(n));
      for (int j = 0; j < n; ++j) {
        EXPECT_NEAR(basis.values(j), (i == j) ? Real(1) : Real(0), Real(0))
            << "n=" << n << " node=" << i << " basis=" << j;
      }
    }
  }
}

TYPED_TEST(EvaluateBasisTest, SumsToOneWithZeroDerivativeSum) {
  using Real = TypeParam;
  for (int n = 2; n <= 10; ++n) {
    for (const auto &nodes : { TestFixture::chebyshev_nodes(n),
                               TestFixture::equispaced_nodes(n) }) {
      for (const Real x : TestFixture::probe_points(nodes)) {
        const auto basis = specfem::quadrature::evaluate_basis(nodes, x);
        Real sum = 0, derivative_sum = 0, lebesgue = 0, derivative_scale = 0;
        for (int j = 0; j < n; ++j) {
          sum += basis.values(j);
          derivative_sum += basis.derivatives(j);
          lebesgue += std::abs(basis.values(j));
          derivative_scale += std::abs(basis.derivatives(j));
        }
        EXPECT_NEAR(sum, Real(1), TestFixture::bound(n, lebesgue))
            << "n=" << n << " x=" << x;
        EXPECT_NEAR(derivative_sum, Real(0),
                    TestFixture::bound(n, derivative_scale))
            << "n=" << n << " x=" << x;
      }
    }
  }
}

// p(x) = sum_m c_m x^m with c_m = 1 / (m + 1), degree n - 1.
template <typename Real> Real polynomial(const int degree, const Real x) {
  Real value = 0;
  for (int m = degree; m >= 0; --m) {
    value = value * x + Real(1) / static_cast<Real>(m + 1);
  }
  return value;
}

template <typename Real>
Real polynomial_derivative(const int degree, const Real x) {
  Real value = 0;
  for (int m = degree; m >= 1; --m) {
    value = value * x + static_cast<Real>(m) / static_cast<Real>(m + 1);
  }
  return value;
}

TYPED_TEST(EvaluateBasisTest, ReproducesPolynomialsAndDerivatives) {
  using Real = TypeParam;
  for (int n = 1; n <= 10; ++n) {
    const int degree = n - 1;
    for (const auto &nodes : { TestFixture::chebyshev_nodes(std::max(n, 2)),
                               TestFixture::equispaced_nodes(n) }) {
      if (static_cast<int>(nodes.extent(0)) != n) {
        continue; // Chebyshev-Lobatto needs two nodes.
      }
      for (const Real x : TestFixture::probe_points(nodes)) {
        const auto basis = specfem::quadrature::evaluate_basis(nodes, x);
        Real value = 0, derivative = 0, value_scale = 0, derivative_scale = 0;
        for (int j = 0; j < n; ++j) {
          const Real p = polynomial(degree, nodes(j));
          value += p * basis.values(j);
          derivative += p * basis.derivatives(j);
          value_scale += std::abs(p * basis.values(j));
          derivative_scale += std::abs(p * basis.derivatives(j));
        }
        // Rounding of the nodal samples p(x_j) adds a term of the same form.
        EXPECT_NEAR(value, polynomial(degree, x),
                    TestFixture::bound(n, value_scale +
                                              std::abs(polynomial(degree, x))))
            << "n=" << n << " x=" << x;
        EXPECT_NEAR(derivative, polynomial_derivative(degree, x),
                    TestFixture::bound(
                        n, derivative_scale +
                               std::abs(polynomial_derivative(degree, x))))
            << "n=" << n << " x=" << x;
      }
    }
  }
}

TYPED_TEST(EvaluateBasisTest, SingleNodeIsConstant) {
  using Real = TypeParam;
  const auto nodes = TestFixture::make_nodes({ Real(0.25) });
  for (const Real x : { Real(-3), Real(0.25), Real(7) }) {
    const auto basis = specfem::quadrature::evaluate_basis(nodes, x);
    ASSERT_EQ(basis.values.extent(0), 1u);
    EXPECT_NEAR(basis.values(0), Real(1), Real(0));
    EXPECT_NEAR(basis.derivatives(0), Real(0), Real(0));
  }
}

TYPED_TEST(EvaluateBasisTest, PreservesSuppliedNodeOrder) {
  using Real = TypeParam;
  // Quadratic basis on {0.5, -1, 1}, worked by hand at x = 0.
  // l_0 = (x+1)(x-1) / ((1.5)(-0.5)) = 4/3 * (1 - x^2) -> 4/3 at x = 0
  // l_1 = (x-0.5)(x-1) / ((-1.5)(-2)) = (x^2 - 1.5x + 0.5)/3 -> 1/6
  // l_2 = (x-0.5)(x+1) / ((0.5)(2)) = x^2 + 0.5x - 0.5 -> -1/2
  // Derivatives at 0: -8/3 x -> 0, (2x - 1.5)/3 -> -1/2, 2x + 0.5 -> 1/2.
  const auto nodes = TestFixture::make_nodes({ Real(0.5), Real(-1), Real(1) });
  const auto basis = specfem::quadrature::evaluate_basis(nodes, Real(0));
  const Real tol = TestFixture::bound(3, Real(2));
  EXPECT_NEAR(basis.values(0), Real(4) / Real(3), tol);
  EXPECT_NEAR(basis.values(1), Real(1) / Real(6), tol);
  EXPECT_NEAR(basis.values(2), Real(-0.5), tol);
  EXPECT_NEAR(basis.derivatives(0), Real(0), tol);
  EXPECT_NEAR(basis.derivatives(1), Real(-0.5), tol);
  EXPECT_NEAR(basis.derivatives(2), Real(0.5), tol);
}

TYPED_TEST(EvaluateBasisTest, RejectsEmptyNodes) {
  const typename TestFixture::HostView nodes("nodes", 0);
  EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, 0.0),
               std::invalid_argument);
}

TYPED_TEST(EvaluateBasisTest, RejectsDuplicateNodes) {
  using Real = TypeParam;
  const auto nodes =
      TestFixture::make_nodes({ Real(-1), Real(0.5), Real(0.5) });
  EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, Real(0)),
               std::invalid_argument);
}

TYPED_TEST(EvaluateBasisTest, RejectsNonFiniteNodes) {
  using Real = TypeParam;
  for (const Real bad : { std::numeric_limits<Real>::quiet_NaN(),
                          std::numeric_limits<Real>::infinity(),
                          -std::numeric_limits<Real>::infinity() }) {
    const auto nodes = TestFixture::make_nodes({ Real(-1), bad, Real(1) });
    EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, Real(0)),
                 std::invalid_argument);
  }
}

TYPED_TEST(EvaluateBasisTest, RejectsNonFiniteCoordinate) {
  using Real = TypeParam;
  const auto nodes = TestFixture::chebyshev_nodes(4);
  for (const Real bad : { std::numeric_limits<Real>::quiet_NaN(),
                          std::numeric_limits<Real>::infinity(),
                          -std::numeric_limits<Real>::infinity() }) {
    EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, bad),
                 std::invalid_argument);
  }
}

TEST(EvaluateBasisFloatTest, RejectsCoordinateOverflowingFloat) {
  // 1e39 is a finite double but becomes infinite when converted to float.
  Kokkos::View<float *, Kokkos::LayoutRight, Kokkos::HostSpace> nodes("nodes",
                                                                      2);
  nodes(0) = -1;
  nodes(1) = 1;
  const double coordinate = 1e39;
  EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, coordinate),
               std::invalid_argument);
}

TYPED_TEST(EvaluateBasisTest, AcceptsViewKindsCallersPass) {
  using Real = TypeParam;
  const int n = 5;
  const Real x = Real(0.37);
  const auto reference_nodes = TestFixture::chebyshev_nodes(n);
  const auto reference =
      specfem::quadrature::evaluate_basis(reference_nodes, x);

  // The mesh's host mirror of a default-execution-space view (mesh.h_xi).
  typename Kokkos::View<Real *, Kokkos::DefaultExecutionSpace>::host_mirror_type
      mirror("mirror", n);
  // A strided column of a rank-two view.
  Kokkos::View<Real **, Kokkos::LayoutRight, Kokkos::HostSpace> matrix("matrix",
                                                                       n, 3);
  for (int i = 0; i < n; ++i) {
    mirror(i) = reference_nodes(i);
    matrix(i, 1) = reference_nodes(i);
  }
  const auto column = Kokkos::subview(matrix, Kokkos::ALL, 1);
  const Kokkos::View<const Real *, Kokkos::LayoutRight, Kokkos::HostSpace>
      const_nodes = reference_nodes;

  for (const auto &basis :
       { specfem::quadrature::evaluate_basis(mirror, x),
         specfem::quadrature::evaluate_basis(column, x),
         specfem::quadrature::evaluate_basis(const_nodes, x) }) {
    ASSERT_EQ(basis.values.extent(0), static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) {
      EXPECT_NEAR(basis.values(j), reference.values(j), Real(0));
      EXPECT_NEAR(basis.derivatives(j), reference.derivatives(j), Real(0));
    }
  }
}

TYPED_TEST(EvaluateBasisTest, HandlesNodesNearTheFloatingRange) {
  using Real = TypeParam;
  // b - (-b) and x - (-b) overflow Real, but every basis value is O(1).
  const Real b = std::numeric_limits<Real>::max() * Real(0.9);
  const Real tol = TestFixture::bound(3, Real(2));

  const auto two = TestFixture::make_nodes({ -b, b });
  const auto at_center = specfem::quadrature::evaluate_basis(two, Real(0));
  EXPECT_NEAR(at_center.values(0), Real(0.5), tol);
  EXPECT_NEAR(at_center.values(1), Real(0.5), tol);
  // dl/dx = -+1 / (2b), a small but representable number.
  const Real slope = Real(0.5) / b;
  EXPECT_NEAR(at_center.derivatives(0), -slope, slope * tol);
  EXPECT_NEAR(at_center.derivatives(1), slope, slope * tol);

  const auto at_node = specfem::quadrature::evaluate_basis(two, -b);
  EXPECT_NEAR(at_node.values(0), Real(1), Real(0));
  EXPECT_NEAR(at_node.values(1), Real(0), Real(0));

  // Worked by hand on {-b, 0, b} at x = b / 2: {-1/8, 3/4, 3/8}.
  const auto three = TestFixture::make_nodes({ -b, Real(0), b });
  const auto inside = specfem::quadrature::evaluate_basis(three, b / Real(2));
  EXPECT_NEAR(inside.values(0), Real(-0.125), tol);
  EXPECT_NEAR(inside.values(1), Real(0.75), tol);
  EXPECT_NEAR(inside.values(2), Real(0.375), tol);
}

TYPED_TEST(EvaluateBasisTest, RejectsResultsThatOverflow) {
  using Real = TypeParam;
  // l_0(x) on {-1, 0, 1} is x (x - 1) / 2, which exceeds max() here.
  const auto nodes = TestFixture::make_nodes({ Real(-1), Real(0), Real(1) });
  const Real far = Real(4) * std::sqrt(std::numeric_limits<Real>::max());
  EXPECT_THROW(specfem::quadrature::evaluate_basis(nodes, far),
               std::overflow_error);

  // Nodes four subnormal steps apart give derivatives near 1 / denorm_min.
  const Real step = std::numeric_limits<Real>::denorm_min();
  const auto close = TestFixture::make_nodes({ Real(0), Real(4) * step });
  EXPECT_THROW(specfem::quadrature::evaluate_basis(close, Real(0)),
               std::overflow_error);
}

// Lagrange bases are invariant under scaling: on nodes s * x_k the basis at
// s * x has the same values and derivatives divided by s. Checking this near
// the ends of the floating range catches any intermediate overflow or
// underflow, such as forming x_j - x_k for nodes near +-max().
TYPED_TEST(EvaluateBasisTest, IsInvariantUnderScalingAcrossTheFloatingRange) {
  using Real = TypeParam;
  const Real huge = std::numeric_limits<Real>::max() / Real(2);
  const Real tiny = std::numeric_limits<Real>::min() *
                    std::pow(Real(2), std::numeric_limits<Real>::digits);
  for (const Real scale : { huge, tiny }) {
    for (int n = 2; n <= 10; ++n) {
      const auto nodes = TestFixture::chebyshev_nodes(n);
      typename TestFixture::HostView scaled("scaled", n);
      for (int k = 0; k < n; ++k) {
        scaled(k) = scale * nodes(k);
      }
      for (const Real x : TestFixture::probe_points(nodes)) {
        const auto reference = specfem::quadrature::evaluate_basis(nodes, x);
        const auto basis =
            specfem::quadrature::evaluate_basis(scaled, scale * x);
        Real value_scale = 0, derivative_scale = 0;
        for (int j = 0; j < n; ++j) {
          value_scale += std::abs(reference.values(j));
          derivative_scale += std::abs(reference.derivatives(j));
        }
        for (int j = 0; j < n; ++j) {
          EXPECT_NEAR(basis.values(j), reference.values(j),
                      TestFixture::bound(n, value_scale))
              << "scale=" << scale << " n=" << n << " x=" << x << " j=" << j;
          // Derivatives near 1 / max() are subnormal, where rounding error is
          // absolute (denorm_min per operation) rather than relative.
          const Real subnormal_slack = Real(4) * static_cast<Real>(n) *
                                       std::numeric_limits<Real>::denorm_min() *
                                       scale;
          EXPECT_NEAR(basis.derivatives(j) * scale, reference.derivatives(j),
                      TestFixture::bound(n, derivative_scale) + subnormal_slack)
              << "scale=" << scale << " n=" << n << " x=" << x << " j=" << j;
        }
      }
    }
  }
}
