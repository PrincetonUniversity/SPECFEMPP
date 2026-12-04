#include "specfem/assembly/receivers/impl/compute_interpolant.hpp"
#include "specfem/point.hpp"
#include <Kokkos_Core.hpp>
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

// Quadratic basis on the nodes {-1, 0, 1}, written out by hand:
// l_0 = x (x - 1) / 2, l_1 = 1 - x^2, l_2 = x (x + 1) / 2.
static std::array<double, 3> quadratic_basis_2d(const double x) {
  return { x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2 };
}

static Kokkos::View<type_real *, Kokkos::LayoutRight, Kokkos::HostSpace>
three_nodes_2d() {
  Kokkos::View<type_real *, Kokkos::LayoutRight, Kokkos::HostSpace> nodes(
      "nodes", 3);
  nodes(0) = -1;
  nodes(1) = 0;
  nodes(2) = 1;
  return nodes;
}

class ReceiverInterpolant2DTest
    : public ::testing::TestWithParam<std::array<double, 2>> {};

TEST_P(ReceiverInterpolant2DTest, IsTensorProductOfAxisBases) {
  const auto [xi, gamma] = GetParam();
  const specfem::point::local_coordinates<specfem::element::dimension_tag::dim2>
      lcoord(0, static_cast<type_real>(xi), static_cast<type_real>(gamma));
  const int ncomponents = 2;
  Kokkos::View<type_real ***, Kokkos::LayoutRight, Kokkos::HostSpace>
      interpolant("interpolant", 3, 3, ncomponents);

  specfem::assembly::receivers_impl::compute_interpolant(
      lcoord, three_nodes_2d(), interpolant);

  const auto basis_xi = quadratic_basis_2d(xi);
  const auto basis_gamma = quadratic_basis_2d(gamma);
  for (int iz = 0; iz < 3; ++iz) {
    for (int ix = 0; ix < 3; ++ix) {
      const double expected = basis_xi[ix] * basis_gamma[iz];
      for (int ic = 0; ic < ncomponents; ++ic) {
        EXPECT_NEAR(interpolant(iz, ix, ic), expected, 1e-6)
            << "iz=" << iz << " ix=" << ix << " component=" << ic;
      }
    }
  }
}

// The last case lies outside the element (xi = 1.2), which receiver setup
// warns about and then extrapolates.
INSTANTIATE_TEST_SUITE_P(LocalCoordinates, ReceiverInterpolant2DTest,
                         ::testing::Values(std::array<double, 2>{ 0.0, 0.0 },
                                           std::array<double, 2>{ 0.25, -0.6 },
                                           std::array<double, 2>{ 1.0, -1.0 },
                                           std::array<double, 2>{ 1.2, -0.3 }));

TEST(ReceiverInterpolant2DExtentTest, RejectsOutputSizedForOtherNodeCount) {
  const specfem::point::local_coordinates<specfem::element::dimension_tag::dim2>
      lcoord(0, type_real(0.1), type_real(0.2));
  Kokkos::View<type_real ***, Kokkos::LayoutRight, Kokkos::HostSpace>
      interpolant("interpolant", 3, 2, 2);
  EXPECT_THROW(specfem::assembly::receivers_impl::compute_interpolant(
                   lcoord, three_nodes_2d(), interpolant),
               std::invalid_argument);
}
