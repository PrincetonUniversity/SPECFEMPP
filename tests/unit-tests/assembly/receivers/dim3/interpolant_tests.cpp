#include "specfem/assembly/receivers/impl/compute_interpolant.hpp"
#include "specfem/point.hpp"
#include <Kokkos_Core.hpp>
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

// Quadratic basis on the nodes {-1, 0, 1}, written out by hand:
// l_0 = x (x - 1) / 2, l_1 = 1 - x^2, l_2 = x (x + 1) / 2.
static std::array<double, 3> quadratic_basis_3d(const double x) {
  return { x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2 };
}

static Kokkos::View<type_real *, Kokkos::LayoutRight, Kokkos::HostSpace>
three_nodes_3d() {
  Kokkos::View<type_real *, Kokkos::LayoutRight, Kokkos::HostSpace> nodes(
      "nodes", 3);
  nodes(0) = -1;
  nodes(1) = 0;
  nodes(2) = 1;
  return nodes;
}

class ReceiverInterpolant3DTest
    : public ::testing::TestWithParam<std::array<double, 3>> {};

TEST_P(ReceiverInterpolant3DTest, IsTensorProductOfAxisBases) {
  const auto [xi, eta, gamma] = GetParam();
  const specfem::point::local_coordinates<specfem::element::dimension_tag::dim3>
      lcoord(0, static_cast<type_real>(xi), static_cast<type_real>(eta),
             static_cast<type_real>(gamma));
  const int ncomponents = 3;
  Kokkos::View<type_real ****, Kokkos::LayoutRight, Kokkos::HostSpace>
      interpolant("interpolant", 3, 3, 3, ncomponents);

  specfem::assembly::receivers_impl::compute_interpolant(
      lcoord, three_nodes_3d(), interpolant);

  const auto basis_xi = quadratic_basis_3d(xi);
  const auto basis_eta = quadratic_basis_3d(eta);
  const auto basis_gamma = quadratic_basis_3d(gamma);
  for (int iz = 0; iz < 3; ++iz) {
    for (int iy = 0; iy < 3; ++iy) {
      for (int ix = 0; ix < 3; ++ix) {
        const double expected = basis_xi[ix] * basis_eta[iy] * basis_gamma[iz];
        for (int ic = 0; ic < ncomponents; ++ic) {
          EXPECT_NEAR(interpolant(iz, iy, ix, ic), expected, 1e-6)
              << "iz=" << iz << " iy=" << iy << " ix=" << ix
              << " component=" << ic;
        }
      }
    }
  }
}

// The last case lies outside the element (xi = 1.2, eta = -1.1).
INSTANTIATE_TEST_SUITE_P(
    LocalCoordinates, ReceiverInterpolant3DTest,
    ::testing::Values(std::array<double, 3>{ 0.0, 0.0, 0.0 },
                      std::array<double, 3>{ 0.25, 0.7, -0.6 },
                      std::array<double, 3>{ 1.0, -1.0, 0.5 },
                      std::array<double, 3>{ 1.2, -1.1, 0.3 }));

TEST(ReceiverInterpolant3DExtentTest, RejectsOutputSizedForOtherNodeCount) {
  const specfem::point::local_coordinates<specfem::element::dimension_tag::dim3>
      lcoord(0, type_real(0.1), type_real(0.2), type_real(0.3));
  Kokkos::View<type_real ****, Kokkos::LayoutRight, Kokkos::HostSpace>
      interpolant("interpolant", 3, 3, 2, 3);
  EXPECT_THROW(specfem::assembly::receivers_impl::compute_interpolant(
                   lcoord, three_nodes_3d(), interpolant),
               std::invalid_argument);
}
