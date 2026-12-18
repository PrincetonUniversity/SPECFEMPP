/**
 * @file jacobian_matrix.cpp
 * @brief Unit tests for 3D Jacobian matrix computation in spectral element
 * assembly.
 *
 * This file contains comprehensive tests for validating the Jacobian matrix
 * computation in 3D spectral element methods. The Jacobian matrix represents
 * the transformation between reference coordinates \f$(\xi, \eta, \gamma)\f$
 * and physical coordinates
 * \f$(x, y, z)\f$ for hexahedral spectral elements.
 *
 * @details The tests verify:
 * - Correct allocation and dimensioning of Jacobian matrix storage
 * - Accurate computation of partial derivatives (\f$\xi_x, \xi_y, \xi_z\f$,
 * etc.)
 * - Proper Jacobian determinant calculation
 * - Consistency between host and device memory layouts
 * - Validation against analytical solutions for simple element geometries
 *
 * The Jacobian transformation is fundamental to spectral element methods as it
 * enables the mapping from the reference element \f$[-1,1]^3\f$ to arbitrary
 * hexahedral elements in physical space, allowing for accurate integration and
 * differentiation operations.
 *
 * @see specfem::assembly::jacobian_matrix
 * @see specfem::jacobian::compute_jacobian
 * @see ExpectedJacobian3D for test data structures
 */

#include "../test_fixture.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/enums.hpp"
#include "specfem/globe/radial_flags.hpp"
#include "specfem/io.hpp"
#include "specfem/jacobian.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "gtest/gtest.h"
#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/**
 * @brief Macro for validating Kokkos View allocation with expected dimensions.
 *
 * This macro performs comprehensive dimension checking for 4D Kokkos Views used
 * in Jacobian matrix storage. It validates that each dimension matches the
 * expected values for spectral element discretization:
 * - Extent 0: Number of spectral elements (nspec)
 * - Extent 1: Number of GLL points in z direction (ngllz)
 * - Extent 2: Number of GLL points in y direction (nglly)
 * - Extent 3: Number of GLL points in x direction (ngllx)
 *
 * @param view The Kokkos View to validate
 * @param nspec Expected number of spectral elements
 * @param ngllz Expected number of GLL points in z direction
 * @param nglly Expected number of GLL points in y direction
 * @param ngllx Expected number of GLL points in x direction
 *
 * @note The macro provides detailed error messages indicating which dimension
 *       failed validation and the expected vs. actual values.
 */
#define CHECK_VIEW_ALLOCATION(view, nspec, ngllz, nglly, ngllx)                \
  ASSERT_TRUE(view.extent(0) == nspec)                                         \
      << "View extent 0 mismatch. Expected: " << nspec                         \
      << ", Got: " << view.extent(0) << std::endl;                             \
  ASSERT_TRUE(view.extent(1) == ngllz)                                         \
      << "View extent 1 mismatch. Expected: " << ngllz                         \
      << ", Got: " << view.extent(1) << std::endl;                             \
  ASSERT_TRUE(view.extent(2) == nglly)                                         \
      << "View extent 2 mismatch. Expected: " << nglly                         \
      << ", Got: " << view.extent(2) << std::endl;                             \
  ASSERT_TRUE(view.extent(3) == ngllx)                                         \
      << "View extent 3 mismatch. Expected: " << ngllx                         \
      << ", Got: " << view.extent(3) << std::endl;

namespace specfem::assembly_test {

/**
 * @brief Container for total GLL point configuration in 3D spectral elements.
 *
 * This structure encapsulates the discretization parameters that define the
 * number of Gauss-Lobatto-Legendre (GLL) quadrature points in each spatial
 * dimension for a 3D spectral element mesh.
 *
 * @details In spectral element methods, each hexahedral element is discretized
 * using tensor products of 1D GLL quadrature points. This structure stores
 * the total configuration for the entire mesh.
 */
struct GridExtents {
  int ngllx;     ///< Number of GLL points in x direction
  int nglly;     ///< Number of GLL points in y direction
  int ngllz;     ///< Number of GLL points in z direction
  int nelements; ///< Total number of elements in the mesh

  /**
   * @brief Constructor for GLL point configuration.
   *
   * @param ngllx Number of GLL points in x direction
   * @param nglly Number of GLL points in y direction
   * @param ngllz Number of GLL points in z direction
   * @param nelements Total number of spectral elements
   */
  GridExtents(int ngllx, int nglly, int ngllz, int nelements)
      : ngllx(ngllx), nglly(nglly), ngllz(ngllz), nelements(nelements) {}
};

/**
 * @brief Test fixture for a single 3D hexahedral spectral element.
 *
 * This class represents a single hexahedral spectral element with its geometric
 * properties and control node coordinates. It provides functionality to convert
 * coordinate data into Kokkos Views compatible with SPECFEM++ data structures.
 *
 * @details The element stores:
 * - Element identifier for test organization
 * - Number of control nodes (typically 8 for hexahedral elements)
 * - 3D coordinates of all control nodes in physical space
 *
 * The coordinate transformation follows the standard hexahedral element
 * ordering convention used in SPECFEM++ for consistent geometric
 * representation.
 */
struct Element3D {
  int element_id;                ///< Unique identifier for the element
  int control_nodes_per_element; ///< Number of control nodes (typically 8 for
                                 ///< hex elements)

private:
  std::vector<std::array<type_real, 3>> _coordinates; ///< Private storage for
                                                      ///< 3D coordinates

public:
  /**
   * @brief Constructor for 3D spectral element.
   *
   * @param element_id Unique identifier for this element
   * @param control_nodes_per_element Number of control nodes (typically 8)
   * @param coords Initializer list of 3D coordinate arrays {x, y, z}
   *
   * @note The coordinate ordering should follow the standard hexahedral
   *       element convention used in SPECFEM++.
   */
  Element3D(int element_id, int control_nodes_per_element,
            const std::initializer_list<std::array<type_real, 3>> &coords)
      : element_id(element_id),
        control_nodes_per_element(control_nodes_per_element),
        _coordinates(coords) {
    int i = 0;
    for (const auto &coord : coords) {
      _coordinates[i] = coord;
      ++i;
    }
  }

  /**
   * @brief Convert stored coordinates to Kokkos View format.
   *
   * This method transforms the internally stored coordinate data into a
   * Kokkos HostSpace View that is compatible with SPECFEM++ Jacobian
   * computation routines.
   *
   * @return Kokkos View containing global coordinates for all control nodes
   *
   * @note The returned view uses HostSpace memory and contains
   *       specfem::point::global_coordinates data structures.
   */
  const Kokkos::View<specfem::point::global_coordinates<
                         specfem::element::dimension_tag::dim3> *,
                     Kokkos::HostSpace>
  coordinates() const {
    const int npoints = static_cast<int>(_coordinates.size());
    Kokkos::View<specfem::point::global_coordinates<
                     specfem::element::dimension_tag::dim3> *,
                 Kokkos::HostSpace>
        coord_view("coord_view", npoints);
    for (int i = 0; i < npoints; ++i) {
      coord_view(i) = { _coordinates[i][0], _coordinates[i][1],
                        _coordinates[i][2] };
    }
    return coord_view;
  }
};

/**
 * @brief Expected results container for 3D Jacobian matrix validation.
 *
 * This structure encapsulates the expected configuration and validation logic
 * for testing 3D Jacobian matrix computations. It stores reference element
 * geometries and provides comprehensive validation against computed results.
 *
 * @details The validator performs multi-level verification:
 * 1. **Dimensional consistency**: Validates mesh parameters (nspec, ngll*)
 * 2. **Memory allocation**: Ensures all Kokkos Views are properly allocated
 * 3. **Mathematical accuracy**: Compares computed vs. analytical Jacobian
 * values
 * 4. **Point-wise validation**: Tests every GLL quadrature point in every
 * element
 *
 * The validation process uses analytical Jacobian computation via
 * specfem::jacobian::compute_jacobian() and compares results at each
 * GLL point with a specified tolerance.
 */
struct ExpectedJacobian3D {
  constexpr static specfem::element::dimension_tag dimension =
      specfem::element::dimension_tag::dim3; ///< Compile-time dimension
                                             ///< specification

  GridExtents total_gll_points;    ///< GLL discretization parameters
  std::vector<Element3D> elements; ///< Collection of test elements

  /**
   * @brief Constructor for expected Jacobian validation data.
   *
   * @param total_gll_points GLL point configuration for the mesh
   * @param elements Initializer list of Element3D test cases
   */
  ExpectedJacobian3D(GridExtents total_gll_points,
                     const std::initializer_list<Element3D> &elements)
      : total_gll_points(total_gll_points), elements(elements) {}

  /**
   * @brief Comprehensive validation of computed Jacobian matrix.
   *
   * This method performs exhaustive testing of the Jacobian matrix computation
   * including dimensional verification, memory allocation checks, and
   * point-wise mathematical validation against analytical solutions.
   *
   * @param jacobian_matrix The computed Jacobian matrix to validate
   *
   * @details Validation steps:
   * 1. **Parameter Validation**: Checks nspec, ngllx, nglly, ngllz consistency
   * 2. **Memory Layout Validation**: Verifies all device and host View
   * allocations
   * 3. **Quadrature Setup**: Initializes GLL quadrature points for integration
   * 4. **Point-wise Comparison**: For each element and GLL point:
   *    - Computes analytical Jacobian using reference implementation
   *    - Extracts computed values from jacobian_matrix
   *    - Performs tolerance-based comparison (1e-6 default)
   *
   * @note The validation uses specfem::assembly::load_on_host() to extract
   *       point-specific Jacobian data and
   * specfem::jacobian::compute_jacobian() for analytical reference values.
   *
   * @throws AssertionError if any validation step fails, with detailed
   *         error messages indicating the failure location and expected vs.
   * actual values.
   */
  void check(const specfem::assembly::jacobian_matrix<dimension>
                 &jacobian_matrix) const {

    // Validate mesh configuration parameters
    ASSERT_EQ(jacobian_matrix.nspec, total_gll_points.nelements)
        << "Total number of elements mismatch. "
        << "Expected: " << total_gll_points.nelements << ", "
        << "Got: " << jacobian_matrix.nspec << std::endl;
    ASSERT_EQ(jacobian_matrix.ngllx, total_gll_points.ngllx)
        << "Total number of GLL points in x direction mismatch. "
        << "Expected: " << total_gll_points.ngllx << ", "
        << "Got: " << jacobian_matrix.ngllx << std::endl;
    ASSERT_EQ(jacobian_matrix.nglly, total_gll_points.nglly)
        << "Total number of GLL points in y direction mismatch. "
        << "Expected: " << total_gll_points.nglly << ", "
        << "Got: " << jacobian_matrix.nglly << std::endl;
    ASSERT_EQ(jacobian_matrix.ngllz, total_gll_points.ngllz)
        << "Total number of GLL points in z direction mismatch. "
        << "Expected: " << total_gll_points.ngllz << ", "
        << "Got: " << jacobian_matrix.ngllz << std::endl;

    // Extract dimensions for validation
    const int nspec = jacobian_matrix.nspec;
    const int ngllx = jacobian_matrix.ngllx;
    const int nglly = jacobian_matrix.nglly;
    const int ngllz = jacobian_matrix.ngllz;

    // Initialize GLL quadrature for coordinate transformations
    const auto quadrature = []() {
      specfem::quadrature::gll::gll gll{};
      return specfem::quadrature::quadratures(gll);
    }();

    // Validate host mirror View allocations for partial derivatives
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_xix, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_xiy, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_xiz, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_etax, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_etay, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_etaz, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_gammax, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_gammay, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_gammaz, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.h_jacobian, nspec, ngllz, nglly,
                          ngllx);

    // Validate device View allocations for partial derivatives
    CHECK_VIEW_ALLOCATION(jacobian_matrix.xix, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.xiy, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.xiz, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.etax, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.etay, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.etaz, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.gammax, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.gammay, nspec, ngllz, nglly, ngllx);
    CHECK_VIEW_ALLOCATION(jacobian_matrix.gammaz, nspec, ngllz, nglly, ngllx);

    // Extract GLL quadrature points for coordinate transformation
    const auto xi = quadrature.gll.get_hxi();

    // Point-wise Jacobian validation for all elements and GLL points
    for (const auto &element : elements) {
      const int ispec = element.element_id;
      const auto expected_coord = element.coordinates();

      // Iterate through all GLL points in 3D (z, y, x order)
      for (int iz = 0; iz < ngllz; ++iz) {
        for (int iy = 0; iy < nglly; ++iy) {
          for (int ix = 0; ix < ngllx; ++ix) {
            // Extract reference coordinates for this GLL point
            const type_real xil = xi(ix);
            const type_real etal = xi(iy);
            const type_real zetal = xi(iz);

            // Compute analytical Jacobian matrix using reference implementation
            const auto expected_jacobian = specfem::jacobian::compute_jacobian(
                expected_coord, element.control_nodes_per_element, xil, etal,
                zetal);

            // Extract computed Jacobian data from assembly structure
            const auto point_jacobian = [&]()
                -> specfem::point::jacobian_matrix<dimension, true, false> {
              specfem::point::jacobian_matrix<dimension, true, false>
                  point_jacobian;
              specfem::assembly::load_on_host(
                  specfem::point::index<dimension, false>(ispec, iz, iy, ix),
                  jacobian_matrix, point_jacobian);
              return point_jacobian;
            }();

            // Perform tolerance-based comparison of Jacobian matrices
            EXPECT_TRUE(expected_jacobian == point_jacobian)
                << "Jacobian matrix mismatch at element " << ispec
                << ", GLL point (" << ix << ", " << iy << ", " << iz << ").";
          }
        }
      }
    }

    const auto [found, bad_points] = jacobian_matrix.check_small_jacobian();
    EXPECT_FALSE(found)
        << "Small Jacobian determinant detected in the computed matrix.";

    SUCCEED()
        << "Jacobian matrix check passed for all elements and GLL points.";
  }
};

} // namespace specfem::assembly_test

using namespace specfem::assembly_test;

/**
 * @brief Ground truth test data for 3D Jacobian matrix validation.
 *
 * This section defines reference test cases with known geometric configurations
 * and expected Jacobian matrix behavior. Each test case represents a specific
 * element geometry that exercises different aspects of the Jacobian
 * computation.
 *
 * @details Current test cases:
 * - **EightNodeElastic**: Standard hexahedral element with uniform geometry
 *   - Configuration: 5×5×5 GLL points, 8 spectral elements
 *   - Geometry: Regular rectangular parallelepiped (50000×40000×30000 units)
 *   - Purpose: Validates basic Jacobian computation for well-conditioned
 * elements
 *   - Expected behavior: Uniform Jacobian across all GLL points due to regular
 * geometry
 *
 * @note When adding new test cases, focus on geometries that might reveal
 *       computational issues:
 *       - High aspect ratio elements
 *       - Severely distorted or skewed elements
 *       - Elements with curved boundaries
 *       - Near-degenerate configurations
 *
 * @warning The coordinate ordering must follow SPECFEM++ hexahedral element
 *          conventions for consistent geometric representation.
 */
static const std::unordered_map<std::string, ExpectedJacobian3D>
    expected_jacobians_3d = {
      { "EightNodeElastic",
        { { 5, 5, 5, 8 }, // GLL configuration: ngllx, nglly, ngllz, nelements
          { { 0,          // Element ID
              8,          // Control nodes per element (hexahedral)
              {
                  // Control node coordinates {x, y, z} in SPECFEM++ ordering
                  { 0.0, 0.0, -60000.0 },         // Node 0: bottom-front-left
                  { 50000.0, 0.0, -60000.0 },     // Node 1: bottom-front-right
                  { 50000.0, 40000.0, -60000.0 }, // Node 2: bottom-back-right
                  { 0.0, 40000.0, -60000.0 },     // Node 3: bottom-back-left
                  { 0.0, 0.0, -30000.0 },         // Node 4: top-front-left
                  { 50000.0, 0.0, -30000.0 },     // Node 5: top-front-right
                  { 50000.0, 40000.0, -30000.0 }, // Node 6: top-back-right
                  { 0.0, 40000.0, -30000.0 }      // Node 7: top-back-left
              } } } } },
      { "EightNodeElasticCosserat",
        { { 5, 5, 5, 8 }, // GLL configuration: ngllx, nglly, ngllz, nelements
          { { 0,          // Element ID
              8,          // Control nodes per element (hexahedral)
              {
                  // Control node coordinates {x, y, z} in SPECFEM++ ordering
                  { 0.0, 0.0, -60000.0 },         // Node 0: bottom-front-left
                  { 50000.0, 0.0, -60000.0 },     // Node 1: bottom-front-right
                  { 50000.0, 40000.0, -60000.0 }, // Node 2: bottom-back-right
                  { 0.0, 40000.0, -60000.0 },     // Node 3: bottom-back-left
                  { 0.0, 0.0, -30000.0 },         // Node 4: top-front-left
                  { 50000.0, 0.0, -30000.0 },     // Node 5: top-front-right
                  { 50000.0, 40000.0, -30000.0 }, // Node 6: top-back-right
                  { 0.0, 40000.0, -30000.0 }      // Node 7: top-back-left
              } } } } }
    };

/**
 * @brief Parameterized test for 3D Jacobian matrix computation validation.
 *
 * This test validates the Jacobian matrix computation for 3D spectral elements
 * using parameterized test cases. Each test case represents a different
 * geometric configuration and validates both the structural integrity and
 * mathematical accuracy of the computed Jacobian matrices.
 *
 * @details Test execution flow:
 * 1. **Parameter Retrieval**: Gets test case name from parameterized test
 * framework
 * 2. **Data Validation**: Ensures expected results exist for the test case
 * 3. **Assembly Access**: Retrieves computed Jacobian matrix from test assembly
 * 4. **Comprehensive Validation**: Delegates to ExpectedJacobian3D::check()
 * for:
 *    - Dimensional consistency verification
 *    - Memory allocation validation
 *    - Point-wise mathematical accuracy testing
 *
 * @note The test uses GoogleTest's parameterized testing framework, allowing
 *       multiple geometric configurations to be tested with the same validation
 * logic.
 *
 * @param param_name Test case identifier (e.g., "EightNodeElastic")
 *
 * @warning If no expected data exists for a test case, the test is skipped
 *          with an appropriate message rather than failing.
 *
 * @see Assembly3DTest for test fixture implementation
 * @see expected_jacobians_3d for available test case configurations
 */
TEST_P(Assembly3DTest, JacobianMatrix) {
  const auto &param_name = GetParam();

  if (expected_jacobians_3d.find(param_name) == expected_jacobians_3d.end()) {
    GTEST_SKIP() << "No expected jacobian matrix data available for test case '"
                 << param_name << "'.";
    return;
  }

  const auto &assembly = getAssembly();
  const auto &jacobian_matrix = assembly.jacobian_matrix;
  const auto &expected_jacobian = expected_jacobians_3d.at(param_name);
  expected_jacobian.check(jacobian_matrix);
}

TEST(JacobianMatrixConditioning, UsesAnElementLocalScale) {
  specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>
      jacobian(1, 2, 2, 2);
  for (int iz = 0; iz < 2; ++iz) {
    for (int iy = 0; iy < 2; ++iy) {
      for (int ix = 0; ix < 2; ++ix) {
        jacobian.h_jacobian(0, iz, iy, ix) = 1.0e-20;
      }
    }
  }
  EXPECT_FALSE(std::get<0>(jacobian.check_small_jacobian()))
      << "a small absolute determinant is valid at a consistent element scale";

  jacobian.h_jacobian(0, 0, 0, 0) = 1.0e-30;
  const auto [found, bad_points] = jacobian.check_small_jacobian();
  ASSERT_TRUE(found);
  ASSERT_TRUE(bad_points(0).has_value());
  EXPECT_EQ(bad_points(0)->ix, 0);
  EXPECT_LT(bad_points(0)->jacobian / bad_points(0)->scale, 1.0e-6);
}

TEST(JacobianMatrixConditioning, ReturnsOneOptionalPerElement) {
  specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>
      jacobian(5, 2, 2, 2);
  specfem::experimental::layout::fill(jacobian.h_jacobian, type_real(1));
  jacobian.h_jacobian(1, 1, 0, 1) = -2;
  jacobian.h_jacobian(2, 0, 1, 0) = 0;
  jacobian.h_jacobian(3, 1, 1, 1) = 1.0e-8;

  const auto [found, bad_points] = jacobian.check_small_jacobian();
  ASSERT_TRUE(found);
  ASSERT_EQ(bad_points.extent(0), 5);
  EXPECT_FALSE(bad_points(0).has_value());
  EXPECT_FALSE(bad_points(4).has_value());
  ASSERT_TRUE(bad_points(1).has_value());
  EXPECT_EQ(bad_points(1)->jacobian, -2);
  EXPECT_EQ(bad_points(1)->ix, 1);
  EXPECT_EQ(bad_points(1)->iy, 0);
  EXPECT_EQ(bad_points(1)->iz, 1);
  ASSERT_TRUE(bad_points(2).has_value());
  EXPECT_EQ(bad_points(2)->jacobian, 0);
  ASSERT_TRUE(bad_points(3).has_value());
  EXPECT_LT(bad_points(3)->jacobian / bad_points(3)->scale, 1.0e-6);

  specfem::experimental::layout::fill(jacobian.h_jacobian, type_real(1));
  const auto [valid_found, valid_points] = jacobian.check_small_jacobian();
  EXPECT_FALSE(valid_found);
  for (int ispec = 0; ispec < 5; ++ispec) {
    EXPECT_FALSE(valid_points(ispec).has_value());
  }
}

TEST(JacobianMatrixConditioning, EmptyMeshHasNoBadPoints) {
  specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>
      jacobian(0, 2, 2, 2);
  const auto [found, bad_points] = jacobian.check_small_jacobian();
  EXPECT_FALSE(found);
  EXPECT_EQ(bad_points.extent(0), 0);
}

TEST(JacobianMatrixConditioning, PreservesFirstNonfiniteLocation) {
  for (const type_real invalid :
       { std::numeric_limits<type_real>::infinity(),
         -std::numeric_limits<type_real>::infinity(),
         std::numeric_limits<type_real>::quiet_NaN() }) {
    specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>
        jacobian(1, 2, 2, 2);
    for (int iz = 0; iz < 2; ++iz) {
      for (int iy = 0; iy < 2; ++iy) {
        for (int ix = 0; ix < 2; ++ix) {
          jacobian.h_jacobian(0, iz, iy, ix) = 1;
        }
      }
    }
    jacobian.h_jacobian(0, 0, 0, 1) = invalid;
    jacobian.h_jacobian(0, 1, 1, 0) =
        std::numeric_limits<type_real>::quiet_NaN();
    jacobian.h_jacobian(0, 1, 1, 1) = -0.5;
    const auto [found, bad_points] = jacobian.check_small_jacobian();
    ASSERT_TRUE(found);
    ASSERT_TRUE(bad_points(0).has_value());
    const auto &diagnostic = *bad_points(0);
    EXPECT_FALSE(std::isfinite(diagnostic.jacobian));
    EXPECT_EQ(diagnostic.ix, 1);
    EXPECT_EQ(diagnostic.iy, 0);
    EXPECT_EQ(diagnostic.iz, 0);
  }
}

namespace globe_jacobian_test_impl {

constexpr auto dimension = specfem::element::dimension_tag::dim3;
const std::string database_path =
    "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
    "proc000000_specfempp_database.bin";

struct GlobeAssemblyFixture {
  specfem::assembly::assembly<dimension> assembly;
  double expected_volume = 0;
};

GlobeAssemblyFixture make_assembly() {
  const auto raw_mesh = specfem::io::read_globe_mesh(
      database_path, specfem::attenuation::Setup{});
  const auto &planet = raw_mesh.globe.planet_constants.value();
  const double equatorial_radius = planet.r_planet();
  const double polar_radius =
      equatorial_radius * std::sqrt(planet.one_minus_f_squared());
  const double expected_volume = (4.0 / 3.0) * std::numbers::pi *
                                 equatorial_radius * equatorial_radius *
                                 polar_radius / 6.0;

  specfem::quadrature::gll::gll gll{};
  const specfem::quadrature::quadratures quadrature(gll);

  specfem::assembly::assembly<dimension> assembly;
  assembly.mesh = { raw_mesh.nspec,
                    raw_mesh.control_nodes.ngnod,
                    raw_mesh.element_grid.ngllz,
                    raw_mesh.element_grid.nglly,
                    raw_mesh.element_grid.ngllx,
                    raw_mesh.tags,
                    raw_mesh.adjacency_graph,
                    raw_mesh.control_nodes,
                    quadrature,
                    raw_mesh.globe.reference_coordinates };
  assembly.element_types = { raw_mesh.nspec, assembly.mesh.element_grid,
                             assembly.mesh, raw_mesh.tags,
                             raw_mesh.globe.element_context };
  assembly.jacobian_matrix = { assembly.mesh };
  return { std::move(assembly), expected_volume };
}

} // namespace globe_jacobian_test_impl

TEST(GlobeJacobianMatrix, ValidatesCurvedAndCentralCubeElements) {
  auto fixture = globe_jacobian_test_impl::make_assembly();
  auto &assembly = fixture.assembly;
  const auto [found, bad_points] =
      assembly.jacobian_matrix.check_small_jacobian();
  ASSERT_FALSE(found);
  for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
    EXPECT_FALSE(bad_points(ispec).has_value());
  }

  double volume = 0;

  const int fictitious_flag =
      static_cast<int>(specfem::globe::radial_flag::fictitious_cube);
  for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
    const int idoubling = assembly.element_types.idoubling(ispec);
    ASSERT_NE(idoubling, fictitious_flag) << "element " << ispec;

    for (int iz = 0; iz < assembly.mesh.element_grid.ngllz; ++iz) {
      for (int iy = 0; iy < assembly.mesh.element_grid.nglly; ++iy) {
        for (int ix = 0; ix < assembly.mesh.element_grid.ngllx; ++ix) {
          const type_real jacobian =
              assembly.jacobian_matrix.h_jacobian(ispec, iz, iy, ix);
          ASSERT_TRUE(std::isfinite(jacobian)) << "element " << ispec;
          ASSERT_GT(jacobian, 0) << "element " << ispec;
          volume += jacobian * assembly.mesh.h_weights(ix) *
                    assembly.mesh.h_weights(iy) * assembly.mesh.h_weights(iz);
        }
      }
    }
  }

  EXPECT_TRUE(std::isfinite(volume));
  EXPECT_GT(volume, 0);
  EXPECT_LT(std::abs(volume - fixture.expected_volume) /
                fixture.expected_volume,
            1.0e-3);

  constexpr int permuted_element = 0;
  for (int component = 0; component < 3; ++component) {
    std::swap(assembly.mesh.h_control_node_coordinates(permuted_element, 0,
                                                       component),
              assembly.mesh.h_control_node_coordinates(permuted_element, 1,
                                                       component));
  }
  Kokkos::deep_copy(assembly.mesh.control_node_coordinates,
                    assembly.mesh.h_control_node_coordinates);
  assembly.jacobian_matrix = { assembly.mesh };

  const auto [permuted_found, permuted_points] =
      assembly.jacobian_matrix.check_small_jacobian();
  ASSERT_TRUE(permuted_found);
  ASSERT_TRUE(permuted_points(permuted_element).has_value());

  assembly.element_types.idoubling(permuted_element) =
      static_cast<int>(specfem::globe::radial_flag::middle_central_cube);
  try {
    assembly.check_jacobian_matrix();
    FAIL() << "permuted hex27 anchors must fail Jacobian validation";
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("element=0"), std::string::npos);
    EXPECT_NE(message.find("region="), std::string::npos);
    EXPECT_NE(message.find("radius_km="), std::string::npos);
    EXPECT_NE(message.find("idoubling="), std::string::npos);
    EXPECT_NE(message.find("jacobian="), std::string::npos);
    EXPECT_NE(message.find("central_cube=true"), std::string::npos);
  }
}

TEST(GlobeJacobianMatrix, ReportsFailingPointLocation) {
  auto fixture = globe_jacobian_test_impl::make_assembly();
  auto &assembly = fixture.assembly;
  assembly.jacobian_matrix.h_jacobian(0, 0, 0, 0) =
      std::numeric_limits<type_real>::infinity();
  for (int location = 0; location < 3; ++location) {
    // Equator at 90 degrees east, north pole, and the origin.
    assembly.mesh.h_coord(0, 0, 0, 0, 0) = 0;
    assembly.mesh.h_coord(0, 0, 0, 0, 1) = location == 0 ? 1000 : 0;
    assembly.mesh.h_coord(0, 0, 0, 0, 2) = location == 1 ? 1000 : 0;
    try {
      assembly.check_jacobian_matrix();
      FAIL() << "nonfinite determinant must fail validation";
    } catch (const std::runtime_error &error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("reason=nonfinite_determinant"),
                std::string::npos);
      EXPECT_NE(message.find("gll=(0,0,0)"), std::string::npos);
      if (location == 0) {
        EXPECT_NE(message.find("radius_km=1 geocentric_lat_deg=0 lon_deg=90"),
                  std::string::npos);
      } else if (location == 1) {
        EXPECT_NE(message.find("geocentric_lat_deg=90 lon_deg=undefined"),
                  std::string::npos);
      } else {
        EXPECT_NE(message.find("radius_km=0 geocentric_lat_deg=undefined "
                               "lon_deg=undefined"),
                  std::string::npos);
      }
    }
  }
}
