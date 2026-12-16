#include "source.hpp"
#include "source/dim2/tensor_sources/moment_tensor_source.hpp"
#include "source/dim2/tensor_sources/spin_tensor_source.hpp"
#include "source/dim2/vector_sources/adjoint_source.hpp"
#include "source/dim2/vector_sources/cosserat_force_source.hpp"
#include "source/dim2/vector_sources/external_source.hpp"
#include "source/dim2/vector_sources/force_source.hpp"
#include "source/dim3/tensor_sources/moment_tensor_source.hpp"
#include "source/dim3/tensor_sources/spin_tensor_source.hpp"
#include "source/dim3/vector_sources/cosserat_force_source.hpp"
#include "source/dim3/vector_sources/force_source.hpp"
#include <gtest/gtest.h>

// Type definitions for 2D sources
using SourceTypes = ::testing::Types<
    specfem::sources::force<specfem::element::dimension_tag::dim2>,
    specfem::sources::external<specfem::element::dimension_tag::dim2>,
    specfem::sources::cosserat_force<specfem::element::dimension_tag::dim2>,
    specfem::sources::adjoint_source<specfem::element::dimension_tag::dim2>,
    specfem::sources::moment_tensor<specfem::element::dimension_tag::dim2>,
    specfem::sources::spin_tensor<specfem::element::dimension_tag::dim2>,
    specfem::sources::force<specfem::element::dimension_tag::dim3>,
    specfem::sources::cosserat_force<specfem::element::dimension_tag::dim3>,
    specfem::sources::moment_tensor<specfem::element::dimension_tag::dim3>,
    specfem::sources::spin_tensor<specfem::element::dimension_tag::dim3>>;

// Template test fixture for all sources
template <typename T> class SourceTest : public ::testing::Test {
protected:
  using SourceType = T;
  // Extract dimension tag from the source type
  static constexpr auto DimensionTag = T::dimension_tag;
};

// Test name generators
struct SourceTestNameGenerator {
  template <typename T> static std::string GetName(int) {
    return std::string(T::name);
  }
};

// Register the typed test suites with name generators
TYPED_TEST_SUITE(SourceTest, SourceTypes);

// Source typed tests, Source Parameters and Solutions (SPS)
TYPED_TEST(SourceTest, Type) {
  using SourceType = typename TestFixture::SourceType;
  constexpr auto DimensionTag = TestFixture::DimensionTag;

  auto parameters_and_solutions =
      get_parameters_and_solutions<DimensionTag, SourceType>();

  for (const auto &param_solution : parameters_and_solutions) {
    const auto &parameters = std::get<0>(param_solution);
    const auto &solution = std::get<1>(param_solution);
    test_source<DimensionTag, SourceType>(parameters, solution);
  }
}

// The 2D Cosserat force source must use the same angle convention as the 2D
// force source: its translational components are f times the force source
// direction vector, and its rotational component is fc.
class CosseratForceAngleConvention2DTest
    : public ::testing::TestWithParam<type_real> {};

TEST_P(CosseratForceAngleConvention2DTest, MatchesForceSource) {
  const type_real angle = GetParam();
  const type_real f = 2.5;
  const type_real fc = 0.7;
  const type_real tol = 1e-6;

  specfem::sources::force<specfem::element::dimension_tag::dim2> force(
      0.0, 0.0, angle,
      std::make_unique<specfem::source_time_functions::Ricker>(10, 0.01, 1.0,
                                                               0.0, 1.0, false),
      specfem::simulation::field_type::forward);
  force.set_medium_tag(specfem::element::medium_tag::elastic_psv_t);

  specfem::sources::cosserat_force<specfem::element::dimension_tag::dim2>
      cosserat(0.0, 0.0, f, fc, angle,
               std::make_unique<specfem::source_time_functions::Ricker>(
                   10, 0.01, 1.0, 0.0, 1.0, false),
               specfem::simulation::field_type::forward);
  cosserat.set_medium_tag(specfem::element::medium_tag::elastic_psv_t);

  const auto force_vector = force.get_force_vector();
  const auto cosserat_vector = cosserat.get_force_vector();

  ASSERT_EQ(force_vector.extent(0), 3);
  ASSERT_EQ(cosserat_vector.extent(0), 3);
  EXPECT_NEAR(cosserat_vector(0), f * force_vector(0), tol);
  EXPECT_NEAR(cosserat_vector(1), f * force_vector(1), tol);
  EXPECT_NEAR(cosserat_vector(2), fc, tol);
}

INSTANTIATE_TEST_SUITE_P(Angles, CosseratForceAngleConvention2DTest,
                         ::testing::Values(0.0, 30.0, 45.0, 90.0, 135.0, 180.0,
                                           225.0, 270.0, 315.0));
