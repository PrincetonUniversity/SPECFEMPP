#include "specfem/quadrature.hpp"
#include "specfem/runtime_configuration/flux_schemes.hpp"
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace specfem::flux_schemes_tests_impl {
static specfem::element_coupling::flux_scheme_configuration
configure(const char *nonconforming_coupling, int mesh_ngll);
static void
expect_rule(const specfem::element_coupling::flux_scheme_configuration &config,
            int count);
} // namespace specfem::flux_schemes_tests_impl

specfem::element_coupling::flux_scheme_configuration
specfem::flux_schemes_tests_impl::configure(const char *nonconforming_coupling,
                                            const int mesh_ngll) {
  const specfem::runtime_configuration::flux_schemes schemes(
      YAML::Load(nonconforming_coupling));
  return schemes.get_flux_scheme(mesh_ngll);
}

void specfem::flux_schemes_tests_impl::expect_rule(
    const specfem::element_coupling::flux_scheme_configuration &config,
    const int count) {
  ASSERT_TRUE(config.was_interfacial_quadrature_set());
  const auto &rule = config.get_interfacial_quadrature();
  ASSERT_TRUE(rule.has_value());
  ASSERT_EQ(rule->count(), count);

  const auto expected = specfem::quadrature::make_gll<type_real>(count);
  ASSERT_EQ(rule->nodes().extent(0), count);
  ASSERT_EQ(rule->weights().extent(0), count);
  ASSERT_EQ(rule->derivatives().extent(0), count);
  ASSERT_EQ(rule->derivatives().extent(1), count);
  const type_real tol = 1e-6;
  EXPECT_NEAR(rule->nodes()(0), -1, tol);
  EXPECT_NEAR(rule->nodes()(count - 1), 1, tol);
  for (int i = 0; i < count; ++i) {
    EXPECT_NEAR(rule->nodes()(i), expected.nodes()(i), tol) << "node " << i;
    EXPECT_NEAR(rule->weights()(i), expected.weights()(i), tol)
        << "weight " << i;
    for (int j = 0; j < count; ++j) {
      EXPECT_NEAR(rule->derivatives()(i, j), expected.derivatives()(i, j),
                  tol * std::abs(expected.derivatives()(i, j)) + tol)
          << "derivative (" << i << ", " << j << ")";
    }
  }
}

TEST(FluxSchemeConfiguration, ExplicitCountSelectsTheInterfacialRule) {
  const auto config = specfem::flux_schemes_tests_impl::configure(
      "{quadrature: {alpha: 0, beta: 0, ngll: 7}}", 5);
  specfem::flux_schemes_tests_impl::expect_rule(config, 7);
}

TEST(FluxSchemeConfiguration, PresetSelectsTheInterfacialRule) {
  const auto config = specfem::flux_schemes_tests_impl::configure(
      "{quadrature: {quadrature-type: GLL7}}", 5);
  specfem::flux_schemes_tests_impl::expect_rule(config, 8);
}

TEST(FluxSchemeConfiguration, WithoutQuadratureUsesTheMeshNodeCount) {
  const auto config = specfem::flux_schemes_tests_impl::configure(
      "{interfacial-mesh: intersections}", 6);
  specfem::flux_schemes_tests_impl::expect_rule(config, 6);
}

TEST(FluxSchemeConfiguration, WithoutCouplingNodeUsesTheMeshNodeCount) {
  const specfem::runtime_configuration::flux_schemes schemes;
  specfem::flux_schemes_tests_impl::expect_rule(schemes.get_flux_scheme(5), 5);
}

TEST(FluxSchemeConfiguration, DefaultConfigurationHasNoRule) {
  const specfem::element_coupling::flux_scheme_configuration config;
  EXPECT_FALSE(config.was_interfacial_quadrature_set());
  EXPECT_FALSE(config.get_interfacial_quadrature().has_value());
}

TEST(FluxSchemeConfiguration, RejectsUnsupportedCounts) {
  for (const auto *input : { "{quadrature: {alpha: 0, beta: 0, ngll: 2}}",
                             "{quadrature: {alpha: 0, beta: 0, ngll: 33}}" }) {
    SCOPED_TRACE(input);
    try {
      specfem::flux_schemes_tests_impl::configure(input, 5);
      ADD_FAILURE() << "expected std::out_of_range";
    } catch (const std::out_of_range &error) {
      EXPECT_NE(std::string(error.what()).find("nonconforming-coupling"),
                std::string::npos)
          << error.what();
    }
  }
}

TEST(FluxSchemeConfiguration, RejectsEitherNonzeroJacobiParameter) {
  for (const auto *input :
       { "{quadrature: {alpha: 0.5, beta: 0, ngll: 5}}",
         "{quadrature: {alpha: 0, beta: 0.5, ngll: 5}}",
         "{quadrature: {quadrature-type: GLL4, alpha: 0.5}}" }) {
    SCOPED_TRACE(input);
    try {
      specfem::flux_schemes_tests_impl::configure(input, 5);
      FAIL() << "Expected nonzero Jacobi parameters to be rejected";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find("only GLL"), std::string::npos)
          << error.what();
    }
  }
}
