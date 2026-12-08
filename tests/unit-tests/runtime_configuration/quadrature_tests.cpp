#include "../SPECFEM_Environment.hpp"
#include "specfem/runtime_configuration/setup.hpp"
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace specfem::quadrature_tests_impl {
static YAML::Node parameters();
static specfem::runtime_configuration::setup
setup_with_quadrature(const YAML::Node &quadrature);
} // namespace specfem::quadrature_tests_impl

YAML::Node specfem::quadrature_tests_impl::parameters() {
  return YAML::Load(R"(
parameters:
  header:
    title: Mesh quadrature test
    description: Exercise the runtime mesh quadrature settings.
  sources: sources.yaml
  databases:
    mesh-database: database.bin
  receivers:
    stations: STATIONS
    angle: 0
    seismogram-type: [displacement]
  simulation-setup:
    solver:
      time-marching:
        time-scheme:
          type: Newmark
          dt: 0.001
          nstep: 1
    simulation-mode:
      forward:
        writer:
          seismogram:
            format: ascii
            directory: .
)");
}

specfem::runtime_configuration::setup
specfem::quadrature_tests_impl::setup_with_quadrature(
    const YAML::Node &quadrature) {
  auto input = parameters();
  input["parameters"]["simulation-setup"]["quadrature"] = quadrature;
  return specfem::runtime_configuration::setup(input);
}

TEST(MeshQuadratureConfiguration, DefaultsToFiveNodes) {
  const specfem::runtime_configuration::setup setup(
      specfem::quadrature_tests_impl::parameters());
  EXPECT_EQ(setup.instantiate_quadrature().count(), 5);
}

TEST(MeshQuadratureConfiguration, AcceptsExistingPresets) {
  const auto five = specfem::quadrature_tests_impl::setup_with_quadrature(
      YAML::Load("{quadrature-type: GLL4}"));
  const auto eight = specfem::quadrature_tests_impl::setup_with_quadrature(
      YAML::Load("{quadrature-type: GLL7}"));
  EXPECT_EQ(five.instantiate_quadrature().count(), 5);
  EXPECT_EQ(eight.instantiate_quadrature().count(), 8);
}

TEST(MeshQuadratureConfiguration, AcceptsExplicitZeroJacobiParameters) {
  const auto setup = specfem::quadrature_tests_impl::setup_with_quadrature(
      YAML::Load("{alpha: 0, beta: 0, ngll: 6}"));
  EXPECT_EQ(setup.instantiate_quadrature().count(), 6);
}

TEST(MeshQuadratureConfiguration, RejectsEitherNonzeroJacobiParameter) {
  for (const auto *input :
       { "{alpha: 0.5, beta: 0, ngll: 5}", "{alpha: 0, beta: 0.5, ngll: 5}" }) {
    SCOPED_TRACE(input);
    const auto setup = specfem::quadrature_tests_impl::setup_with_quadrature(
        YAML::Load(input));
    try {
      setup.instantiate_quadrature();
      FAIL() << "Expected nonzero Jacobi parameters to be rejected";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find("only GLL"), std::string::npos);
    }
  }
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
