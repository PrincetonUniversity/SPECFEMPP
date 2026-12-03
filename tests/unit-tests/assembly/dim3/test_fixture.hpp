#pragma once

#include "SPECFEM_Environment.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/assembly/assembly/dim3/setup.hpp"
#include "specfem/enums.hpp"
#include "specfem/io.hpp"
#include "specfem/mesh.hpp"
#include <gtest/gtest.h>
#include <string>

namespace specfem::test_configuration {
struct Assembly3D {
  constexpr static specfem::element::dimension_tag dimension =
      specfem::element::dimension_tag::dim3;
  specfem::assembly::assembly<dimension> assembly;

  Assembly3D() = default;

  Assembly3D(const std::string &database_file) {
    const auto mesh =
        specfem::io::read_3d_mesh(database_file, specfem::attenuation::Setup{});

    const int nspec = mesh.nspec;
    const int ngnod = mesh.control_nodes.ngnod;

    const auto quadrature = []() {
      specfem::quadrature::gll::gll gll{};
      return specfem::quadrature::quadratures(gll);
    }();

    assembly.mesh = { nspec,
                      ngnod,
                      5,
                      5,
                      5,
                      mesh.tags,
                      mesh.adjacency_graph,
                      mesh.control_nodes,
                      quadrature };
    assembly.element_types = { nspec, assembly.mesh.element_grid, assembly.mesh,
                               mesh.tags };
    assembly.jacobian_matrix = { assembly.mesh };
    std::tie(assembly.properties, assembly.attenuation) =
        specfem::assembly::dim3_impl::build_material_fields(
            mesh, 0., assembly.mesh, assembly.element_types);
    assembly.boundaries = {
      nspec, 5, 5, 5, mesh, assembly.mesh, assembly.jacobian_matrix
    };
    assembly.injection_surface = { mesh, assembly.mesh,
                                   assembly.jacobian_matrix,
                                   assembly.element_types,
                                   assembly.boundaries };
    assembly.info = { assembly.mesh, assembly.properties,
                      assembly.element_types };
  }
};
} // namespace specfem::test_configuration

// Setup a fixture for parameterized tests
class Assembly3DTest : public ::testing::TestWithParam<std::string> {
protected:
  constexpr static specfem::element::dimension_tag dimension =
      specfem::element::dimension_tag::dim3;
  specfem::test_configuration::Assembly3D assembly;

  Assembly3DTest() = default;

  void SetUp() override {
    const auto &folder = GetParam();
    const std::string database_file = "data/dim3/" + folder + "/database.bin";
    // Initialize MPI (assuming SPECFEMEnvironment is defined elsewhere)
    assembly = specfem::test_configuration::Assembly3D(database_file);
  }
  void TearDown() override {
    // Any cleanup needed for each test
  }

  ~Assembly3DTest() override = default;

  // Accessor for the assembly
  const auto &getAssembly() const { return assembly.assembly; }
};
