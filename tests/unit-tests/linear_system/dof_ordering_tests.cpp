#include "../SPECFEM_Environment.hpp"
#include <gtest/gtest.h>

#ifdef SPECFEM_ENABLE_TRILINOS

#include "specfem/assembly/assembly.hpp"
#include "specfem/io.hpp"
#include "specfem/linear_system/damping_assembler.hpp"
#include "specfem/linear_system/mass_vector.hpp"
#include "specfem/linear_system/tpetra_assembler.hpp"
#include "specfem/mesh.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/runtime_configuration.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <Tpetra_Vector.hpp>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dof_ordering_test {

constexpr auto dim3_tag = specfem::element::dimension_tag::dim3;
constexpr auto elastic_tag = specfem::element::medium_tag::elastic;
constexpr auto by_component = specfem::linear_system::DofOrdering::by_component;
constexpr auto by_point = specfem::linear_system::DofOrdering::by_point;

using AssemblyType = specfem::assembly::assembly<dim3_tag>;
using ElasticTags =
    specfem::tags::Tags<dim3_tag, elastic_tag,
                        specfem::element::property_tag::isotropic,
                        specfem::element::attenuation_tag::none>;
using MappingType = specfem::linear_system::FEMapping<dim3_tag, elastic_tag>;
using FEAssemblyType = specfem::linear_system::FEAssembly<MappingType>;
using StiffnessAssemblerType =
    specfem::linear_system::StiffnessAssembler<ElasticTags>;
using DampingAssemblerType =
    specfem::linear_system::DampingAssembler<ElasticTags>;
using MatrixType = specfem::linear_system::crs_matrix_type;
/// (mesh point, component) a dof id names
using PointComponent = std::pair<int, int>;

/// One matrix entry, its column named by (mesh point, component)
using RowEntry = std::pair<PointComponent, type_real>;

const std::string stacey_fixture = "HomogeneousHalfSpaceStacey";

// Build a full assembly from a Newmark displacement-test dataset. Paths are
// relative to TEST_OUTPUT_DIR, where the configurations data tree is linked
// (see SERIAL_LINK_DIRS in serial.cmake).
std::unique_ptr<AssemblyType> build_assembly_3d(const std::string &test_name) {
  const std::string test_path =
      "configurations/dim3/explicit_solver/" + test_name;

  specfem::runtime_configuration::setup setup(test_path +
                                              "/specfem_config.yaml");

  const auto database_filename = setup.get_databases();
  const auto &source_entries = setup.get_source_entries();
  const auto stations_node = setup.get_stations();
  const auto quadratures = setup.instantiate_quadrature();

  auto mesh = specfem::io::read_3d_mesh(database_filename,
                                        setup.get_attenuation_setup());

  const type_real dt = setup.get_dt();
  const int nsteps = setup.get_nsteps();

  auto [sources, t0, starttime] = specfem::io::read_sources<dim3_tag>(
      source_entries, nsteps, setup.get_t0(), dt, setup.get_simulation_type());
  (void)starttime;
  setup.update_t0(t0);

  auto receivers = specfem::io::read_3d_receivers(stations_node);

  return std::make_unique<AssemblyType>(
      mesh, quadratures, sources, receivers, setup.get_seismogram_types(),
      setup.get_t0(), dt, nsteps, setup.get_max_seismogram_step(),
      setup.get_nstep_between_samples(), setup.get_simulation_type(),
      setup.allocate_boundary_values(), setup.instantiate_property_reader());
}

// (mesh point, component) of every dof id, inverted from the mapping.
std::vector<PointComponent> point_component_of_dof(const MappingType &mapping) {
  std::vector<PointComponent> table(
      static_cast<std::size_t>(mapping.num_global_dofs()));
  for (int iglob = 0; iglob < mapping.nglob(); ++iglob) {
    for (int icomp = 0; icomp < mapping.ncomp(); ++icomp) {
      table[static_cast<std::size_t>(mapping(iglob, icomp))] = { iglob, icomp };
    }
  }
  return table;
}

// Entries of one row, columns named by (mesh point, component), sorted.
std::vector<RowEntry> row_entries(const MatrixType &matrix,
                                  const MappingType &mapping,
                                  const std::vector<PointComponent> &table,
                                  const int iglob, const int icomp) {
  const auto row = mapping(iglob, icomp);
  const std::size_t number_of_entries = matrix.getNumEntriesInGlobalRow(row);
  MatrixType::nonconst_global_inds_host_view_type columns("columns",
                                                          number_of_entries);
  MatrixType::nonconst_values_host_view_type values("values",
                                                    number_of_entries);
  std::size_t copied = 0;
  matrix.getGlobalRowCopy(row, columns, values, copied);

  std::vector<RowEntry> entries(copied);
  for (std::size_t entry = 0; entry < copied; ++entry) {
    entries[entry] = { table[static_cast<std::size_t>(columns(entry))],
                       values(entry) };
  }
  std::sort(entries.begin(), entries.end());
  return entries;
}

// Require the two matrices to hold the same (point, component) entries with
// identical values, row by row. Exact: both orderings sum the same element
// blocks in the same order.
void expect_same_operator(const MatrixType &component_matrix,
                          const MappingType &component_mapping,
                          const MatrixType &point_matrix,
                          const MappingType &point_mapping) {
  const auto component_table = point_component_of_dof(component_mapping);
  const auto point_table = point_component_of_dof(point_mapping);

  ASSERT_EQ(component_matrix.getGlobalNumEntries(),
            point_matrix.getGlobalNumEntries());
  for (int iglob = 0; iglob < component_mapping.nglob(); ++iglob) {
    for (int icomp = 0; icomp < component_mapping.ncomp(); ++icomp) {
      const auto component_row = row_entries(
          component_matrix, component_mapping, component_table, iglob, icomp);
      const auto point_row =
          row_entries(point_matrix, point_mapping, point_table, iglob, icomp);
      ASSERT_EQ(component_row, point_row)
          << "row (point " << iglob << ", component " << icomp
          << ") differs between the orderings";
    }
  }
}

// Shared fixture: the Stacey halfspace assembly and one FEAssembly per
// ordering, built on first access so a throwing constructor fails inside a
// test body, not in SetUpTestSuite.
class DofOrdering3D : public ::testing::Test {
protected:
  static void TearDownTestSuite() {
    point_fe_.reset();
    component_fe_.reset();
    delete assembly_;
    assembly_ = nullptr;
  }

  static AssemblyType &assembly() {
    if (assembly_ == nullptr) {
      assembly_ = build_assembly_3d(stacey_fixture).release();
    }
    return *assembly_;
  }

  static const FEAssemblyType &component_fe() {
    if (!component_fe_) {
      component_fe_ = std::make_unique<FEAssemblyType>(
          MappingType(assembly(), by_component));
    }
    return *component_fe_;
  }

  static const FEAssemblyType &point_fe() {
    if (!point_fe_) {
      point_fe_ =
          std::make_unique<FEAssemblyType>(MappingType(assembly(), by_point));
    }
    return *point_fe_;
  }

  static AssemblyType *assembly_;
  static std::unique_ptr<FEAssemblyType> component_fe_;
  static std::unique_ptr<FEAssemblyType> point_fe_;
};

AssemblyType *DofOrdering3D::assembly_ = nullptr;
std::unique_ptr<FEAssemblyType> DofOrdering3D::component_fe_;
std::unique_ptr<FEAssemblyType> DofOrdering3D::point_fe_;

TEST_F(DofOrdering3D, StiffnessAgreesAcrossOrderings) {
#ifndef SPECFEM_ENABLE_TENSOROPS
  GTEST_SKIP() << "SPECFEM++ was built without TensorOperations "
                  "(SPECFEM_ENABLE_TENSOROPS=OFF); the element stiffness "
                  "kernel is unavailable.";
#endif
  StiffnessAssemblerType component_assembler(
      assembly(), component_fe(),
      specfem::linear_system::StiffnessScope::with_stacey);
  const auto component_matrix = component_assembler.assemble();
  StiffnessAssemblerType point_assembler(
      assembly(), point_fe(),
      specfem::linear_system::StiffnessScope::with_stacey);
  const auto point_matrix = point_assembler.assemble();

  ASSERT_GT(component_matrix->getGlobalNumEntries(), 0u);
  expect_same_operator(*component_matrix, component_fe().mapping(),
                       *point_matrix, point_fe().mapping());
}

TEST_F(DofOrdering3D, DampingAgreesAcrossOrderings) {
  DampingAssemblerType component_assembler(assembly(), component_fe());
  const auto component_matrix = component_assembler.assemble();
  DampingAssemblerType point_assembler(assembly(), point_fe());
  const auto point_matrix = point_assembler.assemble();

  ASSERT_GT(component_matrix->getGlobalNumEntries(), 0u)
      << "the Stacey fixture must produce a nonempty damping matrix";
  expect_same_operator(*component_matrix, component_fe().mapping(),
                       *point_matrix, point_fe().mapping());
}

TEST_F(DofOrdering3D, MassAgreesAcrossOrderings) {
  const auto component_mass =
      specfem::linear_system::assemble_mass_vector<ElasticTags>(assembly(),
                                                                component_fe());
  const auto point_mass =
      specfem::linear_system::assemble_mass_vector<ElasticTags>(assembly(),
                                                                point_fe());
  const auto &component_mapping = component_fe().mapping();
  const auto &point_mapping = point_fe().mapping();

  const auto component_view =
      component_mass->getLocalViewHost(Tpetra::Access::ReadOnly);
  const auto point_view =
      point_mass->getLocalViewHost(Tpetra::Access::ReadOnly);
  for (int iglob = 0; iglob < component_mapping.nglob(); ++iglob) {
    for (int icomp = 0; icomp < component_mapping.ncomp(); ++icomp) {
      ASSERT_EQ(
          component_view(
              static_cast<std::size_t>(component_mapping(iglob, icomp)), 0),
          point_view(static_cast<std::size_t>(point_mapping(iglob, icomp)), 0))
          << "mass at (point " << iglob << ", component " << icomp
          << ") differs between the orderings";
    }
  }
}

} // namespace dof_ordering_test

#else // !SPECFEM_ENABLE_TRILINOS

TEST(DofOrdering3D, SkippedWithoutTrilinos) {
  GTEST_SKIP() << "SPECFEM++ was built without Trilinos "
                  "(SPECFEM_ENABLE_TRILINOS=OFF); the linear system is "
                  "unavailable.";
}

#endif // SPECFEM_ENABLE_TRILINOS

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
