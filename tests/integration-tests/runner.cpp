// Runs full 3D simulations through specfem::program::program_3d and compares
// the seismograms they write with reference traces.
//
// The cases are listed in configurations/tests.yaml as `<name>: <nproc>`, in
// each section under a 3d key. Sections are directories of configurations/dim3.
// SPECFEM_TEST_SECTION and SPECFEM_TEST_NPROC select the section and MPI size
// of this executable.
//
// A case whose config.yaml has an `injection` entry also runs with the
// section's injection plugin SPECFEM_INJECTION_TEST_PLUGIN (the plane-wave
// example for `injection`, the in-tree FK plugin for `explicit_solver`), and is
// skipped when no plugin was built. The comparison is named by its `compare`
// entry.

#include "SPECFEM_Environment.hpp"
#include "common.hpp"
#include "specfem/injection/options.hpp"
#include "specfem/io.hpp"
#include "specfem/logger.hpp"
#include "specfem/mpi.hpp"
#include "specfem/program/dim3/program.hpp"
#include "specfem/runtime_configuration.hpp"
#include "yaml-cpp/yaml.h"
#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef SPECFEM_TEST_NPROC
#define SPECFEM_TEST_NPROC 1
#endif

#ifndef SPECFEM_TEST_SECTION
#define SPECFEM_TEST_SECTION "explicit_solver"
#endif

namespace integration_runner_impl {

using TraceOwners = std::map<std::string, int>;

std::array<TraceOwners, 3>
read_trace_owners(const std::filesystem::path &log_base, const int nproc) {
  std::array<TraceOwners, 3> owners;
  for (int rank = 0; rank < nproc; ++rank) {
    std::ostringstream suffix;
    suffix << ".rank" << std::setfill('0') << std::setw(5) << rank << ".log";
    std::ifstream log(log_base.string() + suffix.str());
    EXPECT_TRUE(log.is_open()) << log_base.string() + suffix.str();
    std::size_t mode = 0;
    std::string line;
    while (std::getline(log, line)) {
      if (line.find("Starting explicit rank-local output") !=
          std::string::npos) {
        mode = 1;
      } else if (line.find("Starting main-rank output") != std::string::npos) {
        mode = 2;
      } else if (line.find("ASCII file for station ") != std::string::npos) {
        const auto prefix = line.find(" written to: ");
        const auto suffix = line.rfind(" from rank ");
        if (prefix == std::string::npos || suffix == std::string::npos) {
          ADD_FAILURE() << line;
          continue;
        }
        const auto filename_start =
            prefix + std::string_view(" written to: ").size();
        const auto filename =
            line.substr(filename_start, suffix - filename_start);
        const auto [entry, inserted] = owners[mode].emplace(filename, rank);
        EXPECT_TRUE(inserted) << filename << " written by ranks "
                              << entry->second << " and " << rank;
        EXPECT_EQ(line.substr(suffix), " from rank " + std::to_string(rank));
      }
    }
  }
  return owners;
}

} // namespace integration_runner_impl

class Runner
    : public ::testing::TestWithParam<specfem::integration_tests::Case> {};

TEST_P(Runner, Run) {
  if (!SPECFEMEnvironment::IsMPISizeValid())
    GTEST_SKIP() << SPECFEMEnvironment::GetMPISizeError();

  const auto &test_case = GetParam();
  const auto config = specfem::integration_tests::CaseConfig::load(test_case);
  EXPECT_EQ(config.nproc, test_case.nproc)
      << test_case.name << " is listed in tests.yaml with " << test_case.nproc
      << " processes but its config.yaml declares " << config.nproc;

#ifndef SPECFEM_INJECTION_TEST_PLUGIN
  if (!config.plugin_config.empty())
    GTEST_SKIP() << test_case.name
                 << " needs an injection plugin, which was not built";
#endif

  const specfem::integration_tests::RunDirectory directory(test_case.name);

  const bool check_output_ranks =
      test_case.name == "MPIHomogeneousHalfspaceSmallNoABCForceSource";
  const auto log_base = directory.path() / "output_ranks";
  if (check_output_ranks) {
    specfem::Logger::set_log_file(log_base.string(), true, true);
    specfem::Logger::set_log_level(specfem::LogLevel::DEBUG);
  }

  // Runs the case, with or without its injection, and returns the parameters
  // it ran with.
  const auto run =
      [&](const std::filesystem::path &output, const bool with_injection,
          const std::optional<bool> write_from_main = std::nullopt) {
        YAML::Node parameters = YAML::LoadFile(config.specfem_config);
        auto seismogram =
            parameters["parameters"]["simulation-setup"]["simulation-mode"]
                      ["forward"]["writer"]["seismogram"];
        seismogram["directory"] = output.string();
        if (write_from_main.has_value())
          seismogram["write-from-main"] = *write_from_main;
        if (!with_injection)
          parameters["parameters"].remove("injection");

        if (specfem::MPI::main_proc())
          std::filesystem::create_directories(output);
        specfem::MPI::sync_all();

        std::optional<specfem::injection::PluginOptions> plugin;
#ifdef SPECFEM_INJECTION_TEST_PLUGIN
        if (with_injection && !config.plugin_config.empty())
          plugin = specfem::injection::PluginOptions{
            SPECFEM_INJECTION_TEST_PLUGIN,
            std::filesystem::absolute(config.plugin_config).string()
          };
#endif
        specfem::program::program_3d(parameters, {}, false, plugin);
        specfem::MPI::sync_all();
        return parameters;
      };

  const auto simulated = directory.path() / "simulated";
  const YAML::Node parameters = run(simulated, true);

  if (!config.plugin_config.empty()) {
    // Ranks whose part of the mesh has no injection face
    const auto database = specfem::MPI::format_proc_filename(
        parameters["parameters"]["databases"]["mesh-database"]
            .as<std::string>());
    const auto mesh =
        specfem::io::read_3d_mesh(database, specfem::attenuation::Setup{});
    int empty = mesh.boundaries.injection_surface.nfaces == 0 ? 1 : 0;
#ifdef SPECFEM_ENABLE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &empty, 1, MPI_INT, MPI_SUM,
                  specfem::MPI::communicator());
#endif
    if (specfem::MPI::main_proc())
      std::cout << test_case.name << ": " << empty << " of " << test_case.nproc
                << " ranks own no injection points\n";
  }

  std::optional<std::filesystem::path> without_injection;
  if (config.compare == "no-injection") {
    without_injection = directory.path() / "without_injection";
    run(*without_injection, false);
  }

  const auto rank_local = directory.path() / "rank_local";
  const auto main_rank = directory.path() / "main_rank";
  if (check_output_ranks) {
    specfem::Logger::debug("Starting explicit rank-local output");
    run(rank_local, true, false);
    specfem::Logger::debug("Starting main-rank output");
    run(main_rank, true, true);
  }

  if (!specfem::MPI::main_proc())
    return;

  const specfem::runtime_configuration::setup setup(parameters);
  const auto stations = specfem::integration_tests::read_stations(
      parameters["parameters"]["receivers"]["stations"].as<std::string>());

  if (check_output_ranks) {
    const auto owners =
        integration_runner_impl::read_trace_owners(log_base, test_case.nproc);
    ASSERT_FALSE(owners[0].empty());
    EXPECT_EQ(owners[0], owners[1]);
    EXPECT_EQ(owners[0].size(), owners[2].size());
    bool non_main_owner = false;
    for (const auto &[file, rank] : owners[0]) {
      non_main_owner |= rank != 0;
      const auto owner = owners[2].find(file);
      ASSERT_NE(owner, owners[2].end()) << file;
      EXPECT_EQ(owner->second, 0) << file;
    }
    EXPECT_TRUE(non_main_owner);
    for (const auto &output : { rank_local, main_rank }) {
      specfem::integration_tests::expect_matches_reference_traces(
          output, config.traces, stations, setup.get_seismogram_types(),
          setup.get_dt(), config.tolerance);
    }
  }

  if (config.compare == "fortran") {
    specfem::integration_tests::expect_matches_reference_traces(
        simulated, config.traces, stations, setup.get_seismogram_types(),
        setup.get_dt(), config.tolerance);
  } else if (config.compare == "analytic" || config.compare == "serial") {
    specfem::integration_tests::expect_matches_reference_curves(
        simulated, config.traces, stations, setup.get_dt(), config.tolerance,
        test_case.name);
  } else if (config.compare == "no-injection") {
    specfem::integration_tests::expect_bitwise_equal(
        simulated, *without_injection, stations);
  } else {
    FAIL() << test_case.name << ": unknown comparison '" << config.compare
           << "' in its config.yaml";
  }
}

// Instance names are the case names: CMake registers one CTest entry per case.
INSTANTIATE_TEST_SUITE_P(
    Integration, Runner,
    ::testing::ValuesIn(specfem::integration_tests::load_cases(
        { SPECFEM_TEST_SECTION }, SPECFEM_TEST_NPROC)),
    [](const ::testing::TestParamInfo<specfem::integration_tests::Case> &info) {
      return info.param.name;
    });

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new SPECFEMEnvironment(SPECFEM_TEST_NPROC));
  return RUN_ALL_TESTS();
}
