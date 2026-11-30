#include "SPECFEM_Environment.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/compute.tpp"
#include "specfem/element.hpp"
#include "specfem/io.hpp"
#include "specfem/io/sources/impl/reader.hpp"
#include "specfem/io/sources/impl/timing.hpp"
#include "specfem/mesh.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/runtime_configuration.hpp"
#include "specfem/solver/impl/update_medium.hpp"
#include "specfem/solver/impl/update_step.hpp"
#include "specfem/solver/mpi_buffers.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/timescheme.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Runs the forward step, then reconstructs it with the combined solver's
// backward step and compares displacements at the same steps. Newmark reversal
// is exact up to round-off.
//
// `combined_undoatt` is the only simulation type that allocates both the
// forward and the backward wavefield. Sources are read once per wavefield so
// the backward step replays them as the combined solver does. The fixtures have
// no absorbing boundaries, so no stored boundary values are replayed.

namespace backward_reconstruction_test {

constexpr int ngll = 5;

struct ReconstructionCase {
  std::string fixture; ///< Directory under configurations/
  int nsteps;          ///< Forward steps, then as many backward steps
};

std::ostream &operator<<(std::ostream &stream,
                         const ReconstructionCase &reconstruction_case) {
  return stream << reconstruction_case.fixture;
}

using HostFieldView =
    Kokkos::View<type_real **, Kokkos::LayoutLeft, Kokkos::HostSpace>;
using MediumSnapshot = std::map<specfem::element::medium_tag, HostFieldView>;

template <specfem::element::dimension_tag DimensionTag>
using SourceVector =
    std::vector<std::shared_ptr<specfem::sources::source<DimensionTag>>>;

// Reads every source entry as a source of `wavefield_type`.
template <specfem::element::dimension_tag DimensionTag>
SourceVector<DimensionTag> read_sources_for_wavefield(
    const specfem::runtime_configuration::setup &setup, const int nsteps,
    const type_real dt, const specfem::simulation::field_type wavefield_type) {
  SourceVector<DimensionTag> sources;
  for (const auto &entry : setup.get_source_entries()) {
    SourceVector<DimensionTag> batch;
    switch (entry.format) {
    case specfem::enums::source_format::YAML:
      batch =
          specfem::io::sources_impl::read<DimensionTag,
                                          specfem::enums::source_format::YAML>(
              entry.file_path, nsteps, dt, wavefield_type);
      break;
    case specfem::enums::source_format::CMTSOLUTION:
      batch = specfem::io::sources_impl::read<
          DimensionTag, specfem::enums::source_format::CMTSOLUTION>(
          entry.file_path, nsteps, dt, wavefield_type);
      break;
    case specfem::enums::source_format::FORCESOLUTION:
      batch = specfem::io::sources_impl::read<
          DimensionTag, specfem::enums::source_format::FORCESOLUTION>(
          entry.file_path, nsteps, dt, wavefield_type);
      break;
    }
    sources.insert(sources.end(), batch.begin(), batch.end());
  }
  return sources;
}

template <specfem::element::dimension_tag DimensionTag>
std::unique_ptr<specfem::assembly::assembly<DimensionTag>>
build_assembly(specfem::runtime_configuration::setup &setup, const int nsteps) {
  const type_real dt = setup.get_dt();

  auto sources = read_sources_for_wavefield<DimensionTag>(
      setup, nsteps, dt, specfem::simulation::field_type::forward);
  const auto backward_sources = read_sources_for_wavefield<DimensionTag>(
      setup, nsteps, dt, specfem::simulation::field_type::backward);
  sources.insert(sources.end(), backward_sources.begin(),
                 backward_sources.end());

  const auto [t0, starttime] =
      specfem::io::sources_impl::adjust_source_timing<DimensionTag>(
          sources, setup.get_t0());
  setup.update_t0(t0);

  const auto quadratures = setup.instantiate_quadrature();
  const auto stations = setup.get_stations();
  const auto simulation_type = specfem::simulation::type::combined_undoatt;

  if constexpr (DimensionTag == specfem::element::dimension_tag::dim2) {
    const auto mesh = specfem::io::read_2d_mesh(
        setup.get_databases(), setup.get_elastic_wave_type(),
        setup.get_electromagnetic_wave_type(), setup.get_attenuation_setup());
    const auto receivers =
        specfem::io::read_2d_receivers(stations, setup.get_receiver_angle());
    return std::make_unique<specfem::assembly::assembly<DimensionTag>>(
        mesh, quadratures, sources, receivers, setup.get_seismogram_types(), t0,
        dt, nsteps, setup.get_max_seismogram_step(),
        setup.get_nstep_between_samples(), simulation_type, false, nullptr);
  } else {
    const auto mesh = specfem::io::read_3d_mesh(setup.get_databases(),
                                                setup.get_attenuation_setup());
    const auto receivers = specfem::io::read_3d_receivers(stations);
    return std::make_unique<specfem::assembly::assembly<DimensionTag>>(
        mesh, quadratures, sources, receivers, setup.get_seismogram_types(), t0,
        dt, nsteps, setup.get_max_seismogram_step(),
        setup.get_nstep_between_samples(), simulation_type, false,
        setup.instantiate_property_reader());
  }
}

// Host copy of the displacement (potential for acoustic media) of every medium
// present in the mesh. An explicit copy, since a host mirror of a host view
// aliases the live field.
template <specfem::element::dimension_tag DimensionTag,
          specfem::simulation::field_type WavefieldType>
MediumSnapshot snapshot_displacement(
    const specfem::assembly::simulation_field<DimensionTag, WavefieldType>
        &field) {
  MediumSnapshot snapshot;
  specfem::tag_dispatch::for_each(
      specfem::tag_dispatch::dimension_set<DimensionTag>{} *
          MEDIUM_SET(acoustic, elastic, elastic_psv, elastic_sh),
      [&]<typename ElementTags>() {
        constexpr auto medium_tag = ElementTags::medium_tag;
        if (field.template get_nglob<medium_tag>() == 0)
          return;
        const auto displacement =
            field.template get_field<medium_tag>().get_field();
        HostFieldView host_copy("snapshot", displacement.extent(0),
                                displacement.extent(1));
        Kokkos::deep_copy(host_copy, displacement);
        snapshot[medium_tag] = host_copy;
      });
  return snapshot;
}

double l2_norm(const HostFieldView &field) {
  double norm = 0.0;
  for (std::size_t iglob = 0; iglob < field.extent(0); ++iglob) {
    for (std::size_t icomponent = 0; icomponent < field.extent(1);
         ++icomponent) {
      norm += field(iglob, icomponent) * field(iglob, icomponent);
    }
  }
  return std::sqrt(norm);
}

double l2_distance(const HostFieldView &field, const HostFieldView &other) {
  double distance = 0.0;
  for (std::size_t iglob = 0; iglob < field.extent(0); ++iglob) {
    for (std::size_t icomponent = 0; icomponent < field.extent(1);
         ++icomponent) {
      const double difference =
          field(iglob, icomponent) - other(iglob, icomponent);
      distance += difference * difference;
    }
  }
  return std::sqrt(distance);
}

template <specfem::element::dimension_tag DimensionTag>
void expect_exact_reconstruction(const ReconstructionCase &reconstruction_case,
                                 const std::string &dimension_directory) {
  // Single-precision reversal over these runs stays below 3e-6.
  constexpr type_real tolerance = 1e-4;

  constexpr auto forward = specfem::simulation::field_type::forward;
  constexpr auto backward = specfem::simulation::field_type::backward;
  using FieldsType = specfem::assembly::fields<DimensionTag>;

  specfem::runtime_configuration::setup setup(
      "configurations/" + dimension_directory + "/" +
      reconstruction_case.fixture + "/specfem_config.yaml");
  const int nsteps = reconstruction_case.nsteps;
  const type_real dt = setup.get_dt();

  auto assembly = build_assembly<DimensionTag>(setup, nsteps);
  const type_real t0 = setup.get_t0();

  specfem::time_scheme::newmark<FieldsType, specfem::simulation::type::forward>
      forward_scheme(assembly->fields, nsteps, 1, dt, t0);
  specfem::time_scheme::newmark<FieldsType, specfem::simulation::type::combined>
      backward_scheme(assembly->fields, nsteps, 1, dt, t0);
  auto mpi_buffers = specfem::solver::make_mpi_buffers(*assembly);

  specfem::tag_dispatch::for_each(
      specfem::tag_dispatch::dimension_set<DimensionTag>{} *
          MEDIUM_SET(acoustic, elastic, elastic_psv, elastic_sh, poroelastic) *
          WAVEFIELD_SET(forward, backward),
      [&]<typename ElementTags>() {
        specfem::solver::impl::init_medium_mass<ngll, ElementTags>(
            *assembly, mpi_buffers, dt);
      });

  const std::vector<int> compared_steps = { 3 * nsteps / 4, nsteps / 2,
                                            nsteps / 4 };

  std::map<int, MediumSnapshot> forward_snapshots;
  for (int istep = 0; istep < nsteps; ++istep) {
    specfem::solver::impl::apply_forward_step<ngll, forward, DimensionTag>(
        forward_scheme, *assembly, mpi_buffers, istep);
    if (std::find(compared_steps.begin(), compared_steps.end(), istep + 1) !=
        compared_steps.end()) {
      forward_snapshots[istep + 1] =
          snapshot_displacement(assembly->fields.forward);
    }
  }

  specfem::assembly::deep_copy(assembly->fields.backward,
                               assembly->fields.forward);

  std::map<int, MediumSnapshot> reconstructed_snapshots;
  for (int istep = nsteps - 1; istep >= 0; --istep) {
    specfem::solver::impl::apply_backward_step<ngll, backward, DimensionTag>(
        backward_scheme, *assembly, mpi_buffers, istep);
    if (forward_snapshots.count(istep) > 0) {
      reconstructed_snapshots[istep] =
          snapshot_displacement(assembly->fields.backward);
    }
  }

  // Normalized by the medium's largest forward norm over the compared steps:
  // before the wave reaches a medium its forward norm is near zero.
  std::map<specfem::element::medium_tag, double> peak_norms;
  for (const auto &[istep, snapshot] : forward_snapshots) {
    for (const auto &[medium_tag, reference] : snapshot) {
      peak_norms[medium_tag] =
          std::max(peak_norms[medium_tag], l2_norm(reference));
    }
  }

  std::ostringstream report;
  report << reconstruction_case.fixture
         << ": reconstruction error / peak forward norm\n";
  for (const auto &[istep, snapshot] : forward_snapshots) {
    for (const auto &[medium_tag, reference] : snapshot) {
      const auto medium_name = specfem::element::to_string(medium_tag);
      const type_real error = static_cast<type_real>(
          l2_distance(reconstructed_snapshots.at(istep).at(medium_tag),
                      reference) /
          peak_norms.at(medium_tag));
      report << "  step " << std::setw(4) << istep << "  " << std::setw(12)
             << medium_name << "  " << std::scientific << std::setprecision(3)
             << error << std::defaultfloat << "\n";
      EXPECT_NEAR(error, 0.0, tolerance)
          << reconstruction_case.fixture << ", step " << istep << ", "
          << medium_name;
    }
  }
  std::cout << report.str();
}

class BackwardReconstruction2D
    : public ::testing::TestWithParam<ReconstructionCase> {};

class BackwardReconstruction3D
    : public ::testing::TestWithParam<ReconstructionCase> {};

TEST_P(BackwardReconstruction2D, MatchesForwardField) {
  expect_exact_reconstruction<specfem::element::dimension_tag::dim2>(GetParam(),
                                                                     "dim2");
}

TEST_P(BackwardReconstruction3D, MatchesForwardField) {
  expect_exact_reconstruction<specfem::element::dimension_tag::dim3>(
      GetParam(), "dim3/explicit_solver");
}

// Single-medium fixtures are controls: they exercise the same harness without
// fluid-solid coupling.
INSTANTIATE_TEST_SUITE_P(
    Fixtures, BackwardReconstruction2D,
    ::testing::Values(ReconstructionCase{ "HomogeneousElasticDomain", 300 },
                      ReconstructionCase{ "HomogeneousAcousticDomain", 300 },
                      ReconstructionCase{ "AcousticElasticCoupledDomain", 800 },
                      ReconstructionCase{
                          "AcousticElasticNonconformingCoupledDomain", 800 }),
    [](const ::testing::TestParamInfo<ReconstructionCase> &info) {
      return info.param.fixture;
    });

INSTANTIATE_TEST_SUITE_P(
    Fixtures, BackwardReconstruction3D,
    ::testing::Values(
        ReconstructionCase{ "HomogeneousHalfspaceSmallNoABCForceSource", 105 },
        ReconstructionCase{ "HomogeneousHalfSpaceAcousticForceSource", 75 },
        ReconstructionCase{ "AcousticElasticForce", 265 }),
    [](const ::testing::TestParamInfo<ReconstructionCase> &info) {
      return info.param.fixture;
    });

} // namespace backward_reconstruction_test

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
