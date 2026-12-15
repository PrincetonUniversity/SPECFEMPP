#include "../SPECFEM_Environment.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/attenuation/strain_source.hpp"
#include "specfem/io.hpp"
#include "specfem/mesh.hpp"
#include "specfem/periodic_tasks/wavefield_reader.hpp"
#include "specfem/periodic_tasks/wavefield_writer.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/runtime_configuration.hpp"
#include "specfem/solver/impl/attenuation_snapshot.hpp"
#include "specfem/solver/impl/checkpointed_replay.hpp"
#include "specfem/solver/impl/update_medium.hpp"
#include "specfem/solver/impl/update_step.hpp"
#include "specfem/solver/mpi_buffers.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <boost/filesystem.hpp>
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

// Restoring the forward state of an attenuating simulation from a disk
// checkpoint, through the function the undo-attenuation replay uses, must
// continue exactly like an uninterrupted run.
namespace checkpoint_restore_test_impl {

constexpr auto dimension = specfem::element::dimension_tag::dim3;
constexpr auto elastic = specfem::element::medium_tag::elastic;
constexpr auto forward = specfem::simulation::field_type::forward;
constexpr int ngll = 5;

constexpr bool stores_strain = specfem::attenuation::stores_strain;

using AssemblyType = specfem::assembly::assembly<dimension>;

// Attenuating elastic half space with free surfaces on every side, so no
// absorbing-boundary state is left out of the checkpoint.
const std::string config_path =
    "configurations/dim3/explicit_solver/"
    "HomogeneousHalfspaceSmallNoABCForceSourceAttenuation/specfem_config.yaml";

std::unique_ptr<AssemblyType>
build_assembly(specfem::runtime_configuration::setup &setup) {
  const auto mesh = specfem::io::read_3d_mesh(setup.get_databases(),
                                              setup.get_attenuation_setup());
  const type_real dt = setup.get_dt();
  const int nsteps = setup.get_nsteps();
  auto [sources, t0, starttime] = specfem::io::read_sources<dimension>(
      setup.get_source_entries(), nsteps, setup.get_t0(), dt,
      specfem::simulation::type::forward);
  [[maybe_unused]] const auto unused_starttime = starttime;
  setup.update_t0(t0);
  auto receivers = specfem::io::read_3d_receivers(setup.get_stations());

  return std::make_unique<AssemblyType>(
      mesh, setup.instantiate_quadrature(), sources, receivers,
      setup.get_seismogram_types(), setup.get_t0(), dt, nsteps,
      setup.get_max_seismogram_step(), setup.get_nstep_between_samples(),
      specfem::simulation::type::forward, setup.allocate_boundary_values(),
      setup.instantiate_property_reader());
}

// The pieces of a forward solver needed to step the forward wavefield, set up
// as time_marching<forward>::run() sets them up.
struct ForwardStepper {
  specfem::runtime_configuration::setup setup;
  std::unique_ptr<AssemblyType> assembly;
  std::shared_ptr<specfem::time_scheme::time_scheme> time_scheme;
  specfem::solver::MPIBuffers<dimension> mpi_buffers;

  ForwardStepper()
      : setup(config_path), assembly(build_assembly(setup)),
        time_scheme(setup.instantiate_timescheme(
            assembly->fields, specfem::simulation::type::forward)),
        mpi_buffers(specfem::solver::make_mpi_buffers(*assembly)) {
    const type_real dt = time_scheme->get_timestep();
    specfem::tag_dispatch::for_each(
        specfem::tag_dispatch::dimension_set<dimension>{} *
            MEDIUM_SET(acoustic, elastic, elastic_psv, elastic_sh, poroelastic,
                       elastic_psv_t, elastic_spin),
        [&]<typename ElementTags>() {
          specfem::solver::impl::init_medium_mass<
              ngll, specfem::tags::expand<ElementTags, forward>>(
              *assembly, mpi_buffers, dt);
        });
    mpi_buffers
        .template reset<specfem::data_access::DataClassType::mass_matrix>();
  }

  void advance(const int begin_step, const int end_step) {
    for (int step = begin_step; step < end_step; ++step) {
      specfem::solver::impl::apply_forward_step<ngll, forward, dimension>(
          *time_scheme, *assembly, mpi_buffers, step);
    }
  }
};

// Applies f to every attenuation view of every attenuating medium, in the
// order the in-memory snapshot lists them.
template <typename Function>
void for_each_attenuation_view(AssemblyType &assembly, Function &&f) {
  specfem::tag_dispatch::for_each(
      specfem::assembly::Attenuation<
          dimension>::attenuation_medium_combinations,
      [&]<typename TagsType>() {
        auto &medium =
            assembly.attenuation.attenuation_storage.template get<TagsType>();
        if (medium.element_range.extent(0) == 0)
          return;
        specfem::solver::impl::for_each_attenuation_view(medium, f);
      });
}

// Logical entries of a rank-4 or rank-5 element-first view, in index order.
template <typename ViewType>
std::vector<type_real> host_values(const ViewType &view) {
  const auto host = specfem::experimental::layout::create_mirror_view(view);
  specfem::experimental::layout::deep_copy(host, view);
  constexpr std::size_t rank = std::remove_cvref_t<ViewType>::rank();
  static_assert(rank == 4 || rank == 5);
  const std::size_t n_last = rank == 5 ? host.extent(4) : 1;
  std::vector<type_real> values;
  for (std::size_t e = 0; e < host.extent(0); ++e)
    for (std::size_t iz = 0; iz < host.extent(1); ++iz)
      for (std::size_t iy = 0; iy < host.extent(2); ++iy)
        for (std::size_t ix = 0; ix < host.extent(3); ++ix)
          for (std::size_t j = 0; j < n_last; ++j) {
            if constexpr (rank == 5) {
              values.push_back(host(e, iz, iy, ix, j));
            } else {
              values.push_back(host(e, iz, iy, ix));
            }
          }
  return values;
}

// Host copy of the forward state at one step.
struct ForwardState {
  std::vector<std::vector<type_real>> wavefield; ///< u, v, a
  std::vector<std::vector<type_real>> memory_variables;
  std::vector<std::vector<type_real>> strain;
};

ForwardState capture(AssemblyType &assembly) {
  ForwardState state;
  const auto &field = assembly.fields.forward.get_field<elastic>();
  for (const auto &device_view : { field.get_field(), field.get_field_dot(),
                                   field.get_field_dot_dot() }) {
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device_view);
    state.wavefield.emplace_back(host.data(), host.data() + host.size());
  }
  // Memory variables carry a trailing SLS axis; the strain does not.
  for_each_attenuation_view(assembly, [&](const auto &view) {
    constexpr std::size_t rank = std::remove_cvref_t<decltype(view)>::rank();
    (rank == 5 ? state.memory_variables : state.strain)
        .push_back(host_values(view));
  });
  return state;
}

// Overwrites the live forward state with values no step produces.
void perturb(AssemblyType &assembly) {
  const auto &field = assembly.fields.forward.get_field<elastic>();
  Kokkos::deep_copy(field.get_field(), type_real(3));
  Kokkos::deep_copy(field.get_field_dot(), type_real(3));
  Kokkos::deep_copy(field.get_field_dot_dot(), type_real(3));
  for_each_attenuation_view(assembly, [](const auto &view) {
    specfem::experimental::layout::fill(view, type_real(7));
  });
}

// Random displacement from a fixed seed, at rest, with quiescent attenuation.
void set_initial_state(AssemblyType &assembly) {
  const auto &field = assembly.fields.forward.get_field<elastic>();
  const auto host_displacement = Kokkos::create_mirror_view(field.get_field());
  std::mt19937 generator(20261214);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for (std::size_t i = 0; i < host_displacement.size(); ++i)
    host_displacement.data()[i] =
        static_cast<type_real>(distribution(generator));
  Kokkos::deep_copy(field.get_field(), host_displacement);
  Kokkos::deep_copy(field.get_field_dot(), type_real(0));
  Kokkos::deep_copy(field.get_field_dot_dot(), type_real(0));
  for_each_attenuation_view(assembly, [](const auto &view) {
    specfem::experimental::layout::fill(view, type_real(0));
  });
}

// max |actual - expected| / max |expected| over each array of a group. An
// array that is zero throughout (R_zz is never written) counts in absolute
// terms; at least one array of the group must be nonzero.
type_real maximum_relative_difference(
    const std::vector<std::vector<type_real>> &actual,
    const std::vector<std::vector<type_real>> &expected) {
  EXPECT_EQ(actual.size(), expected.size());
  type_real result = 0;
  bool any_nonzero = expected.empty();
  for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
    EXPECT_EQ(actual[i].size(), expected[i].size());
    type_real difference = 0;
    type_real scale = 0;
    for (std::size_t j = 0; j < std::min(actual[i].size(), expected[i].size());
         ++j) {
      difference =
          std::max(difference, std::abs(actual[i][j] - expected[i][j]));
      scale = std::max(scale, std::abs(expected[i][j]));
    }
    any_nonzero = any_nonzero || scale > 0;
    result = std::max(result, scale > 0 ? difference / scale : difference);
  }
  EXPECT_TRUE(any_nonzero) << "every array of the group is zero";
  return result;
}

std::string temporary_directory() {
  return boost::filesystem::current_path().string() +
         "/temp_checkpoint_restore";
}

} // namespace checkpoint_restore_test_impl

class CheckpointRestore : public ::testing::Test {
protected:
  void SetUp() override {
    stepper_ = std::make_unique<checkpoint_restore_test_impl::ForwardStepper>();
  }

  std::unique_ptr<checkpoint_restore_test_impl::ForwardStepper> stepper_;
};

TEST_F(CheckpointRestore, WriteReadContinueMatchesUninterruptedRun) {
  namespace impl = checkpoint_restore_test_impl;
  using AttenuationStateType =
      specfem::solver::impl::AttenuationState<impl::dimension>;

  constexpr int checkpoint_step = 10;
  constexpr int final_step = 20;
  auto &assembly = *stepper_->assembly;

  const std::string directory = impl::temporary_directory();
  boost::filesystem::remove_all(directory);
  boost::filesystem::create_directories(directory);

  // Uninterrupted run, writing a checkpoint on the way as a forward run does.
  impl::set_initial_state(assembly);
  stepper_->advance(0, checkpoint_step);
  const specfem::solver::impl::ForwardStateSnapshot<impl::dimension> snapshot{
    specfem::solver::impl::ForwardFieldSnapshot<impl::dimension>(
        assembly.fields.forward),
    AttenuationStateType::capture_from(assembly.attenuation)
  };
  specfem::periodic_tasks::wavefield_writer<impl::dimension,
                                            specfem::io_backends::NPY>
      writer(directory, checkpoint_step, false, true);
  writer.run(assembly, checkpoint_step);
  stepper_->advance(checkpoint_step, final_step);
  const auto uninterrupted = impl::capture(assembly);

  // In-memory snapshot restore, as at a retained segment boundary.
  impl::perturb(assembly);
  snapshot.restore_into(assembly);
  const auto from_snapshot = impl::capture(assembly);

  // Disk restore, as at a window checkpoint.
  impl::perturb(assembly);
  specfem::periodic_tasks::wavefield_reader<impl::dimension,
                                            specfem::io_backends::NPY>
      reader(directory, checkpoint_step, false);
  specfem::solver::impl::restore_forward_checkpoint<impl::ngll>(
      assembly, reader, checkpoint_step);
  const auto from_disk = impl::capture(assembly);

  stepper_->advance(checkpoint_step, final_step);
  const auto continued = impl::capture(assembly);
  boost::filesystem::remove_all(directory);

  ASSERT_EQ(from_disk.memory_variables.size(), 6u);

  const type_real restore_wavefield = impl::maximum_relative_difference(
      from_disk.wavefield, from_snapshot.wavefield);
  const type_real restore_memory = impl::maximum_relative_difference(
      from_disk.memory_variables, from_snapshot.memory_variables);
  const type_real restore_strain =
      impl::stores_strain ? impl::maximum_relative_difference(
                                from_disk.strain, from_snapshot.strain)
                          : type_real(0);
  const type_real continued_wavefield = impl::maximum_relative_difference(
      continued.wavefield, uninterrupted.wavefield);
  const type_real continued_memory = impl::maximum_relative_difference(
      continued.memory_variables, uninterrupted.memory_variables);
  const type_real continued_strain =
      impl::maximum_relative_difference(continued.strain, uninterrupted.strain);

  std::cout << "restore vs snapshot: wavefield " << restore_wavefield
            << ", memory variables " << restore_memory << ", strain "
            << restore_strain << "\ncontinued vs uninterrupted: wavefield "
            << continued_wavefield << ", memory variables " << continued_memory
            << ", strain " << continued_strain << std::endl;

  // Restored wavefield and memory variables are copies, so exact. On host
  // builds the recomputed strain and the continued run are bit-identical too;
  // the allowance covers GPU atomic summation order and FMA contraction. A
  // missing or wrong restore is off by O(1) or more.
  const type_real round_off = 100 * std::numeric_limits<type_real>::epsilon();
  EXPECT_LE(restore_wavefield, type_real(0));
  EXPECT_LE(restore_memory, type_real(0));
  EXPECT_LE(restore_strain, round_off);
  EXPECT_LE(continued_wavefield, round_off);
  EXPECT_LE(continued_memory, round_off);
  EXPECT_LE(continued_strain, round_off);
}

namespace checkpoint_restore_test_impl {

// Rounding bound of a GLL-5 gradient, in units of
// epsilon * (max|u| + |A| max|x|) / s, with s the smallest GLL spacing and |A|
// the largest row sum of the displacement gradient. Each nodal value is off by
// up to epsilon * max|u|, and the Jacobian, built from uncentred coordinates,
// by up to epsilon * max|x| relative to s. The derivative weights have an
// absolute row sum of at most 16.3 on [-1, 1], 5.7 / s in physical units; the
// remainder covers the sums.
constexpr type_real gradient_rounding_factor = 8;

struct LinearStrainResult {
  type_real maximum_error = 0;  ///< Largest |strain - exact strain|
  type_real rounding_scale = 0; ///< epsilon (max|u| + |A| max|x|) / s
  int points_checked = 0;       ///< GLL points compared
};

// Sets the displacement to u = A (x - c), with c the mesh centre, recomputes
// the attenuation strain and compares it with (A + A^T) / 2.
template <typename TestAssemblyType>
LinearStrainResult
linear_displacement_strain_error(TestAssemblyType &assembly) {
  LinearStrainResult result;
  // Only a stored-strain build instantiates the kernel and the strain views.
  if constexpr (stores_strain) {
    // Deliberately not symmetric
    constexpr type_real gradient[3][3] = { { 2e-3, -1e-3, 4e-4 },
                                           { 3e-3, 5e-4, -2e-3 },
                                           { 1e-3, 6e-4, -1.5e-3 } };

    using PointDisplacementType = specfem::point::displacement<
        specfem::tags::Tags<dimension, elastic, false>>;
    using IndexType = specfem::point::index<dimension, false>;

    const auto &coordinates = assembly.mesh.h_coord;
    const int nspec = coordinates.extent(0);
    const auto for_each_point = [&](const auto &f) {
      for (int ispec = 0; ispec < nspec; ++ispec)
        for (int iz = 0; iz < ngll; ++iz)
          for (int iy = 0; iy < ngll; ++iy)
            for (int ix = 0; ix < ngll; ++ix)
              f(ispec, iz, iy, ix);
    };

    // Centring keeps max|u| near |A| times the mesh radius.
    type_real lowest[3], highest[3], centre[3];
    std::fill_n(lowest, 3, std::numeric_limits<type_real>::max());
    std::fill_n(highest, 3, std::numeric_limits<type_real>::lowest());
    type_real smallest_spacing = std::numeric_limits<type_real>::max();
    type_real largest_coordinate = 0;
    for_each_point([&](int ispec, int iz, int iy, int ix) {
      for (int i = 0; i < 3; ++i) {
        lowest[i] = std::min(lowest[i], coordinates(ispec, iz, iy, ix, i));
        highest[i] = std::max(highest[i], coordinates(ispec, iz, iy, ix, i));
        largest_coordinate = std::max(
            largest_coordinate, std::abs(coordinates(ispec, iz, iy, ix, i)));
      }
      const int previous[3][3] = { { iz, iy, ix - 1 },
                                   { iz, iy - 1, ix },
                                   { iz - 1, iy, ix } };
      for (const auto &neighbour : previous) {
        if (neighbour[0] < 0 || neighbour[1] < 0 || neighbour[2] < 0)
          continue;
        type_real squared = 0;
        for (int i = 0; i < 3; ++i) {
          const type_real difference =
              coordinates(ispec, iz, iy, ix, i) -
              coordinates(ispec, neighbour[0], neighbour[1], neighbour[2], i);
          squared += difference * difference;
        }
        smallest_spacing = std::min(smallest_spacing, std::sqrt(squared));
      }
    });
    for (int i = 0; i < 3; ++i)
      centre[i] = type_real(0.5) * (lowest[i] + highest[i]);

    auto &field = assembly.fields.forward;
    type_real largest_displacement = 0;
    for_each_point([&](int ispec, int iz, int iy, int ix) {
      PointDisplacementType displacement;
      for (int i = 0; i < 3; ++i) {
        displacement(i) = 0;
        for (int j = 0; j < 3; ++j)
          displacement(i) +=
              gradient[i][j] * (coordinates(ispec, iz, iy, ix, j) - centre[j]);
        largest_displacement =
            std::max(largest_displacement, std::abs(displacement(i)));
      }
      specfem::assembly::store_on_host(IndexType(ispec, iz, iy, ix), field,
                                       displacement);
    });
    field.copy_to_device();
    type_real gradient_norm = 0;
    for (const auto &row : gradient)
      gradient_norm =
          std::max(gradient_norm,
                   std::abs(row[0]) + std::abs(row[1]) + std::abs(row[2]));
    result.rounding_scale =
        std::numeric_limits<type_real>::epsilon() *
        (largest_displacement + gradient_norm * largest_coordinate) /
        smallest_spacing;

    specfem::compute::compute_attenuation_strain<ngll>(assembly, field);

    const auto check = [&](const auto &device_strain, const int i,
                           const int j) {
      const type_real exact =
          type_real(0.5) * (gradient[i][j] + gradient[j][i]);
      for (const type_real value : host_values(device_strain)) {
        result.maximum_error =
            std::max(result.maximum_error, std::abs(value - exact));
        ++result.points_checked;
      }
    };

    specfem::tag_dispatch::for_each(
        specfem::assembly::Attenuation<
            dimension>::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          const auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          if (medium.element_range.extent(0) == 0)
            return;
          check(medium.epsilon_xx_att, 0, 0);
          check(medium.epsilon_yy_att, 1, 1);
          check(medium.epsilon_zz_att, 2, 2);
          check(medium.epsilon_xy_att, 0, 1);
          check(medium.epsilon_xz_att, 0, 2);
          check(medium.epsilon_yz_att, 1, 2);
        });
  }
  return result;
}

} // namespace checkpoint_restore_test_impl

TEST_F(CheckpointRestore, StrainFromLinearDisplacement) {
  namespace impl = checkpoint_restore_test_impl;
  if constexpr (!impl::stores_strain)
    GTEST_SKIP() << "This build keeps no attenuation strain.";

  const auto result =
      impl::linear_displacement_strain_error(*stepper_->assembly);
  std::cout << "strain error " << result.maximum_error << " = "
            << result.maximum_error / result.rounding_scale
            << " x epsilon (max|u| + |A| max|x|) / s over "
            << result.points_checked << " points" << std::endl;
  EXPECT_GT(result.points_checked, 0);
  EXPECT_GT(result.rounding_scale, type_real(0));
  EXPECT_LE(result.maximum_error,
            impl::gradient_rounding_factor * result.rounding_scale);
}

TEST_F(CheckpointRestore, StrainViewsFollowTheStrainSource) {
  namespace impl = checkpoint_restore_test_impl;
  using AttenuationType = specfem::assembly::Attenuation<impl::dimension>;
  // Three in-plane and three out-of-plane memory variables, plus six strains.
  constexpr std::size_t expected_view_count = impl::stores_strain ? 12 : 6;

  int n_checked = 0;
  specfem::tag_dispatch::for_each(
      AttenuationType::attenuation_medium_combinations,
      [&]<typename TagsType>() {
        const auto &medium = stepper_->assembly->attenuation.attenuation_storage
                                 .template get<TagsType>();
        if (medium.element_range.extent(0) == 0)
          return;
        using MediumType = std::remove_cvref_t<decltype(medium)>;
        EXPECT_EQ(
            std::tuple_size_v<decltype(specfem::solver::impl::attenuation_views<
                                       MediumType>())>,
            expected_view_count);
        const auto strain_allocated = [&](const auto &view) {
          return view.required_span_size() > 0;
        };
        EXPECT_EQ(strain_allocated(medium.epsilon_xx_att), impl::stores_strain);
        EXPECT_EQ(strain_allocated(medium.epsilon_yz_att), impl::stores_strain);
        EXPECT_EQ(strain_allocated(medium.h_epsilon_xx_att),
                  impl::stores_strain);
        int n_strain_views = 0;
        const_cast<MediumType &>(medium).for_each_strain_view(
            [&](const char *, auto &, auto &) { ++n_strain_views; });
        EXPECT_EQ(n_strain_views, impl::stores_strain ? 6 : 0);
        ++n_checked;
      });
  EXPECT_GT(n_checked, 0) << "No attenuating medium was exercised";
}

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
