#include "../../collapse_failures.hpp"
#include "../../io/layout_oracle.hpp"
#include "../test_fixture/test_fixture.hpp"
#include "specfem/attenuation/strain_source.hpp"
#include "specfem/compute/compute_attenuation_strain.tpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/io.hpp"
#include "specfem/io/impl/layout_view.hpp"
#include "specfem/io/wavefield/reader.hpp"
#include "specfem/io/wavefield/writer.hpp"
#include "specfem/point.hpp"
#include "specfem/solver/impl/attenuation_snapshot.hpp"
#include "specfem/tag_dispatch.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <boost/filesystem.hpp>
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace wavefield_checkpoint_impl {

using WriteBackend = specfem::io_backends::NPY<specfem::io::write>;
using ReadBackend = specfem::io_backends::NPY<specfem::io::read>;
using AttenuationType =
    specfem::assembly::Attenuation<specfem::element::dimension_tag::dim2>;

constexpr int checkpoint_step = 1;

std::string temp_directory(const std::string &suffix) {
  return boost::filesystem::current_path().string() +
         "/temp_wavefield_attenuation_" + suffix;
}

// Distinct function of the logical indices; `salt` separates datasets.
inline type_real pattern(const int salt, const std::size_t e,
                         const std::size_t iz, const std::size_t ix,
                         const std::size_t j) {
  return static_cast<type_real>(100000 * salt + 1000 * e + 100 * iz + 10 * ix +
                                j + 1);
}

// Applies f(salt, e, iz, ix, j, value_ref) over every logical entry.
template <typename View, typename F> void visit(View &view, F &&f) {
  constexpr std::size_t rank = View::rank();
  for (std::size_t e = 0; e < view.extent(0); ++e)
    for (std::size_t iz = 0; iz < view.extent(1); ++iz)
      for (std::size_t ix = 0; ix < view.extent(2); ++ix) {
        if constexpr (rank == 4) {
          for (std::size_t j = 0; j < view.extent(3); ++j)
            f(e, iz, ix, j, view(e, iz, ix, j));
        } else {
          f(e, iz, ix, std::size_t(0), view(e, iz, ix));
        }
      }
}

std::string attenuation_group_path(const std::string &dir,
                                   const specfem::element::medium_tag tag) {
  return dir + "/ForwardWavefield/Step000001/" +
         specfem::element::to_string(tag) + "/Attenuation";
}

// Fills every host view of every attenuation container with the pattern and
// pushes it to the device.
void fill_attenuation(
    specfem::assembly::assembly<specfem::element::dimension_tag::dim2>
        &assembly) {
  specfem::tag_dispatch::for_each(
      AttenuationType::attenuation_medium_combinations,
      [&]<typename TagsType>() {
        auto &medium =
            assembly.attenuation.attenuation_storage.template get<TagsType>();
        if (medium.element_range.extent(0) == 0)
          return;
        int salt = 0;
        medium.for_each_checkpoint_view([&](const std::string &,
                                            const auto &view) {
          const int s = salt++;
          visit(view,
                [&](std::size_t e, std::size_t iz, std::size_t ix,
                    std::size_t j, auto &v) { v = pattern(s, e, iz, ix, j); });
        });
      });
  assembly.attenuation.copy_to_device();
}

void zero_attenuation(
    specfem::assembly::assembly<specfem::element::dimension_tag::dim2>
        &assembly) {
  specfem::tag_dispatch::for_each(
      AttenuationType::attenuation_medium_combinations,
      [&]<typename TagsType>() {
        auto &medium =
            assembly.attenuation.attenuation_storage.template get<TagsType>();
        if (medium.element_range.extent(0) == 0)
          return;
        medium.for_each_checkpoint_view(
            [&](const std::string &, const auto &view) {
              specfem::experimental::layout::fill(view, type_real(0));
            });
      });
}

// Fills, writes one step, and zeroes the host views again.
void write_checkpoint(
    specfem::assembly::assembly<specfem::element::dimension_tag::dim2>
        &assembly,
    const std::string &dir) {
  fill_attenuation(assembly);
  specfem::io::wavefield_writer<WriteBackend> writer(dir, true);
  writer.run(assembly, checkpoint_step);
  zero_attenuation(assembly);
}

constexpr int linear_strain_ngll = 5;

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

// Sets the elastic displacement to u = A (x - c), with c the mesh centre,
// recomputes the attenuation strain and compares it with (A + A^T) / 2.
// The forward displacement and every attenuation view are restored on exit:
// the fixture shares them with the other tests.
template <typename AssemblyType>
LinearStrainResult linear_displacement_strain_error(AssemblyType &assembly) {
  LinearStrainResult result;
  // Only a stored-strain build instantiates the kernel and the strain views.
  if constexpr (specfem::attenuation::strain_source ==
                specfem::attenuation::StrainSource::stored) {
    constexpr auto dim2 = specfem::element::dimension_tag::dim2;
    constexpr auto elastic_psv = specfem::element::medium_tag::elastic_psv;
    // u_x = a_xx x + a_xz z, u_z = a_zx x + a_zz z
    constexpr type_real a_xx = 2e-3, a_xz = -1e-3, a_zx = 3e-3, a_zz = 5e-4;

    using PointDisplacementType = specfem::point::displacement<
        specfem::tags::Tags<dim2, elastic_psv, false>>;
    using IndexType = specfem::point::index<dim2, false>;

    auto &field = assembly.fields.forward;
    const auto &medium_field = field.template get_field<elastic_psv>();
    const auto device_displacement = medium_field.get_field();
    const auto host_displacement = medium_field.get_host_field();

    // Saved state, put back before returning.
    using FieldViewType = std::remove_cvref_t<decltype(device_displacement)>;
    FieldViewType saved_device_displacement("saved_displacement",
                                            device_displacement.extent(0),
                                            device_displacement.extent(1));
    Kokkos::deep_copy(saved_device_displacement, device_displacement);
    const auto saved_host_displacement =
        Kokkos::create_mirror(host_displacement);
    Kokkos::deep_copy(saved_host_displacement, host_displacement);
    const auto saved_attenuation =
        specfem::solver::impl::AttenuationState<dim2>::capture_from(
            assembly.attenuation);

    // Centring keeps max|u| near |A| times the mesh radius.
    const type_real x_centre =
        type_real(0.5) * (assembly.mesh.xmin + assembly.mesh.xmax);
    const type_real z_centre =
        type_real(0.5) * (assembly.mesh.zmin + assembly.mesh.zmax);
    const auto &coordinates = assembly.mesh.h_coord;
    const auto elements =
        assembly.element_types.get_elements_on_host(elastic_psv);
    type_real largest_displacement = 0;
    type_real largest_coordinate = 0;
    type_real smallest_spacing = std::numeric_limits<type_real>::max();
    for (std::size_t e = 0; e < elements.size(); ++e) {
      const int ispec = elements(e);
      for (int iz = 0; iz < linear_strain_ngll; ++iz)
        for (int ix = 0; ix < linear_strain_ngll; ++ix) {
          const type_real x = coordinates(0, ispec, iz, ix) - x_centre;
          const type_real z = coordinates(1, ispec, iz, ix) - z_centre;
          PointDisplacementType displacement;
          displacement(0) = a_xx * x + a_xz * z;
          displacement(1) = a_zx * x + a_zz * z;
          largest_displacement =
              std::max({ largest_displacement, std::abs(displacement(0)),
                         std::abs(displacement(1)) });
          largest_coordinate = std::max(
              { largest_coordinate, std::abs(coordinates(0, ispec, iz, ix)),
                std::abs(coordinates(1, ispec, iz, ix)) });
          specfem::assembly::store_on_host(IndexType(ispec, iz, ix), field,
                                           displacement);
          if (ix > 0)
            smallest_spacing =
                std::min(smallest_spacing,
                         std::hypot(coordinates(0, ispec, iz, ix) -
                                        coordinates(0, ispec, iz, ix - 1),
                                    coordinates(1, ispec, iz, ix) -
                                        coordinates(1, ispec, iz, ix - 1)));
          if (iz > 0)
            smallest_spacing =
                std::min(smallest_spacing,
                         std::hypot(coordinates(0, ispec, iz, ix) -
                                        coordinates(0, ispec, iz - 1, ix),
                                    coordinates(1, ispec, iz, ix) -
                                        coordinates(1, ispec, iz - 1, ix)));
        }
    }
    const type_real gradient_norm = std::max(std::abs(a_xx) + std::abs(a_xz),
                                             std::abs(a_zx) + std::abs(a_zz));
    result.rounding_scale =
        std::numeric_limits<type_real>::epsilon() *
        (largest_displacement + gradient_norm * largest_coordinate) /
        smallest_spacing;
    Kokkos::deep_copy(device_displacement, host_displacement);

    specfem::compute::compute_attenuation_strain<linear_strain_ngll>(assembly,
                                                                     field);

    const auto check = [&](const auto &device_strain, const type_real exact) {
      auto host_strain =
          specfem::experimental::layout::create_mirror_view(device_strain);
      specfem::experimental::layout::deep_copy(host_strain, device_strain);
      visit(host_strain, [&](std::size_t, std::size_t, std::size_t, std::size_t,
                             const type_real value) {
        result.maximum_error =
            std::max(result.maximum_error, std::abs(value - exact));
        ++result.points_checked;
      });
    };

    specfem::tag_dispatch::for_each(
        AttenuationType::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          const auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          if (medium.element_range.extent(0) == 0)
            return;
          check(medium.epsilon_xx_att, a_xx);
          check(medium.epsilon_zz_att, a_zz);
          check(medium.epsilon_xz_att, type_real(0.5) * (a_xz + a_zx));
        });

    Kokkos::deep_copy(device_displacement, saved_device_displacement);
    Kokkos::deep_copy(host_displacement, saved_host_displacement);
    saved_attenuation.restore_into(assembly.attenuation);
  }
  return result;
}

} // namespace wavefield_checkpoint_impl

TEST_F(Assembly2D, AttenuationCheckpointRoundTrip) {
  namespace impl = wavefield_checkpoint_impl;
  int n_checked = 0;

  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto suffix = std::get<4>(parameters);
    auto assembly = std::get<5>(parameters);
    if (!Test.is_attenuation_enabled())
      continue;

    const std::string dir = impl::temp_directory(suffix + "_roundtrip");
    boost::filesystem::remove_all(dir);
    boost::filesystem::create_directories(dir);

    impl::write_checkpoint(assembly, dir);

    specfem::io::wavefield_reader<impl::ReadBackend> reader(dir);
    reader.run(assembly, impl::checkpoint_step);

    specfem::tag_dispatch::for_each(
        impl::AttenuationType::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          const std::size_t nspec_attn = medium.element_range.extent(0);
          if (nspec_attn == 0)
            return;
          int salt = 0;
          medium.for_each_checkpoint_view([&](const std::string &name,
                                              const auto &view) {
            const int s = salt++;
            std::size_t n_entries = 0;
            {
              COLLAPSE_FAILURES(Test.name + " " + name);
              impl::visit(view, [&](std::size_t e, std::size_t iz,
                                    std::size_t ix, std::size_t j, auto &v) {
                EXPECT_NEAR(v, impl::pattern(s, e, iz, ix, j), 1e-3)
                    << "(" << e << ", " << iz << ", " << ix << ", " << j << ")";
                ++n_entries;
              });
            }
            EXPECT_GT(n_entries, 0u) << name;
          });
          ++n_checked;
        });

    boost::filesystem::remove_all(dir);
  }
  EXPECT_GT(n_checked, 0) << "No attenuation container was exercised";
}

TEST_F(Assembly2D, AttenuationCheckpointHeaderIsRankOne) {
  namespace impl = wavefield_checkpoint_impl;
  int n_checked = 0;

  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto suffix = std::get<4>(parameters);
    auto assembly = std::get<5>(parameters);
    if (!Test.is_attenuation_enabled())
      continue;

    const std::string dir = impl::temp_directory(suffix + "_header");
    boost::filesystem::remove_all(dir);
    boost::filesystem::create_directories(dir);
    impl::write_checkpoint(assembly, dir);

    specfem::tag_dispatch::for_each(
        impl::AttenuationType::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          if (medium.element_range.extent(0) == 0)
            return;
          const std::string group =
              impl::attenuation_group_path(dir, TagsType::medium_tag);

          const auto raw = specfem_test::layout_oracle::read_npy_raw<type_real>(
              group + "/Rxx.npy");
          ASSERT_EQ(raw.shape.size(), 1u);
          const auto &view = medium.h_memory_variable_Rxx;
          EXPECT_EQ(raw.data.size(), view.required_span_size());
          EXPECT_EQ(raw.shape[0], view.required_span_size());

          namespace hl = specfem::experimental::layout;
          Kokkos::View<std::string *, Kokkos::HostSpace> layout("Rxx_layout",
                                                                1);
          boost::filesystem::path group_path(group);
          specfem::io_backends::impl::NPY::Dataset<decltype(layout),
                                                   specfem::io::read>(
              group_path, "Rxx_layout", layout)
              .read();
          EXPECT_EQ(layout(0), hl::encode(hl::describe(view)));
          // The strain is recomputed from the displacement on restore.
          for (const std::string name :
               { "EpsilonXX", "EpsilonZZ", "EpsilonXZ" })
            EXPECT_FALSE(boost::filesystem::exists(group + "/" + name + ".npy"))
                << name;
          ++n_checked;
        });

    boost::filesystem::remove_all(dir);
  }
  EXPECT_GT(n_checked, 0) << "No attenuation container was exercised";
}

TEST_F(Assembly2D, AttenuationCheckpointLayoutMismatchThrows) {
  namespace impl = wavefield_checkpoint_impl;
  int n_checked = 0;

  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto suffix = std::get<4>(parameters);
    auto assembly = std::get<5>(parameters);
    if (!Test.is_attenuation_enabled())
      continue;

    const std::string dir = impl::temp_directory(suffix + "_mismatch");
    boost::filesystem::remove_all(dir);
    boost::filesystem::create_directories(dir);
    impl::write_checkpoint(assembly, dir);

    // Change the saved element kind for one view in each attenuating medium.
    const int n_before = n_checked;
    specfem::tag_dispatch::for_each(
        impl::AttenuationType::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          if (medium.element_range.extent(0) == 0)
            return;
          namespace hl = specfem::experimental::layout;
          Kokkos::View<std::string *, Kokkos::HostSpace> bad("bad_layout", 1);
          bad(0) = hl::encode(hl::describe(medium.h_memory_variable_Rxx));
          ASSERT_EQ(bad(0).find("hl1;float"), 0u);
          bad(0).replace(4, 5, "uint");
          boost::filesystem::path group_path(
              impl::attenuation_group_path(dir, TagsType::medium_tag));
          specfem::io_backends::impl::NPY::Dataset<decltype(bad),
                                                   specfem::io::write>(
              group_path, "Rxx_layout", bad)
              .write();
          ++n_checked;
        });

    if (n_checked == n_before) {
      // No attenuating elements in this config: nothing is checkpointed.
      boost::filesystem::remove_all(dir);
      continue;
    }

    specfem::io::wavefield_reader<impl::ReadBackend> reader(dir);
    EXPECT_THROW(reader.run(assembly, impl::checkpoint_step),
                 std::runtime_error)
        << Test.name;

    boost::filesystem::remove_all(dir);
  }
  EXPECT_GT(n_checked, 0) << "No attenuation container was exercised";
}

TEST_F(Assembly2D, WavefieldCoordinatesLayout) {
  namespace impl = wavefield_checkpoint_impl;
  namespace oracle = specfem_test::layout_oracle;
  int n_media = 0;

  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto suffix = std::get<4>(parameters);
    auto assembly = std::get<5>(parameters);

    const std::string dir = impl::temp_directory(suffix + "_coordinates");
    boost::filesystem::remove_all(dir);
    boost::filesystem::create_directories(dir);

    {
      specfem::io::wavefield_writer<impl::WriteBackend> writer(dir, false);
      writer.initialize(assembly);
    }

    const int nspec = assembly.mesh.nspec;
    const int ngllz = assembly.mesh.element_grid.ngllz;
    const int ngllx = assembly.mesh.element_grid.ngllx;
    auto &forward = assembly.fields.forward;

    specfem::tag_dispatch::for_each(
        std::remove_reference_t<decltype(forward)>::combinations,
        [&]<typename TagsType>() {
          constexpr auto medium_tag = TagsType::medium_tag;
          const int nglob = forward.template get_nglob<medium_tag>();
          if (nglob == 0)
            return;
          const std::string group = dir + "/ForwardWavefield/Coordinates/" +
                                    specfem::element::to_string(medium_tag) +
                                    "/";
          const auto elements =
              assembly.element_types.get_elements_on_host(medium_tag);
          const std::size_t n_elements = elements.size();

          const auto x = oracle::read_npy_raw<type_real>(group + "X.npy");
          const auto z = oracle::read_npy_raw<type_real>(group + "Z.npy");
          const auto mapping = oracle::read_npy_raw<int>(group + "mapping.npy");
          const auto indices =
              oracle::read_npy_raw<int>(group + "element_indices.npy");

          ASSERT_EQ(x.shape.size(), 1u);
          ASSERT_EQ(z.shape.size(), 1u);
          EXPECT_EQ(x.data.size(), static_cast<std::size_t>(nglob));
          EXPECT_EQ(z.data.size(), static_cast<std::size_t>(nglob));
          ASSERT_EQ(mapping.shape.size(), 3u);
          EXPECT_EQ(mapping.shape[0], n_elements);
          EXPECT_EQ(mapping.shape[1], static_cast<std::size_t>(ngllz));
          EXPECT_EQ(mapping.shape[2], static_cast<std::size_t>(ngllx));
          EXPECT_FALSE(mapping.fortran_order);
          ASSERT_EQ(indices.shape.size(), 1u);
          ASSERT_EQ(indices.data.size(), n_elements);

          {
            COLLAPSE_FAILURES(Test.name);
            for (std::size_t e = 0; e < n_elements; ++e) {
              const int ispec = indices.data[e];
              ASSERT_GE(ispec, 0);
              ASSERT_LT(ispec, nspec);
              EXPECT_EQ(ispec, elements(e)) << "e=" << e;
              for (int iz = 0; iz < ngllz; ++iz)
                for (int ix = 0; ix < ngllx; ++ix) {
                  const int iglob =
                      mapping.at({ e, static_cast<std::size_t>(iz),
                                   static_cast<std::size_t>(ix) });
                  ASSERT_GE(iglob, 0);
                  ASSERT_LT(iglob, nglob);
                  EXPECT_NEAR(x.data[iglob],
                              assembly.mesh.h_coord(0, ispec, iz, ix), 1e-4)
                      << "(" << e << ", " << iz << ", " << ix << ")";
                  EXPECT_NEAR(z.data[iglob],
                              assembly.mesh.h_coord(1, ispec, iz, ix), 1e-4)
                      << "(" << e << ", " << iz << ", " << ix << ")";
                }
            }
          }
          ++n_media;
        });

    boost::filesystem::remove_all(dir);
  }
  EXPECT_GT(n_media, 0) << "No medium was exercised";
}

TEST_F(Assembly2D, AttenuationStrainFromLinearDisplacement) {
  namespace impl = wavefield_checkpoint_impl;
  if constexpr (specfem::attenuation::strain_source !=
                specfem::attenuation::StrainSource::stored)
    GTEST_SKIP() << "This build keeps no attenuation strain.";

  int n_checked = 0;
  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto assembly = std::get<5>(parameters);
    if (!Test.is_attenuation_enabled() ||
        assembly.mesh.element_grid.ngllx != impl::linear_strain_ngll)
      continue;

    const auto result = impl::linear_displacement_strain_error(assembly);
    if (result.points_checked == 0)
      continue; // attenuation requested, but no medium supports it
    std::cout << Test.name << ": strain error " << result.maximum_error << " = "
              << result.maximum_error / result.rounding_scale
              << " x epsilon (max|u| + |A| max|x|) / s over "
              << result.points_checked << " points" << std::endl;
    EXPECT_GT(result.rounding_scale, type_real(0)) << Test.name;
    EXPECT_LE(result.maximum_error,
              impl::gradient_rounding_factor * result.rounding_scale)
        << Test.name;
    ++n_checked;
  }
  EXPECT_GT(n_checked, 0) << "No attenuating configuration was exercised";
}

TEST_F(Assembly2D, AttenuationStrainViewsFollowTheStrainSource) {
  namespace impl = wavefield_checkpoint_impl;
  constexpr bool stores_strain = specfem::attenuation::stores_strain;
  // Three memory variables, plus three strain components.
  constexpr std::size_t expected_view_count = stores_strain ? 6 : 3;

  int n_checked = 0;
  for (auto parameters : *this) {
    auto Test = std::get<0>(parameters);
    auto assembly = std::get<5>(parameters);
    if (!Test.is_attenuation_enabled())
      continue;

    specfem::tag_dispatch::for_each(
        impl::AttenuationType::attenuation_medium_combinations,
        [&]<typename TagsType>() {
          auto &medium =
              assembly.attenuation.attenuation_storage.template get<TagsType>();
          if (medium.element_range.extent(0) == 0)
            return;
          using MediumType = std::remove_cvref_t<decltype(medium)>;
          EXPECT_EQ(
              std::tuple_size_v<decltype(specfem::solver::impl::
                                             attenuation_views<MediumType>())>,
              expected_view_count)
              << Test.name;
          EXPECT_EQ(medium.epsilon_xx_att.required_span_size() > 0,
                    stores_strain)
              << Test.name;
          EXPECT_EQ(medium.h_epsilon_xz_att.required_span_size() > 0,
                    stores_strain)
              << Test.name;
          int n_strain_views = 0;
          medium.for_each_strain_view(
              [&](const char *, auto &, auto &) { ++n_strain_views; });
          EXPECT_EQ(n_strain_views, stores_strain ? 3 : 0) << Test.name;
          ++n_checked;
        });
  }
  EXPECT_GT(n_checked, 0) << "No attenuation container was exercised";
}
