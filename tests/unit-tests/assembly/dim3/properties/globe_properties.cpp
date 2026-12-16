#include "specfem/assembly/assembly/dim3/globe_properties.hpp"
#include "globe_model_evaluator.h"
#include "specfem/assembly/gravity/dim3/radial_profile.hpp"
#include "specfem/globe/model_evaluator.hpp"
#include "specfem/globe/region_codes.hpp"
#include "specfem/io.hpp"
#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/tag_dispatch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace specfem::assembly::globe_properties_test_impl {

constexpr auto dimension = specfem::element::dimension_tag::dim3;
using Medium = specfem::element::medium_tag;
using Property = specfem::element::property_tag;
using Region = specfem::element::region_tag;
using Assembly = specfem::assembly::assembly<dimension>;
using Index = specfem::point::index<dimension, false>;
constexpr double tolerance = std::is_same_v<type_real, double> ? 1.e-10 : 2.e-6;

template <typename Value>
KOKKOS_INLINE_FUNCTION type_real gravity_lane(const Value &value, int lane) {
  if constexpr (std::is_arithmetic_v<Value>) {
    return value;
  } else {
    return value[lane];
  }
}

template <Medium MediumTag, typename Point, int NComp>
KOKKOS_INLINE_FUNCTION void
gravity_components(const Point &point, type_real (&out)[NComp], int lane) {
  if constexpr (MediumTag == Medium::elastic) {
    for (int c = 0; c < 3; ++c)
      out[c] = gravity_lane(point.density_gravity(c), lane);
    for (int c = 0; c < 3; ++c)
      for (int d = 0; d < 3; ++d)
        out[3 + 3 * c + d] =
            gravity_lane(point.density_gravity_gradient(c, d), lane);
  } else {
    for (int c = 0; c < 3; ++c)
      out[c] = gravity_lane(point.fluid_gravity(c), lane);
  }
}

// Only construct the geometry and containers consumed by the property builder.
// The fixture includes ellipticity, so final and reference coordinates differ.
struct GlobeFixture {
  specfem::mesh::globe3d_mesh mesh;
  Assembly assembly;

  explicit GlobeFixture(const bool anisotropic,
                        const specfem::element::gravity_tag gravity =
                            specfem::element::gravity_tag::none)
      : mesh(specfem::io::read_globe_mesh(
            "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
            "proc000000_specfempp_database.bin",
            specfem::attenuation::Setup{})) {
    if (anisotropic) {
      mesh.globe.model_config.model_name = "1D_transversely_isotropic_prem";
      // This variant intentionally changes the fixture's resolved model.
      mesh.globe.model_verification.codes.clear();
      mesh.globe.model_verification.flags.clear();
      for (int i = 0; i < mesh.nspec; ++i) {
        if (mesh.globe.element_context[i].region == Region::crust_mantle) {
          mesh.tags.tags_container(i).property_tag = Property::anisotropic;
        }
      }
    }
    const specfem::quadrature::quadratures quadrature(
        specfem::quadrature::gll::gll{});
    assembly.mesh = { mesh.nspec,
                      mesh.control_nodes.ngnod,
                      mesh.element_grid.ngllz,
                      mesh.element_grid.nglly,
                      mesh.element_grid.ngllx,
                      mesh.tags,
                      mesh.adjacency_graph,
                      mesh.control_nodes,
                      quadrature,
                      mesh.globe.reference_coordinates };
    assembly.mesh.compute_spherical_coordinates();
    assembly.element_types = {
      mesh.nspec, assembly.mesh.element_grid, assembly.mesh,
      mesh.tags,  mesh.globe.element_context, gravity
    };
    assembly.properties = { assembly.element_types, assembly.mesh,
                            mesh.materials, true };
  }
};

template <Medium MediumTag, Property PropertyTag>
void check_properties(const GlobeFixture &fixture,
                      const specfem::globe::ModelEvaluator &oracle,
                      std::ofstream &profile) {
  using Point = specfem::point::properties<
      specfem::tags::Tags<dimension, MediumTag, PropertyTag, false>>;
  const auto &assembly = fixture.assembly;
  const auto &types = assembly.element_types;
  const auto elements = types.get_elements_on_host(MediumTag, PropertyTag);
  const auto properties = assembly.properties;
  const int nx = assembly.mesh.element_grid.ngllx;
  const int ny = assembly.mesh.element_grid.nglly;
  const int nz = assembly.mesh.element_grid.ngllz;
  const int npoints = nx * ny * nz;
  ASSERT_GT(elements.extent(0), 0);

  // Load on device, then compare against independently loaded host properties.
  Kokkos::View<Point *> device_points("globe_device_properties",
                                      elements.extent(0) * npoints);
  const int begin = elements.begin_index();
  Kokkos::parallel_for(
      "check_globe_properties", device_points.extent(0),
      KOKKOS_LAMBDA(const int i) {
        const int p = i % npoints;
        const Index index(begin + i / npoints, p / (nx * ny), (p / nx) % ny,
                          p % nx);
        specfem::assembly::load_on_device(index, properties, device_points(i));
      });
  const auto host_points =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device_points);

  std::size_t samples = 0;
  std::size_t tiso_samples = 0;
  std::array<std::size_t, 3> region_samples{};
  for (int e = 0; e < elements.extent(0); ++e) {
    const int ispec = elements(e);
    const auto region = types.get_region_tag(ispec);
    EXPECT_EQ(types.get_medium_tag(ispec), region == Region::outer_core
                                               ? Medium::acoustic
                                               : Medium::elastic);
    for (int p = 0; p < npoints; ++p) {
      const Index index(ispec, p / (nx * ny), (p / nx) % ny, p % nx);
      Point point;
      specfem::assembly::load_on_host(index, properties, point);
      ASSERT_GT(point.rho(), 0.0);
      ASSERT_GT(point.kappa(), 0.0);
      if constexpr (MediumTag == Medium::elastic) {
        ASSERT_GT(point.mu(), 0.0);
      } else {
        ASSERT_GT(point.rho_inverse(), 0.0);
      }
      for (int field = 0; field < Point::nprops; ++field) {
        ASSERT_NEAR(point[field], host_points(e * npoints + p)[field],
                    std::numeric_limits<type_real>::epsilon() *
                        std::max(1.0, std::abs(double(point[field]))));
      }
    }

    // Sample elements throughout each medium, including both core regions.
    if (e % std::max(1, elements.extent(0) / 100) != 0 &&
        e != elements.extent(0) - 1) {
      continue;
    }
    std::vector<double> xyz(3 * npoints);
    for (int p = 0; p < npoints; ++p) {
      for (int d = 0; d < 3; ++d) {
        xyz[3 * p + d] = assembly.mesh.h_reference_coord(
            ispec, p / (nx * ny), (p / nx) % ny, p % nx, d);
      }
    }
    const int region_code = specfem::globe::to_region_code(region);
    const auto expected = oracle.evaluate_element(
        region_code, types.idoubling(ispec), types.rmin(ispec),
        types.rmax(ispec), types.elem_in_crust(ispec),
        types.elem_in_mantle(ispec), xyz);
    for (int p = 0; p < npoints; ++p) {
      const Index index(ispec, p / (nx * ny), (p / nx) % ny, p % nx);
      Point point;
      specfem::assembly::load_on_host(index, properties, point);
      const double rho = expected.rho[p];
      const double vp = expected.vp_iso[p];
      const double vs = expected.vs_iso[p];
      EXPECT_NEAR(point.rho(), rho, tolerance * rho);
      if constexpr (PropertyTag == Property::anisotropic) {
        double expected_stiffness[21];
        if (expected.is_anisotropic) {
          std::copy_n(&expected.cij[21 * p], 21, expected_stiffness);
        } else {
          // Independent of the production path: angles come straight from the
          // final GLL coordinates (not the spherical cache), and the rotation
          // is globe's own rotate_tensor_Love_to_global.
          double x[3];
          for (int d = 0; d < 3; ++d) {
            x[d] = assembly.mesh.h_coord(ispec, p / (nx * ny), (p / nx) % ny,
                                         p % nx, d);
          }
          const double radius =
              std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
          const double theta = std::acos(x[2] / radius);
          const double phi = std::atan2(x[1], x[0]);
          globe_evaluator_rotate_tiso_to_cij(
              theta, phi, expected.rho[p], expected.vpv[p], expected.vph[p],
              expected.vsv[p], expected.vsh[p], expected.eta[p],
              expected_stiffness);
          ++tiso_samples;
        }
        double tensor_scale = 1.0;
        for (int c = 0; c < 21; ++c) {
          tensor_scale =
              std::max(tensor_scale, std::abs(expected_stiffness[c]));
        }
        for (int c = 0; c < 21; ++c) {
          if (expected.is_anisotropic) {
            // Full anisotropy must be stored unrotated.
            EXPECT_EQ(point[c], static_cast<type_real>(expected_stiffness[c]));
          }
          EXPECT_NEAR(point[c], expected_stiffness[c], tolerance * tensor_scale)
              << "element " << ispec << ", point " << p << ", component " << c;
        }
      } else {
        const double mu = rho * vs * vs;
        const double kappa = rho * vp * vp - 4.0 / 3.0 * mu;
        EXPECT_NEAR(point.kappa(), kappa, tolerance * kappa);
        if constexpr (MediumTag == Medium::elastic) {
          EXPECT_NEAR(point.mu(), mu, tolerance * mu);
        } else {
          EXPECT_NEAR(point.rho_inverse(), 1.0 / rho, tolerance / rho);
        }
      }
      ++samples;
      ++region_samples[region_code - 1];
      if (fixture.mesh.globe.model_config.model_name == "1D_isotropic_prem") {
        const double radius = std::sqrt(xyz[3 * p] * xyz[3 * p] +
                                        xyz[3 * p + 1] * xyz[3 * p + 1] +
                                        xyz[3 * p + 2] * xyz[3 * p + 2]);
        const double r_prem =
            std::clamp(radius, double(types.rmin(ispec)) * 1.000001,
                       double(types.rmax(ispec)) * 0.999999);
        const auto prem =
            oracle.prem_reference(r_prem, types.idoubling(ispec), region_code);
        EXPECT_NEAR(point.rho(), prem.rho, tolerance * prem.rho);
        EXPECT_NEAR(point.vp(), prem.vp_iso, tolerance * prem.vp_iso);
        EXPECT_NEAR(point.vs(), prem.vs_iso,
                    tolerance * std::max(1.0, prem.vs_iso));
        if (profile.is_open()) {
          profile << r_prem << ',' << point.rho() << ',' << point.vp() << ','
                  << point.vs() << ',' << prem.rho << ',' << prem.vp_iso << ','
                  << prem.vs_iso << '\n';
        }
      }
    }
  }
  EXPECT_GE(samples, 100u);
  if (PropertyTag == Property::anisotropic &&
      fixture.mesh.globe.model_config.model_name ==
          "1D_transversely_isotropic_prem") {
    // #2045 acceptance: at least 50 TISO GLL points against globe's rotation.
    EXPECT_GE(tiso_samples, 50u);
  }
  for (const auto region :
       { Region::crust_mantle, Region::outer_core, Region::inner_core }) {
    bool present = false;
    for (int e = 0; e < elements.extent(0); ++e) {
      present |= types.get_region_tag(elements(e)) == region;
    }
    if (present) {
      EXPECT_GE(region_samples[specfem::globe::to_region_code(region) - 1],
                100u);
    }
  }
}

class GlobeProperties : public ::testing::TestWithParam<bool> {};

class RecordingReader : public specfem::io::reader {
public:
  bool called = false;
  void read(specfem::assembly::assembly<specfem::element::dimension_tag::dim2>
                &) override {}
  void read(Assembly &) override { called = true; }
};

struct ReaderAssemblySetup {
  specfem::mesh::globe3d_mesh mesh = specfem::io::read_globe_mesh(
      "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
      "proc000000_specfempp_database.bin",
      specfem::attenuation::Setup{});
  std::shared_ptr<RecordingReader> reader = std::make_shared<RecordingReader>();

  Assembly construct(specfem::simulation::type simulation =
                         specfem::simulation::type::forward) const {
    const specfem::quadrature::quadratures quadrature(
        specfem::quadrature::gll::gll{});
    std::vector<std::shared_ptr<specfem::sources::source<dimension>>> sources;
    return Assembly(mesh, quadrature, sources, {}, {}, 0.0, 0.1, 1, 1, 1,
                    simulation, false, reader);
  }
};

using Gravity = specfem::assembly::Gravity<dimension>;
using GravityTag = specfem::element::gravity_tag;

/** @brief Whether both gravity containers are unallocated. */
bool gravity_is_empty(const Gravity &gravity) {
  return gravity.get_container<Medium::elastic, GravityTag::cowling>()
                 .g_over_r.size() == 0 &&
         gravity.get_container<Medium::acoustic, GravityTag::cowling>()
                 .factor_over_r.size() == 0;
}

/**
 * @brief Gravity terms rebuilt on the host at every GLL point, stored by
 * medium-local assembled point so shared points can be compared.
 */
struct HostGravity {
  Kokkos::View<type_real *[3], Kokkos::LayoutRight, Kokkos::HostSpace> solid;
  Kokkos::View<type_real *[6], Kokkos::LayoutRight, Kokkos::HostSpace> tensor;
  Kokkos::View<type_real *[3], Kokkos::LayoutRight, Kokkos::HostSpace> fluid;

  template <typename FieldType>
  HostGravity(const Gravity &gravity,
              const specfem::assembly::mesh<dimension> &mesh,
              const specfem::assembly::element_types<dimension> &types,
              const FieldType &field)
      : solid("solid", field.template get_nglob<Medium::elastic>()),
        tensor("tensor", field.template get_nglob<Medium::elastic>()),
        fluid("fluid", field.template get_nglob<Medium::acoustic>()) {
    using SolidTags = specfem::tags::Tags<dimension, Medium::elastic, false>;
    using FluidTags = specfem::tags::Tags<dimension, Medium::acoustic, false>;
    const auto &grid = mesh.element_grid;
    for (int ispec = 0; ispec < mesh.nspec; ++ispec) {
      const bool acoustic = types.get_medium_tag(ispec) == Medium::acoustic;
      for (int iz = 0; iz < grid.ngllz; ++iz) {
        for (int iy = 0; iy < grid.nglly; ++iy) {
          for (int ix = 0; ix < grid.ngllx; ++ix) {
            const Index index(ispec, iz, iy, ix);
            if (acoustic) {
              specfem::point::gravity<FluidTags, GravityTag::cowling> point;
              specfem::assembly::load_on_host(index, mesh, gravity, point);
              const int iglob =
                  field.template get_iglob<false, Medium::acoustic>(ispec, iz,
                                                                    iy, ix);
              for (int c = 0; c < 3; ++c) {
                fluid(iglob, c) = point.fluid_gravity(c);
              }
            } else {
              specfem::point::gravity<SolidTags, GravityTag::cowling> point;
              specfem::assembly::load_on_host(index, mesh, gravity, point);
              const int iglob =
                  field.template get_iglob<false, Medium::elastic>(ispec, iz,
                                                                   iy, ix);
              // Symmetric tensor in xx, yy, zz, xy, xz, yz order.
              constexpr int row[6] = { 0, 1, 2, 0, 0, 1 };
              constexpr int column[6] = { 0, 1, 2, 1, 2, 2 };
              for (int c = 0; c < 3; ++c) {
                solid(iglob, c) = point.density_gravity(c);
              }
              for (int c = 0; c < 6; ++c) {
                tensor(iglob, c) =
                    point.density_gravity_gradient(row[c], column[c]);
                EXPECT_EQ(point.density_gravity_gradient(row[c], column[c]),
                          point.density_gravity_gradient(column[c], row[c]));
              }
            }
          }
        }
      }
    }
  }
};

using Interfaces = specfem::assembly::conforming_interfaces<dimension>;
using CowlingInterfacePoint = specfem::point::conforming_interface<
    dimension, specfem::element_coupling::interface_tag::elastic_acoustic,
    specfem::element::boundary_tag::none, GravityTag::cowling>;

/**
 * @brief Self element of every @p interface face whose self element carries
 * @p gravity, in face order.
 */
std::vector<int> interface_elements(
    const Assembly &assembly, const GravityTag gravity,
    const specfem::element_coupling::interface_tag interface =
        specfem::element_coupling::interface_tag::elastic_acoustic) {
  const auto [self_faces, coupled_faces] =
      assembly.element_intersections.get_intersections_on_host(
          specfem::element_connections::type::weakly_conforming, interface,
          specfem::element::boundary_tag::none,
          specfem::element_coupling::flux_scheme_tag::natural, gravity);
  (void)coupled_faces;
  std::vector<int> elements(self_faces.N);
  for (int i = 0; i < self_faces.N; ++i) {
    elements[i] = self_faces.element_index(i);
  }
  return elements;
}

/** @brief Cowling boundary factor of face @p iface, loaded on the host. */
type_real host_gravity_factor(const Interfaces &interfaces, const int iface) {
  CowlingInterfacePoint point;
  specfem::assembly::load_on_host(
      specfem::point::face_index<dimension>(
          0, iface, 0, 0, 0, 0, 0, specfem::mesh_entity::dim3::type::bottom),
      interfaces, point);
  return point.gravity.gravity_factor;
}

/** @brief Cowling boundary factor of the first @p nfaces faces, loaded on the
 * device. */
std::vector<type_real> device_gravity_factors(const Interfaces &interfaces,
                                              const int nfaces) {
  Kokkos::View<type_real *> factors("gravity_factors", nfaces);
  Kokkos::parallel_for(
      "load_interface_gravity_factors", nfaces, KOKKOS_LAMBDA(const int i) {
        CowlingInterfacePoint point;
        specfem::assembly::load_on_device(
            specfem::point::face_index<dimension>(
                0, i, 0, 0, 0, 0, 0, specfem::mesh_entity::dim3::type::bottom),
            interfaces, point);
        factors(i) = point.gravity.gravity_factor;
      });
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), factors);
  return std::vector<type_real>(host.data(), host.data() + nfaces);
}

} // namespace specfem::assembly::globe_properties_test_impl

using specfem::assembly::globe_properties_test_impl::GlobeProperties;

TEST_P(GlobeProperties, MatchesOracleOnHostAndDevice) {
  using specfem::assembly::globe_properties_test_impl::Medium;
  using specfem::assembly::globe_properties_test_impl::Property;
  const bool anisotropic = GetParam();
  specfem::assembly::globe_properties_test_impl::GlobeFixture fixture(
      anisotropic);
  ASSERT_TRUE(fixture.mesh.globe.has_reference_geometry);
  ASSERT_NE(fixture.assembly.mesh.h_reference_coord.data(),
            fixture.assembly.mesh.h_coord.data());
  specfem::assembly::dim3_impl::read_globe_properties(fixture.mesh,
                                                      fixture.assembly);
  std::ofstream profile;
  if (!anisotropic) {
    if (const char *path = std::getenv("SPECFEM_GLOBE_PROFILE")) {
      profile.open(path);
      ASSERT_TRUE(profile.is_open());
      profile << std::setprecision(17)
              << "radius,rho,vp,vs,prem_rho,prem_vp,prem_vs\n";
    }
  }
  {
    const specfem::globe::ModelEvaluator oracle(
        fixture.mesh.globe.model_config);
    specfem::assembly::globe_properties_test_impl::check_properties<
        Medium::elastic, Property::isotropic>(fixture, oracle, profile);
    specfem::assembly::globe_properties_test_impl::check_properties<
        Medium::acoustic, Property::isotropic>(fixture, oracle, profile);
    if (anisotropic) {
      specfem::assembly::globe_properties_test_impl::check_properties<
          Medium::elastic, Property::anisotropic>(fixture, oracle, profile);
    }
  }
  if (anisotropic) {
    fixture.mesh.globe.model_config.model_name =
        "1D_transversely_isotropic_prem_ACM";
    // Full anisotropy is already Cartesian and needs no spherical cache.
    fixture.assembly.mesh.h_spherical_coord = {};
    ASSERT_NO_THROW(specfem::assembly::dim3_impl::read_globe_properties(
        fixture.mesh, fixture.assembly));
    const specfem::globe::ModelEvaluator oracle(
        fixture.mesh.globe.model_config);
    specfem::assembly::globe_properties_test_impl::check_properties<
        Medium::elastic, Property::anisotropic>(fixture, oracle, profile);
  }
}

INSTANTIATE_TEST_SUITE_P(Globe, GlobeProperties, ::testing::Bool());

TEST(GlobeProperties, RejectsAzimuthalAnisotropy) {
  specfem::globe::ModelEvaluator::ElementProperties values;
  values.gc_prime.assign(125, 0.0);
  values.gs_prime.assign(125, 0.0);
  EXPECT_NO_THROW(
      specfem::assembly::dim3_impl::reject_azimuthal_anisotropy(values, 3));

  values.gc_prime[42] = 1.e-3;
  EXPECT_THROW(
      specfem::assembly::dim3_impl::reject_azimuthal_anisotropy(values, 3),
      std::runtime_error);

  values.gc_prime[42] = 0.0;
  values.gs_prime[124] = -2.e-4;
  try {
    specfem::assembly::dim3_impl::reject_azimuthal_anisotropy(values, 3);
    FAIL() << "non-zero Gs_prime was silently accepted";
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("compute element 3"), std::string::npos);
    EXPECT_NE(message.find("deferred"), std::string::npos);
  }

  // Full anisotropy: Gc'/Gs' are derived from the stored cij, nothing is lost.
  values.is_anisotropic = true;
  EXPECT_NO_THROW(
      specfem::assembly::dim3_impl::reject_azimuthal_anisotropy(values, 3));
}

TEST(GlobePropertyReader, BypassesOracleInitialization) {
  specfem::assembly::globe_properties_test_impl::ReaderAssemblySetup setup;
  auto &globe = setup.mesh.globe;
  globe.model_config.gravity = false;
  // Projection still needs the planet radius. Change only the mean density:
  // the evaluator would reject it as inconsistent with the PREM catalog.
  const auto planet = globe.planet_constants.value();
  globe.planet_constants = specfem::globe::PlanetConstants::from_database(
      planet.planet(), planet.schema_version(),
      { planet.r_planet(), 2.0 * planet.rhoav(), planet.one_minus_f_squared(),
        planet.hours_per_day(), planet.seconds_per_hour(),
        planet.topo_maximum() });

  const auto assembly = setup.construct();
  EXPECT_TRUE(setup.reader->called);
  EXPECT_FALSE(specfem::globe::ModelEvaluator::is_active());
  for (const auto medium : { specfem::element::medium_tag::elastic,
                             specfem::element::medium_tag::acoustic }) {
    EXPECT_EQ(assembly.element_types.get_number_of_elements(
                  medium, specfem::element::gravity_tag::cowling),
              0);
  }
  EXPECT_TRUE(specfem::assembly::globe_properties_test_impl::gravity_is_empty(
      assembly.gravity));
  EXPECT_DOUBLE_EQ(assembly.gravity.minus_g_cmb, 0.0);
  EXPECT_DOUBLE_EQ(assembly.gravity.minus_g_icb, 0.0);
  EXPECT_DOUBLE_EQ(assembly.gravity.rho_top_oc, 0.0);
  EXPECT_DOUBLE_EQ(assembly.gravity.rho_bottom_oc, 0.0);
}

TEST(GlobePropertyReader, GravityRequiresModelConfig) {
  specfem::assembly::globe_properties_test_impl::ReaderAssemblySetup setup;
  setup.mesh.globe.model_config.gravity = true;
  auto &verification = setup.mesh.globe.model_verification;
  verification.codes = { 999, 0, 0, 2, 0 };
  verification.flags.resize(16);
  try {
    setup.construct();
    FAIL() << "Gravity-enabled Globe assembly accepted mismatched model codes";
  } catch (const std::runtime_error &error) {
    EXPECT_TRUE(setup.reader->called);
    EXPECT_NE(std::string(error.what()).find("model verification disagrees"),
              std::string::npos)
        << error.what();
  }
}

TEST(GlobeGravity, RejectsFullGravityDatabase) {
  specfem::assembly::globe_properties_test_impl::ReaderAssemblySetup setup;
  setup.mesh.globe.full_gravity = true;
  for (const bool gravity : { true, false }) {
    SCOPED_TRACE(gravity);
    setup.mesh.globe.model_config.gravity = gravity;
    try {
      setup.construct();
      FAIL() << "Accepted a FULL_GRAVITY database";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find("FULL_GRAVITY"),
                std::string::npos)
          << error.what();
    }
    EXPECT_FALSE(setup.reader->called);
  }
}

TEST(GlobeGravity, RejectsCowlingInCombinedModes) {
  using Simulation = specfem::simulation::type;
  specfem::assembly::globe_properties_test_impl::ReaderAssemblySetup setup;
  setup.mesh.globe.model_config.gravity = true;
  setup.mesh.globe.full_gravity = false;
  for (const auto simulation :
       { Simulation::combined, Simulation::combined_undoatt }) {
    SCOPED_TRACE(::testing::PrintToString(simulation));
    try {
      setup.construct(simulation);
      FAIL() << "Accepted combined simulation with Cowling gravity";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string(error.what()).find("only for forward"),
                std::string::npos)
          << error.what();
    }
    EXPECT_FALSE(setup.reader->called);
  }
}

TEST(GlobeGravity, PrecomputesReferenceTablesAndDeviceData) {
  using specfem::assembly::globe_properties_test_impl::GlobeFixture;
  GlobeFixture fixture(false, specfem::element::gravity_tag::cowling);
  auto &assembly = fixture.assembly;
  auto &globe = fixture.mesh.globe;
  using Medium = specfem::element::medium_tag;
  using Region = specfem::element::region_tag;

  // The buffer field numbers the assembled points used to compare the
  // element-local copies of shared points.
  assembly.fields = { assembly.mesh, assembly.element_types,
                      specfem::simulation::type::combined };
  globe.model_config.gravity = true;
  const specfem::globe::ModelEvaluator evaluator(globe.model_config);
  const auto spline = evaluator.ellipticity_spline();
  const auto knot =
      std::lower_bound(spline.radii.begin(), spline.radii.end(), 800000.0);
  ASSERT_NE(knot, spline.radii.end());
  const double knot_radius = *knot;
  const double ell = spline.values.at(knot - spline.radii.begin());
  const auto &types = assembly.element_types;
  const auto &field = assembly.fields.buffer;
  const auto &coord = assembly.mesh.h_spherical_coord;
  const int nx = assembly.mesh.element_grid.ngllx;
  const int ny = assembly.mesh.element_grid.nglly;
  const int nz = assembly.mesh.element_grid.ngllz;

  // Approach the centre along two axes and straddle the 100 m handoff.
  // Update every element-local copy of each probe before setup.
  const std::array<std::array<double, 3>, 8> positions{
    { { 0, 0, 0 },
      { 25, 0, 0 },
      { 50, 0, 0 },
      { 0, -50, 0 },
      { std::nextafter(type_real(100), type_real(0)), 0, 0 },
      { 100, 0, 0 },
      { knot_radius, 0, 0 },
      { 0, 0, knot_radius } }
  };
  ASSERT_GE(nx * ny, positions.size());
  std::array<int, positions.size()> probes;
  probes.fill(-1);
  const auto &xyz = assembly.mesh.h_coord;
  for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
    if (types.get_region_tag(ispec) != Region::inner_core) {
      continue;
    }
    if (probes[0] < 0) {
      for (int i = 0; i < static_cast<int>(probes.size()); ++i) {
        probes[i] =
            field.get_iglob<false, Medium::elastic>(ispec, 0, i / nx, i % nx);
      }
    }
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const int point =
              field.get_iglob<false, Medium::elastic>(ispec, iz, iy, ix);
          for (std::size_t i = 0; i < probes.size(); ++i) {
            if (point == probes[i]) {
              for (int c = 0; c < 3; ++c) {
                xyz(ispec, iz, iy, ix, c) = positions[i][c];
              }
            }
          }
        }
      }
    }
  }
  ASSERT_GE(probes.front(), 0);
  assembly.mesh.compute_spherical_coordinates();

  const specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>
      gravity(evaluator, globe.planet_constants.value(), true, assembly.mesh,
              types);
  const auto radial = evaluator.gravity_tables();
  ASSERT_EQ(radial.minus_gravity.size(), 70000);
  ASSERT_EQ(radial.minus_deriv_gravity.size(), 70000);
  ASSERT_EQ(radial.density.size(), 70000);
  ASSERT_EQ(radial.minus_rho_g_over_kappa_fluid.size(), 70000);
  const double planet_radius = globe.planet_constants->r_planet();
  const double step = planet_radius * radial.range_max / 70000;
  EXPECT_NEAR(step * 70000,
              planet_radius + globe.planet_constants->topo_maximum(), 1.e-8);
  EXPECT_NEAR(-radial.minus_gravity[std::lround(planet_radius / step) - 1],
              9.81, 0.1);
  for (std::size_t i = 0; i < radial.density.size(); ++i) {
    ASSERT_GT(radial.density[i], 0.0) << i;
    ASSERT_TRUE(std::isfinite(radial.minus_deriv_gravity[i])) << i;
    ASSERT_TRUE(std::isfinite(radial.minus_rho_g_over_kappa_fluid[i])) << i;

    if (i > 0 && (i + 1) * step < 3400000.0) {
      ASSERT_LT(radial.minus_gravity[i], radial.minus_gravity[i - 1]) << i;
    }
  }

  // One value per GLL point of every element of the medium.
  using GravityTag = specfem::element::gravity_tag;
  const auto &solid_container =
      gravity.get_container<Medium::elastic, GravityTag::cowling>();
  const auto &fluid_container =
      gravity.get_container<Medium::acoustic, GravityTag::cowling>();
  const std::size_t ngll = static_cast<std::size_t>(nx) * ny * nz;
  ASSERT_GT(types.get_number_of_elements(Medium::elastic), 0);
  ASSERT_GT(types.get_number_of_elements(Medium::acoustic), 0);
  EXPECT_EQ(solid_container.element_range.size(),
            types.get_number_of_elements(Medium::elastic));
  EXPECT_EQ(fluid_container.element_range.size(),
            types.get_number_of_elements(Medium::acoustic));
  EXPECT_EQ(solid_container.g_over_r.size(),
            ngll * types.get_number_of_elements(Medium::elastic));
  EXPECT_EQ(solid_container.slope_over_r2.size(),
            solid_container.g_over_r.size());
  EXPECT_EQ(fluid_container.factor_over_r.size(),
            ngll * types.get_number_of_elements(Medium::acoustic));

  const specfem::assembly::globe_properties_test_impl::HostGravity host(
      gravity, assembly.mesh, types, field);
  const auto &solid = host.solid;
  const auto &tensor = host.tensor;
  const auto &fluid = host.fluid;
  const double center_diagonal = radial.center_gradient * radial.center_density;
  ASSERT_LT(center_diagonal, 0.0);
  const double rel_tol = 8.0 * std::numeric_limits<type_real>::epsilon();
  constexpr int handoff = 5;
  for (int i = 0; i < handoff; ++i) {
    for (int c = 0; c < 3; ++c) {
      const double expected = center_diagonal * positions[i][c];
      EXPECT_NEAR(solid(probes[i], c), expected, rel_tol * std::abs(expected));
      EXPECT_NEAR(tensor(probes[i], c), center_diagonal,
                  rel_tol * std::abs(center_diagonal));
      EXPECT_NEAR(tensor(probes[i], c + 3), 0.0, 0.0);
    }
  }
  // At 100 m PREM selects its first radial sample (about 91 m).
  const int boundary = probes[handoff];
  const double weight = radial.density.front() * radial.minus_gravity.front();
  EXPECT_NEAR(solid(boundary, 0), weight, rel_tol * std::abs(weight));
  EXPECT_NEAR(solid(boundary, 1), 0.0, 0.0);
  EXPECT_NEAR(solid(boundary, 2), 0.0, 0.0);
  EXPECT_NEAR(tensor(boundary, 1), weight / 100.0,
              rel_tol * std::abs(weight / 100.0));
  // Compare adjacent representable radii: positive jump means less inward.
  const double left = solid(probes[handoff - 1], 0);
  const double jump = solid(boundary, 0) - left;
  RecordProperty("solid_density_gravity_x_jump_100m_N_per_m3",
                 ::testing::PrintToString(jump));
  RecordProperty("solid_density_gravity_x_jump_100m_percent_of_left_magnitude",
                 ::testing::PrintToString(100.0 * jump / std::abs(left)));

  // At a catalog knot no cubic interpolation is needed. P20 is -1/2 on
  // the equator and +1 at the pole, giving these two reference radii.
  const specfem::assembly::gravity_impl::RadialProfile lookup{ radial,
                                                               planet_radius,
                                                               &spline };
  const std::array<double, 2> corrected{
    knot_radius / (1.0 + ell / 3.0), knot_radius / (1.0 - 2.0 * ell / 3.0)
  };
  ASSERT_LT(std::lround(corrected[0] / step), std::lround(knot_radius / step));
  ASSERT_GT(std::lround(corrected[1] / step), std::lround(knot_radius / step));
  for (int i = 0; i < 2; ++i) {
    const int sample = std::lround(corrected[i] / step) - 1;
    EXPECT_NEAR(lookup.spherical_radius(knot_radius, i), corrected[i],
                rel_tol * corrected[i]);
    EXPECT_EQ(lookup.table_sample(knot_radius, i), sample);
    const double expected =
        radial.density.at(sample) * radial.minus_gravity.at(sample);
    for (int c = 0; c < 3; ++c) {
      EXPECT_NEAR(solid(probes[handoff + 1 + i], c),
                  c == 2 * i ? expected : 0.0, rel_tol * std::abs(expected));
    }
  }
  for (std::size_t point = 0; point < fluid.extent(0); ++point) {
    const double norm =
        std::hypot(fluid(point, 0), fluid(point, 1), fluid(point, 2));
    ASSERT_GT(norm, 0.0) << point;
  }

  if (const char *path = std::getenv("SPECFEM_GLOBE_GRAVITY_PROFILE")) {
    std::ofstream profile(path);
    ASSERT_TRUE(profile.is_open());
    profile << std::setprecision(17)
            << "r_m,minus_g,minus_dg,density,minus_rho_g_over_kappa\n";
    for (std::size_t i = 0; i < radial.density.size(); ++i) {
      profile << (i + 1) * step << ',' << radial.minus_gravity[i] << ','
              << radial.minus_deriv_gravity[i] << ',' << radial.density[i]
              << ',' << radial.minus_rho_g_over_kappa_fluid[i] << '\n';
    }

    std::ofstream points(std::string(path) + ".points.csv");
    ASSERT_TRUE(points.is_open());
    points << std::setprecision(17)
           << "region,r,theta,phi,gx,gy,gz,hxx,hyy,hzz,hxy,hxz,hyz\n";
    std::array<int, 3> count{};
    std::vector<bool> solid_sampled(solid.extent(0));
    std::vector<bool> fluid_sampled(fluid.extent(0));
    for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
      const int region =
          specfem::globe::to_region_code(types.get_region_tag(ispec));
      if (region < 1 || region > 3 || count[region - 1] >= 60) {
        continue;
      }
      const int iz = ispec % nz;
      const int iy = ispec % ny;
      const int ix = ispec % nx;
      const double radius = coord(ispec, iz, iy, ix, 0);
      const bool acoustic = types.get_medium_tag(ispec) == Medium::acoustic;
      const int point =
          acoustic ? field.get_iglob<false, Medium::acoustic>(ispec, iz, iy, ix)
                   : field.get_iglob<false, Medium::elastic>(ispec, iz, iy, ix);
      auto &sampled = acoustic ? fluid_sampled : solid_sampled;
      if (radius < 100.0 || sampled[point]) {
        continue;
      }
      sampled[point] = true;
      ++count[region - 1];
      points << region << ',' << radius << ',' << coord(ispec, iz, iy, ix, 1)
             << ',' << coord(ispec, iz, iy, ix, 2);
      if (acoustic) {
        for (int c = 0; c < 3; ++c) {
          points << ',' << fluid(point, c);
        }
        points << ",0,0,0,0,0,0\n";
      } else {
        for (int c = 0; c < 3; ++c) {
          points << ',' << solid(point, c);
        }
        for (int c = 0; c < 6; ++c) {
          points << ',' << tensor(point, c);
        }
        points << '\n';
      }
    }
    for (int sampled : count) {
      EXPECT_GE(sampled, 30);
    }
    EXPECT_GE(count[0] + count[1] + count[2], 100);
  }
}

// Checks every solid vector and tensor component at oblique points against
// Globe's theta/phi expressions (prepare_gravity.f90), which are written
// independently of the nn^T form used in setup. Ellipticity is disabled so the
// expected table sample follows directly from the Cartesian radius.
TEST(GlobeGravity, SolidTensorAndFluidVectorMatchGlobeAtObliquePoints) {
  using specfem::assembly::globe_properties_test_impl::GlobeFixture;
  GlobeFixture fixture(false, specfem::element::gravity_tag::cowling);
  auto &assembly = fixture.assembly;
  auto &globe = fixture.mesh.globe;
  using Medium = specfem::element::medium_tag;

  using Region = specfem::element::region_tag;

  assembly.fields = { assembly.mesh, assembly.element_types,
                      specfem::simulation::type::forward };
  globe.model_config.gravity = true;
  const specfem::globe::ModelEvaluator evaluator(globe.model_config);
  const specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>
      gravity(evaluator, globe.planet_constants.value(), false, assembly.mesh,
              assembly.element_types);

  const auto radial = evaluator.gravity_tables();
  const specfem::assembly::globe_properties_test_impl::HostGravity host(
      gravity, assembly.mesh, assembly.element_types, assembly.fields.buffer);
  const auto &solid = host.solid;
  const auto &tensor = host.tensor;
  const auto &fluid = host.fluid;
  const auto &types = assembly.element_types;
  const auto &field = assembly.fields.buffer;
  const auto &xyz = assembly.mesh.h_coord;
  const int nx = assembly.mesh.element_grid.ngllx;
  const int ny = assembly.mesh.element_grid.nglly;
  const int nz = assembly.mesh.element_grid.ngllz;
  const int table_size = static_cast<int>(radial.density.size());
  const double planet_radius = globe.planet_constants->r_planet();
  const double rel_tol = 8.0 * std::numeric_limits<type_real>::epsilon();

  constexpr int max_samples = 20;
  int crust_mantle = 0;
  int inner_core = 0;
  int outer_core = 0;
  std::vector<bool> solid_checked(solid.extent(0));
  std::vector<bool> fluid_checked(fluid.extent(0));
  for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
    const auto region = types.get_region_tag(ispec);
    const bool acoustic = region == Region::outer_core;
    auto &checked = acoustic ? fluid_checked : solid_checked;
    int &count =
        acoustic ? outer_core
                 : (region == Region::inner_core ? inner_core : crust_mantle);
    if (count >= max_samples) {
      continue;
    }
    for (int iz = 0; iz < nz && count < max_samples; ++iz) {
      for (int iy = 0; iy < ny && count < max_samples; ++iy) {
        for (int ix = 0; ix < nx && count < max_samples; ++ix) {
          const int point =
              acoustic
                  ? field.get_iglob<false, Medium::acoustic>(ispec, iz, iy, ix)
                  : field.get_iglob<false, Medium::elastic>(ispec, iz, iy, ix);
          const double x = xyz(ispec, iz, iy, ix, 0);
          const double y = xyz(ispec, iz, iy, ix, 1);
          const double z = xyz(ispec, iz, iy, ix, 2);
          const double radius = std::hypot(x, y, z);
          // Require every Cartesian direction component to be sizeable, so
          // each off-diagonal entry and the slope term are exercised.
          if (checked[point] || radius < 1000.0 ||
              std::min({ std::abs(x), std::abs(y), std::abs(z) }) <
                  0.2 * radius) {
            continue;
          }
          checked[point] = true;
          ++count;

          const int sample =
              std::clamp(
                  static_cast<int>(std::lround(radius / planet_radius /
                                               radial.range_max * table_size)),
                  1, table_size) -
              1;
          if (acoustic) {
            const double factor = radial.minus_rho_g_over_kappa_fluid[sample];
            ASSERT_LT(factor, 0.0);
            for (int c = 0; c < 3; ++c) {
              const double expected =
                  factor * xyz(ispec, iz, iy, ix, c) / radius;
              EXPECT_NEAR(fluid(point, c), expected,
                          rel_tol * std::abs(expected))
                  << "outer-core point " << point << ", component " << c;
            }
            continue;
          }
          const double rho = radial.density[sample];
          const double minus_g = radial.minus_gravity[sample];
          const double minus_dg = radial.minus_deriv_gravity[sample];
          ASSERT_LT(minus_g, 0.0);

          const double theta = std::acos(z / radius);
          const double phi = std::atan2(y, x);
          const double ct = std::cos(theta);
          const double st = std::sin(theta);
          const double cp = std::cos(phi);
          const double sp = std::sin(phi);
          const double g_over_r = minus_g / radius;
          const double dg_plus = minus_dg - g_over_r;
          const std::array<double, 3> vector{ minus_g * st * cp * rho,
                                              minus_g * st * sp * rho,
                                              minus_g * ct * rho };
          const std::array<double, 6> h{
            (g_over_r * (cp * cp * ct * ct + sp * sp) +
             cp * cp * minus_dg * st * st) *
                rho,
            (g_over_r * (cp * cp + ct * ct * sp * sp) +
             minus_dg * sp * sp * st * st) *
                rho,
            (ct * ct * minus_dg + g_over_r * st * st) * rho,
            (cp * dg_plus * sp * st * st) * rho,
            (cp * ct * dg_plus * st) * rho,
            (ct * dg_plus * sp * st) * rho
          };

          const double vector_scale = rho * std::abs(minus_g);
          const double tensor_scale =
              rho * std::max(std::abs(g_over_r), std::abs(minus_dg));
          for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(solid(point, c), vector[c], rel_tol * vector_scale)
                << "point " << point << " component " << c;
          }
          for (int c = 0; c < 6; ++c) {
            EXPECT_NEAR(tensor(point, c), h[c], rel_tol * tensor_scale)
                << "point " << point << " component " << c;
          }
        }
      }
    }
  }
  EXPECT_EQ(crust_mantle, max_samples);
  EXPECT_EQ(inner_core, max_samples);
  EXPECT_EQ(outer_core, max_samples);
}

// The device loader (scalar and SIMD) must rebuild the same values as the
// host loader at one GLL point of every element. The comparison allows a few
// ulps because the compiler may contract the scalar and SIMD products
// differently.
TEST(GlobeGravity, DeviceLoadMatchesHostForScalarAndSimd) {
  using specfem::assembly::globe_properties_test_impl::GlobeFixture;
  using specfem::assembly::globe_properties_test_impl::gravity_components;
  using specfem::assembly::globe_properties_test_impl::Index;
  using Medium = specfem::element::medium_tag;
  using GravityTag = specfem::element::gravity_tag;
  constexpr auto dim = specfem::element::dimension_tag::dim3;
  GlobeFixture fixture(false, GravityTag::cowling);
  auto &assembly = fixture.assembly;
  auto &globe = fixture.mesh.globe;

  globe.model_config.gravity = true;
  const specfem::globe::ModelEvaluator evaluator(globe.model_config);
  const specfem::assembly::Gravity<dim> gravity(
      evaluator, globe.planet_constants.value(), false, assembly.mesh,
      assembly.element_types);
  const auto mesh = assembly.mesh;
  const int iz = 1, iy = 2, ix = 3;

  const auto check = [&]<Medium MediumTag, int NComp>() {
    using ScalarTags = specfem::tags::Tags<dim, MediumTag, false>;
    using SimdTags = specfem::tags::Tags<dim, MediumTag, true>;
    using ScalarPoint =
        specfem::point::gravity<ScalarTags, GravityTag::cowling>;
    using SimdPoint = specfem::point::gravity<SimdTags, GravityTag::cowling>;
    using simd = specfem::datatype::simd<type_real, true>;
    constexpr int width = simd::size();
    const auto range = assembly.element_types.get_elements_on_host(MediumTag);
    const int n = range.size();
    ASSERT_GT(n, width);
    const int begin = range.begin_index();

    Kokkos::View<type_real **, Kokkos::LayoutRight> d_scalar("scalar", n,
                                                             NComp);
    Kokkos::View<type_real ***, Kokkos::LayoutRight> d_simd("simd", n, width,
                                                            NComp);
    Kokkos::parallel_for(
        "load_gravity_on_device", n, KOKKOS_LAMBDA(const int i) {
          ScalarPoint point;
          specfem::assembly::load_on_device(
              specfem::point::index<dim, false>(begin + i, iz, iy, ix), mesh,
              gravity, point);
          type_real values[NComp];
          gravity_components<MediumTag>(point, values, 0);
          for (int c = 0; c < NComp; ++c)
            d_scalar(i, c) = values[c];

          const int lanes = (n - i < width) ? (n - i) : width;
          SimdPoint simd_point;
          specfem::assembly::load_on_device(
              specfem::point::index<dim, true>(begin + i, lanes, iz, iy, ix),
              mesh, gravity, simd_point);
          for (int lane = 0; lane < lanes; ++lane) {
            gravity_components<MediumTag>(simd_point, values, lane);
            for (int c = 0; c < NComp; ++c)
              d_simd(i, lane, c) = values[c];
          }
        });
    const auto h_scalar =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_scalar);
    const auto h_simd =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_simd);

    double norm = 0.0;
    for (int i = 0; i < n; ++i) {
      ScalarPoint point;
      specfem::assembly::load_on_host(Index(begin + i, iz, iy, ix),
                                      assembly.mesh, gravity, point);
      type_real expected[NComp];
      gravity_components<MediumTag>(point, expected, 0);
      // The vector (first three) and tensor components differ in scale.
      double tolerance[NComp];
      for (int first = 0; first < NComp; first += (first == 0 ? 3 : 9)) {
        const int last = first == 0 ? 3 : NComp;
        double scale = 0.0;
        for (int c = first; c < last; ++c)
          scale = std::max(scale, std::abs(double(expected[c])));
        for (int c = first; c < last; ++c)
          tolerance[c] =
              8.0 * std::numeric_limits<type_real>::epsilon() * scale;
      }
      for (int c = 0; c < NComp; ++c) {
        norm += std::abs(expected[c]);
        ASSERT_NEAR(h_scalar(i, c), expected[c], tolerance[c]) << i << " " << c;
      }
      // Lane l of the pack starting at element i is element i + l.
      for (int lane = 0; lane < width && i - lane >= 0; ++lane) {
        if (n - (i - lane) < lane + 1)
          continue;
        for (int c = 0; c < NComp; ++c) {
          ASSERT_NEAR(h_simd(i - lane, lane, c), expected[c], tolerance[c])
              << i << " lane " << lane << " component " << c;
        }
      }
    }
    EXPECT_GT(norm, 0.0);
  };
  check.template operator()<Medium::elastic, 12>();
  check.template operator()<Medium::acoustic, 3>();
}

TEST(GlobeGravity, AssemblyReleasesSphericalCache) {
  using specfem::assembly::globe_properties_test_impl::Assembly;
  constexpr auto dim = Assembly::dimension_tag;
  auto mesh = specfem::io::read_globe_mesh(
      "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
      "proc000000_specfempp_database.bin",
      specfem::attenuation::Setup{});
  mesh.globe.model_config.gravity = true;
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  std::vector<std::shared_ptr<specfem::sources::source<dim>>> sources;
  const Assembly assembly(mesh, quadrature, sources, {}, {}, 0.0, 0.1, 1, 1, 1,
                          specfem::simulation::type::forward, false, nullptr);
  EXPECT_EQ(assembly.mesh.h_spherical_coord.data(), nullptr);

  EXPECT_FALSE(specfem::assembly::globe_properties_test_impl::gravity_is_empty(
      assembly.gravity));

  // Every elastic and acoustic element carries the Cowling tag.
  using Medium = specfem::element::medium_tag;
  using GravityTag = specfem::element::gravity_tag;
  const auto &types = assembly.element_types;
  for (const auto medium : { Medium::elastic, Medium::acoustic }) {
    SCOPED_TRACE(specfem::element::to_string(medium));
    const auto all = types.get_elements_on_host(medium);
    ASSERT_GT(all.size(), 0);
    const auto cowling =
        types.get_elements_on_host(medium, GravityTag::cowling);
    EXPECT_EQ(cowling.begin_index(), all.begin_index());
    EXPECT_EQ(cowling.end_index(), all.end_index());
    EXPECT_EQ(types.get_number_of_elements(medium, GravityTag::none), 0);
    for (int ispec = all.begin_index(); ispec < all.end_index(); ++ispec) {
      ASSERT_EQ(types.get_gravity_tag(ispec), GravityTag::cowling) << ispec;
    }
  }
  // The full element combinations select the same elements: every elastic
  // element is found under the Cowling tag and none without it.
  int with_gravity = 0;
  int without_gravity = 0;
  for (const auto property : { specfem::element::property_tag::isotropic,
                               specfem::element::property_tag::anisotropic }) {
    for (const auto attenuation :
         { specfem::element::attenuation_tag::none,
           specfem::element::attenuation_tag::constant_isotropic }) {
      for (const auto boundary : { specfem::element::boundary_tag::none,
                                   specfem::element::boundary_tag::stacey }) {
        for (const auto mpi : { specfem::element::mpi_tag::inner,
                                specfem::element::mpi_tag::outer }) {
          with_gravity += types.get_number_of_elements(
              Medium::elastic, property, attenuation, boundary, mpi,
              GravityTag::cowling);
          without_gravity += types.get_number_of_elements(
              Medium::elastic, property, attenuation, boundary, mpi,
              GravityTag::none);
        }
      }
    }
  }
  EXPECT_EQ(with_gravity, types.get_number_of_elements(Medium::elastic));
  EXPECT_EQ(without_gravity, 0);

  // Media without gravity terms keep the default tag.
  for (int ispec = 0; ispec < types.nspec; ++ispec) {
    const auto medium = types.get_medium_tag(ispec);
    if (medium != Medium::elastic && medium != Medium::acoustic) {
      ASSERT_EQ(types.get_gravity_tag(ispec), GravityTag::none) << ispec;
    }
  }

  // The full element ranges split by gravity: all Cowling, none left over.
  int full_cowling = 0;
  specfem::tag_dispatch::for_each(
      DIMENSION_SET(dim3) * MEDIUM_SET(elastic, acoustic) *
          PROPERTY_SET(isotropic, anisotropic) *
          ATTENUATION_SET(none, constant_isotropic) *
          BOUNDARY_SET(none, stacey, acoustic_free_surface,
                       composite_stacey_dirichlet) *
          MPI_SET(inner, outer),
      [&]<typename TagsType>() {
        const auto with_cowling = types.get_elements_on_host(
            TagsType::medium_tag, TagsType::property_tag,
            TagsType::attenuation_tag, TagsType::boundary_tag,
            TagsType::mpi_tag, GravityTag::cowling);
        const auto with_none = types.get_elements_on_host(
            TagsType::medium_tag, TagsType::property_tag,
            TagsType::attenuation_tag, TagsType::boundary_tag,
            TagsType::mpi_tag, GravityTag::none);
        EXPECT_EQ(with_none.size(), 0);
        full_cowling += with_cowling.size();
      });
  EXPECT_EQ(
      full_cowling,
      types.get_number_of_elements(Medium::elastic, GravityTag::cowling) +
          types.get_number_of_elements(Medium::acoustic, GravityTag::cowling));

  // PREM at the CMB (3480 km) and ICB (1221.5 km): inward acceleration
  // in m/s^2 and density on the fluid side in kg/m^3.
  EXPECT_NEAR(assembly.gravity.minus_g_cmb, -10.682, 0.02);
  EXPECT_NEAR(assembly.gravity.minus_g_icb, -4.400, 0.02);
  EXPECT_NEAR(assembly.gravity.rho_top_oc, 9903.49, 1.0);
  EXPECT_NEAR(assembly.gravity.rho_bottom_oc, 12166.34, 1.0);
}

TEST(GlobeGravity, SolidBoundaryFactorFollowsGlobeSigns) {
  using specfem::assembly::globe_properties_test_impl::Gravity;
  using specfem::assembly::globe_properties_test_impl::Region;
  Gravity gravity;
  gravity.minus_g_cmb = -10.0;
  gravity.minus_g_icb = -4.0;
  gravity.rho_top_oc = 9900.0;
  gravity.rho_bottom_oc = 12100.0;
  EXPECT_EQ(gravity.solid_boundary_factor(Region::crust_mantle),
            gravity.rho_top_oc * gravity.minus_g_cmb);
  EXPECT_EQ(gravity.solid_boundary_factor(Region::inner_core),
            -gravity.rho_bottom_oc * gravity.minus_g_icb);
  EXPECT_THROW(gravity.solid_boundary_factor(Region::outer_core),
               std::runtime_error);
}

TEST(GlobeGravity, CowlingFacesCarryBoundaryFactorsOnHostAndDevice) {
  namespace test = specfem::assembly::globe_properties_test_impl;
  constexpr auto dim = test::Assembly::dimension_tag;
  auto mesh = specfem::io::read_globe_mesh(
      "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
      "proc000000_specfempp_database.bin",
      specfem::attenuation::Setup{});
  mesh.globe.model_config.gravity = true;
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  std::vector<std::shared_ptr<specfem::sources::source<dim>>> sources;
  const test::Assembly assembly(mesh, quadrature, sources, {}, {}, 0.0, 0.1, 1,
                                1, 1, specfem::simulation::type::forward, false,
                                nullptr);

  // Every fluid-solid face is grouped under the Cowling tag of its self
  // element, on both the solid and the fluid sides.
  constexpr auto fluid_side =
      specfem::element_coupling::interface_tag::acoustic_elastic;
  EXPECT_TRUE(
      test::interface_elements(assembly, test::GravityTag::none).empty());
  EXPECT_TRUE(
      test::interface_elements(assembly, test::GravityTag::none, fluid_side)
          .empty());
  const auto elements =
      test::interface_elements(assembly, test::GravityTag::cowling);
  const auto fluid_elements =
      test::interface_elements(assembly, test::GravityTag::cowling, fluid_side);
  const int nfaces = static_cast<int>(elements.size());
  ASSERT_GT(nfaces, 0);
  EXPECT_EQ(static_cast<int>(fluid_elements.size()), nfaces);
  const auto device_factors =
      test::device_gravity_factors(assembly.conforming_interfaces, nfaces);

  int cmb_faces = 0;
  int icb_faces = 0;
  for (int i = 0; i < nfaces; ++i) {
    const auto region = assembly.element_types.get_region_tag(elements[i]);
    ASSERT_NE(region, test::Region::outer_core);
    (region == test::Region::crust_mantle ? cmb_faces : icb_faces) += 1;
    const type_real factor =
        test::host_gravity_factor(assembly.conforming_interfaces, i);
    EXPECT_NE(factor, 0.0);
    EXPECT_EQ(factor, assembly.gravity.solid_boundary_factor(region));
    EXPECT_EQ(device_factors[i], factor);
  }
  EXPECT_GT(cmb_faces, 0);
  EXPECT_GT(icb_faces, 0);
}

TEST(GlobeGravity, FacesWithoutGravityTagAreNotCowlingFaces) {
  namespace test = specfem::assembly::globe_properties_test_impl;
  test::ReaderAssemblySetup setup;
  setup.mesh.globe.model_config.gravity = false;
  const auto assembly = setup.construct();

  // The elements carry gravity_tag::none, so no face is grouped under the
  // Cowling tag and none carries a boundary factor.
  constexpr auto fluid_side =
      specfem::element_coupling::interface_tag::acoustic_elastic;
  EXPECT_TRUE(
      test::interface_elements(assembly, test::GravityTag::cowling).empty());
  EXPECT_TRUE(
      test::interface_elements(assembly, test::GravityTag::cowling, fluid_side)
          .empty());
  EXPECT_FALSE(
      test::interface_elements(assembly, test::GravityTag::none).empty());
  EXPECT_FALSE(
      test::interface_elements(assembly, test::GravityTag::none, fluid_side)
          .empty());
}

TEST(GlobeGravity, RejectsDensityJumpInsideOuterCore) {
  specfem::globe::ModelEvaluator::GravityTables tables;
  // One sample per kilometre, with both boundaries exactly on sample points.
  constexpr double planet_radius = 12000.0;
  tables.range_max = 1.0;
  tables.density_r_icb = 3000.0;
  tables.density_r_cmb = 10000.0;
  tables.density = { 13000, 13000, 13000, 12100, 12099, 12098,
                     12097, 12096, 12095, 5500,  5500,  5500 };
  const auto validate = [&] {
    specfem::assembly::gravity_impl::check_smooth_fluid_density(tables,
                                                                planet_radius);
  };
  EXPECT_NO_THROW(validate());
  for (const int i : { 3, 8 }) {
    tables.density[i] -= 1000;
    EXPECT_THROW(validate(), std::runtime_error);
    tables.density[i] += 1000;
  }

  // Without valid outer-core radii the check must not pass silently.
  tables.density_r_icb = 0.0;
  EXPECT_THROW(validate(), std::runtime_error);
}

// Earth's density table is always PREM, whose core boundaries differ from
// the radii of other reference models. Its own ICB and CMB jumps must not be
// read as jumps inside the fluid.
TEST(GlobeGravity, AcceptsPremDensityForOtherEarthReferenceModels) {
  for (const std::string model :
       { "1d_isotropic_prem", "1d_ref", "1d_iasp91", "1d_1066a" }) {
    specfem::globe::ModelConfig config;
    config.model_name = model;
    config.planet_type = 1; // IPLANET_EARTH
    config.nchunks = 6;
    config.nex_xi = 64;
    config.nex_eta = 64;
    config.gravity = true;
    const specfem::globe::ModelEvaluator evaluator(config);
    const auto tables = evaluator.gravity_tables();
    EXPECT_DOUBLE_EQ(tables.density_r_icb, 1221500.0) << model;
    EXPECT_DOUBLE_EQ(tables.density_r_cmb, 3480000.0) << model;
    EXPECT_NO_THROW(specfem::assembly::gravity_impl::check_smooth_fluid_density(
        tables, 6371000.0))
        << model;
  }
}

TEST(GlobeGravity, CartesianAssemblyLeavesGravityEmpty) {
  using specfem::assembly::globe_properties_test_impl::Assembly;
  constexpr auto dim = Assembly::dimension_tag;
  const auto mesh = specfem::io::read_3d_mesh(
      "data/dim3/EightNodeElastic/database.bin", specfem::attenuation::Setup{});
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  std::vector<std::shared_ptr<specfem::sources::source<dim>>> sources;
  const Assembly assembly(mesh, quadrature, sources, {}, {}, 0.0, 0.1, 1, 1, 1,
                          specfem::simulation::type::forward, false, nullptr);

  using GravityTag = specfem::element::gravity_tag;
  const auto &types = assembly.element_types;
  for (int ispec = 0; ispec < types.nspec; ++ispec) {
    ASSERT_EQ(types.get_gravity_tag(ispec), GravityTag::none) << ispec;
  }
  EXPECT_EQ(types.get_number_of_elements(specfem::element::medium_tag::elastic,
                                         GravityTag::cowling),
            0);
  EXPECT_EQ(
      types.get_number_of_elements(specfem::element::medium_tag::elastic,
                                   GravityTag::none),
      types.get_number_of_elements(specfem::element::medium_tag::elastic));
  EXPECT_TRUE(specfem::assembly::globe_properties_test_impl::gravity_is_empty(
      assembly.gravity));
}
