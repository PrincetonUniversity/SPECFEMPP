#include "specfem/assembly.hpp"
#include "specfem/enums.hpp"
#include "specfem/io.hpp"
#include "specfem/io/mesh/impl/fortran/dim3/read_materials.hpp"
#include "specfem/medium_container.hpp"
#include "specfem/mesh.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/units.hpp"
#include "specfem/utilities/band.hpp"

#include "globe_attenuation_reference.h"
#include "reference_fit.hpp"
#include <Kokkos_Core.hpp>
#include <boost/filesystem.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace cartesian_attenuation_setup_test_impl {

constexpr auto dimension = specfem::element::dimension_tag::dim3;
using Medium = specfem::element::medium_tag;
using Property = specfem::element::property_tag;
using AttenuationTag = specfem::element::attenuation_tag;
using Assembly = specfem::assembly::assembly<dimension>;

constexpr type_real rho = 2300.0;
constexpr type_real vp = 2800.0;
constexpr type_real vs = 1500.0;
constexpr type_real Qkappa = 500.0;
constexpr type_real Qmu = 80.0;

/** @brief Stiffnesses of the material assigned to every element. */
specfem::io::mesh::impl::fortran::dim3_impl::stiffness_array stiffnesses() {
  return specfem::io::mesh::impl::fortran::dim3_impl::model_aniso(1, rho, vp,
                                                                  vs);
}

/**
 * @brief A small Cartesian mesh whose elements all share one anisotropic
 *        elastic material.
 *
 * @param attenuating Enable attenuation and give the material Qkappa/Qmu;
 * otherwise attenuation is disabled and the material is elastic
 */
specfem::mesh::cartesian3d_mesh make_mesh(const bool attenuating) {
  using specfem::units::unit_symbols::Hz;
  const specfem::attenuation::Setup setup{
    attenuating, 1.0 * Hz,
    specfem::utilities::Band<specfem::units::Hertz>(0.1 * Hz, 10.0 * Hz)
  };
  auto mesh = specfem::io::read_3d_mesh(
      "data/dim3/EightNodeElastic/database.bin", setup);

  const auto c = stiffnesses();
  const auto attenuation_tag =
      attenuating ? AttenuationTag::constant_isotropic : AttenuationTag::none;
  specfem::mesh::materials<dimension> materials;
  int index = 0;
  if (attenuating) {
    index = materials.add_material(
        specfem::medium_container::material<dimension, Medium::elastic,
                                            Property::anisotropic,
                                            AttenuationTag::constant_isotropic>(
            rho, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9],
            c[10], c[11], c[12], c[13], c[14], c[15], c[16], c[17], c[18],
            c[19], c[20], Qkappa, Qmu));
  } else {
    index = materials.add_material(specfem::medium_container::material<
                                   dimension, Medium::elastic,
                                   Property::anisotropic, AttenuationTag::none>(
        rho, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10],
        c[11], c[12], c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20]));
  }
  materials.nspec = mesh.nspec;
  materials.material_index_mapping.assign(
      mesh.nspec,
      { Medium::elastic, Property::anisotropic, attenuation_tag, index, 0 });
  mesh.materials = materials;
  for (int ispec = 0; ispec < mesh.nspec; ++ispec) {
    auto &tags = mesh.tags.tags_container(ispec);
    tags.medium_tag = Medium::elastic;
    tags.property_tag = Property::anisotropic;
    tags.attenuation_tag = attenuation_tag;
  }
  return mesh;
}

/** @brief Assemble @p mesh without sources or receivers. */
std::unique_ptr<Assembly>
make_assembly(const specfem::mesh::cartesian3d_mesh &mesh,
              const std::shared_ptr<specfem::io::reader> &property_reader) {
  std::vector<std::shared_ptr<specfem::sources::source<dimension>>> sources;
  const std::vector<std::shared_ptr<specfem::receivers::receiver<dimension>>>
      receivers;
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  return std::make_unique<Assembly>(
      mesh, quadrature, sources, receivers,
      std::vector<specfem::enums::wavefield>{
          specfem::enums::wavefield::displacement },
      0.0, 1.0e-3, 10, 10, 1, specfem::simulation::type::forward, false,
      property_reader);
}

/** @brief Host views of an anisotropic property container, c11 ... c66. */
template <typename Container> auto stiffness_views(const Container &container) {
  std::vector<std::decay_t<decltype(container.h_c11)>> views;
  container.for_each_host_view([&](const auto view, const std::string &name) {
    if (name != "rho")
      views.push_back(view);
  });
  return views;
}

/**
 * @brief Expected unrelaxed state of the Cartesian material.
 *
 * Shear: globe's Cartesian (north-pole) shift of cij for the fitted Q.
 * Bulk: the Voigt bulk modulus of the reference tensor scaled by the Qkappa
 * multiplier, added to the normal-stress block.
 */
struct Expected {
  double cij[21];
  double mu_unrelaxed;
  double rates[specfem::constants::N_SLS];
  double kappa_scale;
  double kappa_rates[specfem::constants::N_SLS];

  Expected(const Assembly &assembly, const double qmu, const double qkappa) {
    constexpr int n = specfem::constants::N_SLS;
    const auto c = stiffnesses();
    double original[21];
    for (int k = 0; k < 21; ++k)
      original[k] = c[k];
    // At the north pole the globe's radial frame is the Cartesian frame.
    const auto shear = specfem::assembly::attenuation_test_impl::reference_fit(
        qmu, assembly.attenuation.band.min.raw(),
        assembly.attenuation.band.max.raw(), assembly.attenuation.fc.raw(),
        assembly.attenuation.f0.raw());
    for (int j = 0; j < n; ++j)
      rates[j] = shear.rates[j];
    globe_evaluator_attenuate_cij(0., 0., shear.relaxed_scale, shear.ratio,
                                  original, cij, &mu_unrelaxed, rates);

    const auto bulk = specfem::attenuation::fit_quality_factor<n>(
        qkappa, assembly.attenuation.tau_sigma, assembly.attenuation.band,
        assembly.attenuation.fc.raw(), assembly.attenuation.f0.raw());
    kappa_scale = static_cast<type_real>(bulk.scales.unrelaxed());
    // c11, c22, c33 and c12, c13, c23 in packed Voigt order.
    const double kappa = (c[0] + c[6] + c[11] + 2 * (c[1] + c[2] + c[7])) / 9;
    for (const int k : { 0, 6, 11, 1, 2, 7 })
      cij[k] += kappa * (kappa_scale - 1);
    // kappa_R (tau_e / tau_s - 1) / L / tau_s, kappa_R = kappa_U / ratio.
    for (int j = 0; j < n; ++j) {
      const double sigma = assembly.attenuation.tau_sigma(j);
      kappa_rates[j] = kappa * kappa_scale / bulk.scales.ratio *
                       (bulk.tau_eps(j) / sigma - 1) / n / sigma;
    }
  }
};

constexpr double tolerance = std::is_same_v<type_real, double> ? 1.e-10 : 2.e-6;
constexpr double rate_tolerance =
    std::is_same_v<type_real, double> ? 1.e-10 : 2.e-3;
// ASCII stores 10 significant digits; recompute re-fits the read Q.
constexpr double io_tolerance =
    std::is_same_v<type_real, double> ? 1.e-8 : 2.e-6;
constexpr double io_rate_tolerance =
    std::is_same_v<type_real, double> ? 1.e-6 : 2.e-3;

} // namespace cartesian_attenuation_setup_test_impl

TEST(CartesianAnisotropicAttenuationSetup, MaterialsAreShiftedOnAssembly) {
  namespace test = cartesian_attenuation_setup_test_impl;
  const auto mesh = test::make_mesh(true);
  const auto assembly = test::make_assembly(mesh, nullptr);
  const auto &props =
      assembly->properties
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  const auto &att =
      assembly->attenuation
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  ASSERT_EQ(att.element_range.size(), mesh.nspec);
  ASSERT_EQ(props.element_range.size(), mesh.nspec);

  const test::Expected expected(*assembly, test::Qmu, test::Qkappa);
  const auto views = test::stiffness_views(props);
  ASSERT_EQ(views.size(), 21);

  // The shifted properties must also have reached the device.
  std::vector<std::decay_t<decltype(props.h_c11)>> device_copies;
  props.for_each_device_view([&](const auto view, const std::string &name) {
    if (name == "rho")
      return;
    auto copy = specfem::datatype::create_mirror_view(view);
    specfem::datatype::deep_copy(copy, view);
    device_copies.push_back(copy);
  });
  ASSERT_EQ(device_copies.size(), 21);

  const auto &grid = assembly->mesh.element_grid;
  for (int i = 0; i < mesh.nspec; ++i)
    for (int z = 0; z < grid.ngllz; ++z)
      for (int y = 0; y < grid.nglly; ++y)
        for (int x = 0; x < grid.ngllx; ++x) {
          for (int k = 0; k < 21; ++k) {
            EXPECT_NEAR(views[k](i, z, y, x), expected.cij[k],
                        test::tolerance * expected.cij[0])
                << "component " << k;
            EXPECT_NEAR(device_copies[k](i, z, y, x), views[k](i, z, y, x), 0.)
                << "component " << k;
          }
          EXPECT_NEAR(props.h_rho(i, z, y, x), test::rho, 0.);
          EXPECT_NEAR(att.h_Qkappa(i, z, y, x), test::Qkappa, 0.);
          EXPECT_NEAR(att.h_Qmu(i, z, y, x), test::Qmu, 0.);
          EXPECT_NEAR(att.h_kappa_scale(i, z, y, x), expected.kappa_scale, 0.);
          for (int j = 0; j < specfem::constants::N_SLS; ++j) {
            EXPECT_NEAR(att.h_mu_relaxation_rate(i, z, y, x, j),
                        expected.rates[j],
                        test::rate_tolerance * std::abs(expected.rates[j]));
            EXPECT_NEAR(att.h_kappa_relaxation_rate(i, z, y, x, j),
                        expected.kappa_rates[j],
                        test::rate_tolerance *
                            std::abs(expected.kappa_rates[j]));
          }
        }
}

TEST(CartesianAnisotropicAttenuationSetup, DisabledAttenuationKeepsMaterials) {
  namespace test = cartesian_attenuation_setup_test_impl;
  const auto mesh = test::make_mesh(false);
  const auto assembly = test::make_assembly(mesh, nullptr);
  const auto &props =
      assembly->properties
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  const auto &att =
      assembly->attenuation
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  EXPECT_EQ(att.element_range.size(), 0);
  const auto c = test::stiffnesses();
  const auto views = test::stiffness_views(props);
  ASSERT_EQ(views.size(), 21);
  const auto &grid = assembly->mesh.element_grid;
  for (int i = 0; i < mesh.nspec; ++i)
    for (int z = 0; z < grid.ngllz; ++z)
      for (int y = 0; y < grid.nglly; ++y)
        for (int x = 0; x < grid.ngllx; ++x)
          for (int k = 0; k < 21; ++k)
            EXPECT_NEAR(views[k](i, z, y, x), c[k], 0.) << "component " << k;
}

TEST(CartesianAnisotropicAttenuationSetup, PropertyReadUsesCartesianContext) {
  namespace test = cartesian_attenuation_setup_test_impl;
  const auto mesh = test::make_mesh(true);
  const auto source = test::make_assembly(mesh, nullptr);
  ASSERT_GT(mesh.nspec, 0);
  // The read must shift in the Cartesian frame: a globe context would need
  // the spherical coordinates, which Cartesian meshes do not have.

  const std::string folder =
      (std::getenv("BUILD_DIR") ? std::string(std::getenv("BUILD_DIR"))
                                : boost::filesystem::current_path().string()) +
      "/tests/unit-tests/temp_cartesian_anisotropic_attenuation_io";
  boost::filesystem::create_directories(folder);
  specfem::io::property_writer<specfem::io_backends::ASCII<specfem::io::write>>(
      folder)
      .write(*source);

  const auto reader = std::make_shared<specfem::io::property_reader<
      specfem::io_backends::ASCII<specfem::io::read>>>(folder);
  const auto assembly = test::make_assembly(mesh, reader);
  boost::filesystem::remove_all(folder);

  const auto &props =
      assembly->properties
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  const auto &att =
      assembly->attenuation
          .get_container<test::Medium::elastic, test::Property::anisotropic>();
  const test::Expected expected(*assembly, test::Qmu, test::Qkappa);
  const auto c = test::stiffnesses();
  const auto views = test::stiffness_views(props);
  ASSERT_EQ(views.size(), 21);

  const auto &grid = assembly->mesh.element_grid;
  for (int i = 0; i < mesh.nspec; ++i)
    for (int z = 0; z < grid.ngllz; ++z)
      for (int y = 0; y < grid.nglly; ++y)
        for (int x = 0; x < grid.ngllx; ++x) {
          for (int k = 0; k < 21; ++k) {
            EXPECT_NEAR(views[k](i, z, y, x), expected.cij[k],
                        test::io_tolerance * c[0])
                << "element " << i << ", component " << k;
          }
          EXPECT_NEAR(att.h_Qkappa(i, z, y, x), test::Qkappa,
                      test::io_tolerance * test::Qkappa);
          EXPECT_NEAR(att.h_Qmu(i, z, y, x), test::Qmu,
                      test::io_tolerance * test::Qmu);
          EXPECT_NEAR(att.h_kappa_scale(i, z, y, x), expected.kappa_scale,
                      test::io_tolerance);
          for (int j = 0; j < specfem::constants::N_SLS; ++j) {
            EXPECT_NEAR(att.h_mu_relaxation_rate(i, z, y, x, j),
                        expected.rates[j],
                        test::io_rate_tolerance * std::abs(expected.rates[j]))
                << "element " << i;
            EXPECT_NEAR(att.h_kappa_relaxation_rate(i, z, y, x, j),
                        expected.kappa_rates[j],
                        test::io_rate_tolerance *
                            std::abs(expected.kappa_rates[j]))
                << "element " << i;
          }
        }
}

class CartesianTableProperties : public ::testing::TestWithParam<const char *> {
};

TEST_P(CartesianTableProperties, MatchesTableThroughAssembly) {
  namespace test = cartesian_attenuation_setup_test_impl;
  const auto mesh = specfem::io::read_3d_mesh(std::string("data/dim3/") +
                                                  GetParam() + "/database.bin",
                                              specfem::attenuation::Setup{});
  const auto assembly = test::make_assembly(mesh, nullptr);
  const auto &grid = assembly->mesh.element_grid;
  int checked = 0;
  specfem::tag_dispatch::for_each(
      assembly->properties.combinations, [&]<typename Tags>() {
        constexpr auto medium = Tags::medium_tag;
        constexpr auto property = Tags::property_tag;
        const auto &container =
            assembly->properties.get_container<medium, property>();
        if (container.element_range.size() == 0)
          return;
        using Point = specfem::point::properties<
            specfem::tags::Tags<test::dimension, medium, property, false>>;
        using DeviceView =
            typename std::decay_t<decltype(container)>::domain_view_type;
        using HostView = decltype(specfem::datatype::create_mirror_view(
            std::declval<DeviceView>()));
        std::vector<HostView> device_copies;
        container.for_each_device_view([&](const auto view, const auto &) {
          auto copy = specfem::datatype::create_mirror_view(view);
          specfem::datatype::deep_copy(copy, view);
          device_copies.push_back(copy);
        });
        ASSERT_EQ(device_copies.size(), Point::nprops);
        for (int local = 0; local < container.element_range.size(); ++local) {
          ++checked;
          const int ispec = container.element_range(local);
          const auto expected = mesh.materials.get_properties<medium, property>(
              assembly->mesh.h_compute_to_mesh(ispec));
          for (int z = 0; z < grid.ngllz; ++z)
            for (int y = 0; y < grid.nglly; ++y)
              for (int x = 0; x < grid.ngllx; ++x) {
                Point actual;
                specfem::assembly::load_on_host(
                    specfem::point::index<test::dimension, false>(ispec, z, y,
                                                                  x),
                    assembly->properties, actual);
                for (int i = 0; i < Point::nprops; ++i) {
                  const auto value = expected._point_data_container[i];
                  const auto tolerance = test::tolerance * std::abs(value);
                  EXPECT_NEAR(actual._point_data_container[i], value,
                              tolerance);
                  EXPECT_NEAR(device_copies[i](local, z, y, x), value,
                              tolerance);
                }
              }
        }
      });
  EXPECT_EQ(checked, mesh.nspec);
}

INSTANTIATE_TEST_SUITE_P(
    CartesianMeshes, CartesianTableProperties,
    ::testing::Values("EightNodeElastic", "EightNodeElasticCosserat",
                      "EightNodeAcousticElasticInjectionStacey"),
    [](const auto &info) { return std::string(info.param); });

TEST(CartesianTableAttenuation, PhysicalModuliScaledOnce) {
  namespace test = cartesian_attenuation_setup_test_impl;
  using specfem::units::unit_symbols::Hz;
  constexpr auto medium = test::Medium::elastic;
  constexpr auto property = test::Property::isotropic;
  constexpr auto attenuating = test::AttenuationTag::constant_isotropic;
  constexpr auto elastic = test::AttenuationTag::none;
  using AttenuatingMaterial =
      specfem::medium_container::material<test::dimension, medium, property,
                                          attenuating>;
  using ElasticMaterial =
      specfem::medium_container::material<test::dimension, medium, property,
                                          elastic>;
  auto mesh = specfem::io::read_3d_mesh(
      "data/dim3/EightNodeElastic/database.bin",
      { true, 1.0 * Hz,
        specfem::utilities::Band<specfem::units::Hertz>(0.1 * Hz, 10.0 * Hz) });
  mesh.materials = {};
  mesh.materials.nspec = mesh.nspec;
  for (int i = 0; i < mesh.nspec; ++i) {
    const auto density = test::rho + i * 100;
    const auto tag = i % 2 == 0 ? attenuating : elastic;
    const int index = tag == attenuating
                          ? mesh.materials.add_material(AttenuatingMaterial(
                                density, test::vs, test::vp,
                                test::Qkappa + i * 10, test::Qmu + i * 10, 0))
                          : mesh.materials.add_material(ElasticMaterial(
                                density, test::vs, test::vp, 0));
    mesh.materials.material_index_mapping.emplace_back(medium, property, tag,
                                                       index, i);
    mesh.tags.tags_container(i).attenuation_tag = tag;
  }
  mesh.materials.apply_attenuation(mesh.attenuation);

  const auto assembly = test::make_assembly(mesh, nullptr);
  const auto &properties =
      assembly->properties.get_container<medium, property>();
  const auto &attenuation =
      assembly->attenuation.get_container<medium, property>();
  const auto &setup = assembly->attenuation;
  const auto &grid = assembly->mesh.element_grid;
  auto device_kappa = specfem::datatype::create_mirror_view(properties.kappa);
  auto device_mu = specfem::datatype::create_mirror_view(properties.mu);
  specfem::datatype::deep_copy(device_kappa, properties.kappa);
  specfem::datatype::deep_copy(device_mu, properties.mu);
  bool reordered = false;

  for (int i = 0; i < mesh.nspec; ++i) {
    const int mesh_ispec = assembly->mesh.h_compute_to_mesh(i);
    reordered |= i != mesh_ispec;
    const type_real density = test::rho + mesh_ispec * 100;
    const auto physical =
        ElasticMaterial(density, test::vs, test::vp, 0).get_properties();
    const bool with_attenuation = mesh_ispec % 2 == 0;
    const double qkappa = test::Qkappa + mesh_ispec * 10;
    const double qmu = test::Qmu + mesh_ispec * 10;
    const auto bulk = specfem::assembly::attenuation_test_impl::reference_fit(
        qkappa, setup.band.min.raw(), setup.band.max.raw(), setup.fc.raw(),
        setup.f0.raw());
    const auto shear = specfem::assembly::attenuation_test_impl::reference_fit(
        qmu, setup.band.min.raw(), setup.band.max.raw(), setup.fc.raw(),
        setup.f0.raw());
    const double kappa =
        physical.kappa() *
        (with_attenuation ? bulk.relaxed_scale * bulk.ratio : 1.);
    const double mu =
        physical.mu() *
        (with_attenuation ? shear.relaxed_scale * shear.ratio : 1.);
    const int att_index = i - attenuation.element_range.begin_index();
    for (int z = 0; z < grid.ngllz; ++z)
      for (int y = 0; y < grid.nglly; ++y)
        for (int x = 0; x < grid.ngllx; ++x) {
          EXPECT_NEAR(properties.h_rho(i, z, y, x), density, 0.);
          EXPECT_NEAR(properties.h_kappa(i, z, y, x), kappa,
                      test::tolerance * kappa);
          EXPECT_NEAR(properties.h_mu(i, z, y, x), mu, test::tolerance * mu);
          EXPECT_NEAR(device_kappa(i, z, y, x), kappa, test::tolerance * kappa);
          EXPECT_NEAR(device_mu(i, z, y, x), mu, test::tolerance * mu);
          if (!with_attenuation)
            continue;
          EXPECT_NEAR(attenuation.h_Qkappa(att_index, z, y, x), qkappa, 0.);
          EXPECT_NEAR(attenuation.h_Qmu(att_index, z, y, x), qmu, 0.);
          for (int j = 0; j < specfem::constants::N_SLS; ++j) {
            const double kappa_rate =
                0.5 * physical.kappa() * bulk.relaxed_scale * bulk.rates[j];
            const double mu_rate =
                physical.mu() * shear.relaxed_scale * shear.rates[j];
            EXPECT_NEAR(
                attenuation.h_kappa_relaxation_rate(att_index, z, y, x, j),
                kappa_rate, test::rate_tolerance * std::abs(kappa_rate));
            EXPECT_NEAR(attenuation.h_mu_relaxation_rate(att_index, z, y, x, j),
                        mu_rate, test::rate_tolerance * std::abs(mu_rate));
          }
        }
  }
  EXPECT_TRUE(reordered);
}
