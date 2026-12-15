#include "SPECFEM_Environment.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/compute/impl/compute_source_interaction.hpp"
#include "specfem/io.hpp"
#include "specfem/mesh.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/runtime_configuration.hpp"
#include "specfem/source.hpp"
#include "specfem/source_time_functions.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace static_source_interaction_test_impl {

constexpr auto dimension = specfem::element::dimension_tag::dim3;
constexpr auto elastic = specfem::element::medium_tag::elastic;
constexpr auto forward = specfem::simulation::field_type::forward;
constexpr int ngll = 5;
constexpr int center = ngll / 2;
constexpr int ncomponents = 3;

using AssemblyType = specfem::assembly::assembly<dimension>;
using SourceVector =
    std::vector<std::shared_ptr<specfem::sources::source<dimension>>>;
using PointAccelerationType = specfem::point::acceleration<
    specfem::tags::Tags<dimension, elastic, false>>;
using LoadTags = specfem::tags::Tags<dimension, forward, elastic>;

const std::string test_path = "configurations/dim3/explicit_solver/"
                              "HomogeneousHalfspaceSmallNoABCForceSource";

struct Location {
  int ispec;
  std::array<type_real, 3> coordinates;
};

std::unique_ptr<specfem::source_time_functions::stf>
ricker(const type_real f0, const type_real factor) {
  specfem::runtime_configuration::setup setup(test_path +
                                              "/specfem_config.yaml");
  return std::make_unique<specfem::source_time_functions::Ricker>(
      setup.get_nsteps(), setup.get_dt(), f0, 0.0, factor, false);
}

// Assemble the small homogeneous elastic box with the given sources.
std::unique_ptr<AssemblyType> build_assembly(SourceVector sources) {
  specfem::runtime_configuration::setup setup(test_path +
                                              "/specfem_config.yaml");
  const auto quadratures = setup.instantiate_quadrature();
  auto mesh = specfem::io::read_3d_mesh(setup.get_databases(),
                                        setup.get_attenuation_setup());
  auto receivers = specfem::io::read_3d_receivers(setup.get_stations());

  return std::make_unique<AssemblyType>(
      mesh, quadratures, sources, receivers, setup.get_seismogram_types(),
      setup.get_t0(), setup.get_dt(), setup.get_nsteps(),
      setup.get_max_seismogram_step(), setup.get_nstep_between_samples(),
      setup.get_simulation_type(), setup.allocate_boundary_values(),
      setup.instantiate_property_reader());
}

// Center GLL node of a mid-mesh element: interior to that element, so no
// other element shares it.
Location center_node() {
  SourceVector probe_sources = {
    std::make_shared<specfem::sources::force<dimension>>(
        4000.0, 3500.0, -3750.0, 0.0, 0.0, 1.0, ricker(1.25, 1.0), forward)
  };
  const auto assembly = build_assembly(probe_sources);
  const int ispec = assembly->mesh.nspec / 2;
  return { ispec,
           { assembly->mesh.h_coord(ispec, center, center, center, 0),
             assembly->mesh.h_coord(ispec, center, center, center, 1),
             assembly->mesh.h_coord(ispec, center, center, center, 2) } };
}

std::unique_ptr<AssemblyType> assemble_static_load(SourceVector sources) {
  auto assembly = build_assembly(std::move(sources));
  assembly->sources.set_unit_time_function();
  specfem::compute::impl::compute_source_interaction<ngll, LoadTags>(*assembly,
                                                                     0);
  assembly->fields.template get_simulation_field<forward>().copy_to_host();
  return assembly;
}

PointAccelerationType load_at(const AssemblyType &assembly, const int ispec,
                              const int iz, const int iy, const int ix) {
  PointAccelerationType load;
  specfem::assembly::load_on_host(
      specfem::point::index<dimension, false>(ispec, iz, iy, ix),
      assembly.fields.template get_simulation_field<forward>(), load);
  return load;
}

std::shared_ptr<specfem::sources::source<dimension>>
moment_tensor_at(const Location &location, const type_real scale,
                 const type_real f0, const type_real factor) {
  return std::make_shared<specfem::sources::moment_tensor<dimension>>(
      location.coordinates[0], location.coordinates[1], location.coordinates[2],
      scale * 1.0e15, scale * -2.0e15, scale * 0.5e15, scale * 3.0e15,
      scale * -1.0e15, scale * 2.0e15, ricker(f0, factor), forward);
}

// Every component at every GLL point of every element.
template <typename Function>
void for_each_point(const AssemblyType &assembly, Function &&function) {
  for (int ispec = 0; ispec < assembly.mesh.nspec; ++ispec) {
    for (int iz = 0; iz < ngll; ++iz) {
      for (int iy = 0; iy < ngll; ++iy) {
        for (int ix = 0; ix < ngll; ++ix) {
          function(ispec, iz, iy, ix);
        }
      }
    }
  }
}

} // namespace static_source_interaction_test_impl

TEST(StaticSourceInteraction, ForceOnNodeLoadsThatNodeOnly) {
  namespace impl = static_source_interaction_test_impl;
  const auto location = impl::center_node();
  const std::array<type_real, 3> force = { 3.0e10, -2.0e10, 5.0e10 };

  const auto assembly = impl::assemble_static_load(
      { std::make_shared<specfem::sources::force<impl::dimension>>(
          location.coordinates[0], location.coordinates[1],
          location.coordinates[2], force[0], force[1], force[2],
          impl::ricker(1.25, 1.0), impl::forward) });

  const type_real tolerance = 1.0e-4 * 5.0e10;
  impl::for_each_point(*assembly, [&](const int ispec, const int iz,
                                      const int iy, const int ix) {
    const bool at_source = ispec == location.ispec && iz == impl::center &&
                           iy == impl::center && ix == impl::center;
    const auto load = impl::load_at(*assembly, ispec, iz, iy, ix);
    for (int component = 0; component < impl::ncomponents; ++component) {
      const type_real expected = at_source ? force[component] : 0.0;
      ASSERT_NEAR(load(component), expected, tolerance)
          << "ispec=" << ispec << " iz=" << iz << " iy=" << iy << " ix=" << ix
          << " component=" << component;
    }
  });
}

TEST(StaticSourceInteraction, MomentTensorLoadIsTensorTimesBasisGradient) {
  namespace impl = static_source_interaction_test_impl;
  const auto location = impl::center_node();
  const auto assembly = impl::assemble_static_load(
      { impl::moment_tensor_at(location, 1.0, 1.25, 1.0) });

  const type_real moment[3][3] = { { 1.0e15, 3.0e15, -1.0e15 },
                                   { 3.0e15, -2.0e15, 2.0e15 },
                                   { -1.0e15, 2.0e15, 0.5e15 } };

  // Lagrange basis and its reference derivative at the center node.
  const auto &quadrature = static_cast<
      const specfem::assembly::mesh_impl::quadrature<impl::dimension> &>(
      assembly->mesh);
  const auto [basis, basis_derivative] =
      specfem::quadrature::gll::Lagrange::compute_lagrange_interpolants(
          quadrature.h_xi(impl::center), impl::ngll, quadrature.h_xi);

  specfem::point::jacobian_matrix<impl::dimension, false, false> jacobian;
  specfem::assembly::load_on_host(
      specfem::point::index<impl::dimension, false>(
          location.ispec, impl::center, impl::center, impl::center),
      assembly->jacobian_matrix, jacobian);

  // expected(iz, iy, ix, component) = sum_j M_ij d_j l(node)
  Kokkos::View<type_real ****, Kokkos::HostSpace> expected(
      "expected", impl::ngll, impl::ngll, impl::ngll, impl::ncomponents);
  type_real largest = 0.0;
  for (int iz = 0; iz < impl::ngll; ++iz) {
    for (int iy = 0; iy < impl::ngll; ++iy) {
      for (int ix = 0; ix < impl::ngll; ++ix) {
        const type_real d_xi = basis_derivative(ix) * basis(iy) * basis(iz);
        const type_real d_eta = basis(ix) * basis_derivative(iy) * basis(iz);
        const type_real d_gamma = basis(ix) * basis(iy) * basis_derivative(iz);
        const type_real gradient[3] = {
          d_xi * jacobian.xix() + d_eta * jacobian.etax() +
              d_gamma * jacobian.gammax(),
          d_xi * jacobian.xiy() + d_eta * jacobian.etay() +
              d_gamma * jacobian.gammay(),
          d_xi * jacobian.xiz() + d_eta * jacobian.etaz() +
              d_gamma * jacobian.gammaz()
        };
        for (int component = 0; component < impl::ncomponents; ++component) {
          for (int direction = 0; direction < 3; ++direction) {
            expected(iz, iy, ix, component) +=
                moment[component][direction] * gradient[direction];
          }
          largest =
              std::max(largest, std::abs(expected(iz, iy, ix, component)));
        }
      }
    }
  }
  ASSERT_GT(largest, 0.0);
  const type_real tolerance = 1.0e-3 * largest;

  // The source element is the only one with a load, so summing its points
  // sums every global node once.
  std::array<type_real, 3> net_force = { 0.0, 0.0, 0.0 };
  for (int iz = 0; iz < impl::ngll; ++iz) {
    for (int iy = 0; iy < impl::ngll; ++iy) {
      for (int ix = 0; ix < impl::ngll; ++ix) {
        const auto load = impl::load_at(*assembly, location.ispec, iz, iy, ix);
        for (int component = 0; component < impl::ncomponents; ++component) {
          EXPECT_NEAR(load(component), expected(iz, iy, ix, component),
                      tolerance)
              << "iz=" << iz << " iy=" << iy << " ix=" << ix
              << " component=" << component;
          net_force[component] += load(component);
        }
      }
    }
  }
  for (int component = 0; component < impl::ncomponents; ++component) {
    EXPECT_NEAR(net_force[component], 0.0, tolerance)
        << "component=" << component;
  }
}

TEST(StaticSourceInteraction, DoublingMomentTensorDoublesLoad) {
  namespace impl = static_source_interaction_test_impl;
  const auto location = impl::center_node();
  const auto single = impl::assemble_static_load(
      { impl::moment_tensor_at(location, 1.0, 1.25, 1.0) });
  const auto doubled = impl::assemble_static_load(
      { impl::moment_tensor_at(location, 2.0, 1.25, 1.0) });

  const auto center_load = impl::load_at(
      *single, location.ispec, impl::center + 1, impl::center, impl::center);
  const type_real scale = std::abs(center_load(0)) + std::abs(center_load(1)) +
                          std::abs(center_load(2));
  ASSERT_GT(scale, 0.0);
  const type_real tolerance = 1.0e-5 * scale;

  impl::for_each_point(
      *single, [&](const int ispec, const int iz, const int iy, const int ix) {
        const auto single_load = impl::load_at(*single, ispec, iz, iy, ix);
        const auto doubled_load = impl::load_at(*doubled, ispec, iz, iy, ix);
        for (int component = 0; component < impl::ncomponents; ++component) {
          ASSERT_NEAR(doubled_load(component), 2.0 * single_load(component),
                      tolerance)
              << "ispec=" << ispec << " iz=" << iz << " iy=" << iy
              << " ix=" << ix << " component=" << component;
        }
      });
}

TEST(StaticSourceInteraction, TimeFunctionDoesNotChangeLoad) {
  namespace impl = static_source_interaction_test_impl;
  const auto location = impl::center_node();
  const auto reference = impl::assemble_static_load(
      { impl::moment_tensor_at(location, 1.0, 1.25, 1.0) });
  const auto other_time_function = impl::assemble_static_load(
      { impl::moment_tensor_at(location, 1.0, 0.4, 7.5) });

  const auto center_load = impl::load_at(
      *reference, location.ispec, impl::center + 1, impl::center, impl::center);
  const type_real scale = std::abs(center_load(0)) + std::abs(center_load(1)) +
                          std::abs(center_load(2));
  ASSERT_GT(scale, 0.0);
  const type_real tolerance = 1.0e-6 * scale;

  impl::for_each_point(*reference, [&](const int ispec, const int iz,
                                       const int iy, const int ix) {
    const auto reference_load = impl::load_at(*reference, ispec, iz, iy, ix);
    const auto other_load =
        impl::load_at(*other_time_function, ispec, iz, iy, ix);
    for (int component = 0; component < impl::ncomponents; ++component) {
      ASSERT_NEAR(other_load(component), reference_load(component), tolerance)
          << "ispec=" << ispec << " iz=" << iz << " iy=" << iy << " ix=" << ix
          << " component=" << component;
    }
  });
}

TEST(StaticSourceInteraction, UnitTimeFunctionIsOneForAllComponents) {
  namespace impl = static_source_interaction_test_impl;
  const auto location = impl::center_node();
  auto assembly = impl::build_assembly(
      { std::make_shared<specfem::sources::force<impl::dimension>>(
          location.coordinates[0], location.coordinates[1],
          location.coordinates[2], 3.0e10, -2.0e10, 5.0e10,
          impl::ricker(1.25, 1.0), impl::forward) });

  assembly->sources.set_unit_time_function();
  assembly->sources.update_timestep(0);

  specfem::point::source<impl::dimension, impl::elastic, impl::forward>
      point_source;
  specfem::assembly::load_on_host(
      specfem::point::mapped_index<impl::dimension, false>(
          specfem::point::index<impl::dimension, false>(
              location.ispec, impl::center, impl::center, impl::center),
          0),
      assembly->sources, point_source);
  for (int component = 0; component < impl::ncomponents; ++component) {
    EXPECT_EQ(point_source.stf(component), 1.0) << "component=" << component;
  }
}

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
