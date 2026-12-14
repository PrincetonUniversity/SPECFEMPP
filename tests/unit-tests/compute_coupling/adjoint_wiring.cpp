#include "specfem/assembly.hpp"
#include "specfem/compute/impl/compute_coupling.hpp"
#include "specfem/io.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

// Checks which coupled field each wavefield reads: the forward field reads the
// acoustic acceleration and the elastic displacement, the adjoint field the
// acoustic potential and the elastic acceleration, with the opposite sign.
// With the same values in the field each one reads, the adjoint coupling
// result is therefore minus the forward one.

namespace adjoint_wiring_test {

constexpr int ngll = 5;
constexpr auto dim2 = specfem::element::dimension_tag::dim2;
constexpr auto forward = specfem::simulation::field_type::forward;
constexpr auto adjoint = specfem::simulation::field_type::adjoint;
constexpr auto acoustic = specfem::element::medium_tag::acoustic;
constexpr auto elastic = specfem::element::medium_tag::elastic_psv;

using Assembly = specfem::assembly::assembly<dim2>;
using HostView =
    Kokkos::View<type_real **, Kokkos::LayoutLeft, Kokkos::HostSpace>;

struct WiringCase {
  std::string name;
  std::string database;
};

void PrintTo(const WiringCase &wiring_case, std::ostream *stream) {
  *stream << wiring_case.name;
}

// combined_undoatt allocates both the forward and the adjoint field.
std::unique_ptr<Assembly> make_assembly(const std::string &database) {
  const auto mesh = specfem::io::read_2d_mesh(
      database, specfem::enums::elastic_wave::psv,
      specfem::enums::electromagnetic_wave::te, specfem::attenuation::Setup{});
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  std::vector<std::shared_ptr<specfem::sources::source<dim2>>> sources;
  return std::make_unique<Assembly>(
      mesh, quadrature, sources,
      std::vector<std::shared_ptr<specfem::receivers::receiver<dim2>>>{},
      std::vector<specfem::enums::wavefield>{}, 0.0, 1.0, 1, 1, 1,
      specfem::simulation::type::combined_undoatt, false, nullptr);
}

template <specfem::simulation::field_type Wavefield,
          specfem::element::medium_tag Medium>
auto medium_field(const Assembly &assembly) {
  return assembly.fields.template get_simulation_field<Wavefield>()
      .template get_field<Medium>();
}

void reset(const Assembly &assembly) {
  for (const auto &view :
       { medium_field<forward, acoustic>(assembly).get_field(),
         medium_field<forward, acoustic>(assembly).get_field_dot_dot(),
         medium_field<forward, elastic>(assembly).get_field(),
         medium_field<forward, elastic>(assembly).get_field_dot_dot(),
         medium_field<adjoint, acoustic>(assembly).get_field(),
         medium_field<adjoint, acoustic>(assembly).get_field_dot_dot(),
         medium_field<adjoint, elastic>(assembly).get_field(),
         medium_field<adjoint, elastic>(assembly).get_field_dot_dot() }) {
    Kokkos::deep_copy(view, 0);
  }
}

// Non-constant values, identical on every call.
template <typename DeviceView> void fill(const DeviceView &view) {
  auto host = Kokkos::create_mirror_view(view);
  for (std::size_t iglob = 0; iglob < host.extent(0); ++iglob) {
    for (std::size_t icomponent = 0; icomponent < host.extent(1);
         ++icomponent) {
      host(iglob, icomponent) = 1.0 + 0.01 * (iglob % 97) + icomponent;
    }
  }
  Kokkos::deep_copy(view, host);
}

template <specfem::simulation::field_type Wavefield,
          specfem::element::medium_tag Self>
HostView couple(const Assembly &assembly) {
  specfem::compute::impl::compute_coupling<
      ngll, specfem::tags::Tags<dim2, Wavefield, Self>>(assembly);
  return Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(),
      medium_field<Wavefield, Self>(assembly).get_field_dot_dot());
}

double max_abs(const HostView &view) {
  double result = 0.0;
  for (std::size_t i = 0; i < view.extent(0); ++i) {
    for (std::size_t j = 0; j < view.extent(1); ++j) {
      result = std::max(result, std::abs(static_cast<double>(view(i, j))));
    }
  }
  return result;
}

void expect_negated(const HostView &forward_result,
                    const HostView &adjoint_result) {
  const double peak = max_abs(forward_result);
  ASSERT_GT(peak, 0.0) << "no coupling contribution";
  // Exact negation on a serial backend; atomic accumulation order may differ
  // on parallel backends.
  const double tolerance = 1e-6 * peak;
  for (std::size_t i = 0; i < forward_result.extent(0); ++i) {
    for (std::size_t j = 0; j < forward_result.extent(1); ++j) {
      ASSERT_NEAR(adjoint_result(i, j), -forward_result(i, j), tolerance)
          << "global point " << i << ", component " << j;
    }
  }
}

class AdjointCouplingWiring : public ::testing::TestWithParam<WiringCase> {};

TEST_P(AdjointCouplingWiring, SolidReadsAdjointPotential) {
  const auto assembly = make_assembly(GetParam().database);
  reset(*assembly);
  fill(medium_field<forward, acoustic>(*assembly).get_field_dot_dot());
  fill(medium_field<adjoint, acoustic>(*assembly).get_field());
  const auto forward_result = couple<forward, elastic>(*assembly);
  const auto adjoint_result = couple<adjoint, elastic>(*assembly);
  expect_negated(forward_result, adjoint_result);

  // The adjoint field does not read the acoustic acceleration; nothing is
  // added, so the result is exactly zero.
  reset(*assembly);
  fill(medium_field<adjoint, acoustic>(*assembly).get_field_dot_dot());
  EXPECT_NEAR(max_abs(couple<adjoint, elastic>(*assembly)), 0.0, 0.0);
}

TEST_P(AdjointCouplingWiring, FluidReadsAdjointAcceleration) {
  const auto assembly = make_assembly(GetParam().database);
  reset(*assembly);
  fill(medium_field<forward, elastic>(*assembly).get_field());
  fill(medium_field<adjoint, elastic>(*assembly).get_field_dot_dot());
  const auto forward_result = couple<forward, acoustic>(*assembly);
  const auto adjoint_result = couple<adjoint, acoustic>(*assembly);
  expect_negated(forward_result, adjoint_result);

  // The adjoint field does not read the elastic displacement; nothing is
  // added, so the result is exactly zero.
  reset(*assembly);
  fill(medium_field<adjoint, elastic>(*assembly).get_field());
  EXPECT_NEAR(max_abs(couple<adjoint, acoustic>(*assembly)), 0.0, 0.0);
}

INSTANTIATE_TEST_SUITE_P(
    Meshes, AdjointCouplingWiring,
    ::testing::Values(
        WiringCase{ "WeaklyConforming",
                    "data/dim2/fluid_solid_mesh_flat_ocean_bottom/"
                    "database.bin" },
        WiringCase{ "Nonconforming",
                    "data/dim2/3_elem_nonconforming/database.bin" }),
    [](const ::testing::TestParamInfo<WiringCase> &info) {
      return info.param.name;
    });

} // namespace adjoint_wiring_test
