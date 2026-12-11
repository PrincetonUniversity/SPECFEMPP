#include "specfem/assembly/gravity.hpp"
#include "specfem/assembly/gravity/dim3/radial_profile.hpp"
#include "specfem/assembly/mesh.hpp"
#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/point.hpp"
#include "specfem/tag_dispatch.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace specfem::assembly::gravity_impl {

template <typename ContainerType, typename ValuesAt>
void fill_elements(const auto &mesh, ContainerType &container,
                   const ValuesAt &values_at);

} // namespace specfem::assembly::gravity_impl

/**
 * The fluid Cowling terms assume a smooth, neutrally stratified outer core
 * (N^2 = 0). Reject reference models whose density jumps inside the fluid.
 * The fluid span is read from the table itself: make_gravity holds the fluid
 * factor constant outside [RICB + 3 km, RCMB - 3 km], so the span is where
 * that factor differs from its end values.
 */
void specfem::assembly::gravity_impl::check_smooth_fluid_density(
    const specfem::globe::ModelEvaluator::GravityTables &radial,
    const double planet_radius) {
  const auto &factor = radial.minus_rho_g_over_kappa_fluid;
  const auto &density = radial.density;
  const int size = static_cast<int>(density.size());
  if (size < 2) {
    return;
  }
  int first = 0;
  while (first + 1 < size && factor[first + 1] == factor[0]) {
    ++first;
  }
  int last = size - 1;
  while (last - 1 > first && factor[last - 1] == factor[size - 1]) {
    --last;
  }
  if (first >= last) {
    throw std::runtime_error(
        "Cowling gravity: could not locate the outer core in the reference "
        "gravity table");
  }

  constexpr double max_relative_jump = 1e-3;
  for (int i = first; i < last; ++i) {
    const double scale = std::max(std::abs(density[i]), 1.0);
    if (std::abs(density[i + 1] - density[i]) > max_relative_jump * scale) {
      std::ostringstream message;
      message
          << "Cowling gravity assumes a smooth, neutrally stratified fluid, "
             "but the reference density jumps from "
          << density[i] << " to " << density[i + 1]
          << " kg/m^3 inside the outer core (radius "
          << (i + 1.0) / size * radial.range_max * planet_radius << " m)";
      throw std::runtime_error(message.str());
    }
  }
}

/**
 * Evaluate @p values_at(position, radius) at every GLL point of the
 * container's elements and store the returned values.
 */
template <typename ContainerType, typename ValuesAt>
void specfem::assembly::gravity_impl::fill_elements(const auto &mesh,
                                                    ContainerType &container,
                                                    const ValuesAt &values_at) {
  const auto &grid = mesh.element_grid;
  const auto &coord = mesh.h_coord;
  const auto &range = container.element_range;
  using host_policy = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>;
  using IndexType =
      specfem::point::index<specfem::element::dimension_tag::dim3>;
  Kokkos::parallel_for(
      "specfem::assembly::Gravity::fill_elements", host_policy(0, range.size()),
      [&](const int ilocal) {
        const int ispec = range.begin_index() + ilocal;
        for (int iz = 0; iz < grid.ngllz; ++iz) {
          for (int iy = 0; iy < grid.nglly; ++iy) {
            for (int ix = 0; ix < grid.ngllx; ++ix) {
              const vector_type position{ coord(ispec, iz, iy, ix, 0),
                                          coord(ispec, iz, iy, ix, 1),
                                          coord(ispec, iz, iy, ix, 2) };
              const auto values = values_at(
                  position, std::hypot(position[0], position[1], position[2]));
              container.for_each_on_host(
                  IndexType(ilocal, iz, iy, ix),
                  [&](type_real &value, const std::size_t i) {
                    value = static_cast<type_real>(values[i]);
                  });
            }
          }
        }
      });
  Kokkos::DefaultHostExecutionSpace().fence();
  container.copy_to_device();
}

specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>::Gravity(
    const specfem::globe::ModelEvaluator &evaluator,
    const specfem::globe::PlanetConstants &planet, const bool ellipticity,
    const specfem::assembly::mesh<dimension> &mesh,
    const specfem::assembly::element_types<dimension> &element_types) {
  using Medium = specfem::element::medium_tag;
  const auto radial = evaluator.gravity_tables();
  minus_g_cmb = static_cast<type_real>(radial.minus_g_cmb);
  minus_g_icb = static_cast<type_real>(radial.minus_g_icb);
  rho_top_oc = static_cast<type_real>(radial.rho_top_oc);
  rho_bottom_oc = static_cast<type_real>(radial.rho_bottom_oc);
  if (mesh.nspec == 0) {
    return;
  }
  if (mesh.h_coord.data() == nullptr) {
    throw std::runtime_error(
        "Gravity setup requires Cartesian GLL coordinates");
  }

  const auto spline = ellipticity
                          ? evaluator.ellipticity_spline()
                          : specfem::globe::ModelEvaluator::EllipticitySpline{};
  const gravity_impl::RadialProfile profile{ radial, planet.r_planet(),
                                             ellipticity ? &spline : nullptr };
  value = { [&]<typename TagsType>() -> ContainerType<TagsType> {
    constexpr auto medium = TagsType::medium_tag;
    ContainerType<TagsType> container(
        element_types.get_elements_on_host(medium, TagsType::gravity_tag),
        mesh.element_grid);
    if constexpr (medium == Medium::elastic) {
      gravity_impl::fill_elements(
          mesh, container, [&](const auto &position, const double radius) {
            return gravity_impl::solid_radial_coefficients(profile, position,
                                                           radius);
          });
    } else {
      if (container.element_range.size() > 0) {
        gravity_impl::check_smooth_fluid_density(radial, planet.r_planet());
      }
      gravity_impl::fill_elements(
          mesh, container, [&](const auto &position, const double radius) {
            return gravity_impl::fluid_radial_coefficient(profile, position,
                                                          radius);
          });
    }
    return container;
  } };
}
