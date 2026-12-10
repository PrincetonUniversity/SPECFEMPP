#include "specfem/assembly/gravity.hpp"
#include "specfem/assembly/fields.hpp"
#include "specfem/assembly/gravity/dim3/radial_profile.hpp"
#include "specfem/assembly/mesh.hpp"
#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/tag_dispatch.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace specfem::assembly::gravity_impl {

struct Representative {
  int ispec = -1;
  int iz = 0;
  int iy = 0;
  int ix = 0;
};

template <specfem::element::medium_tag MediumTag, typename FillPoint>
void fill_medium(const auto &mesh, const auto &elements, const auto &field,
                 const FillPoint &fill_point);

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

template <specfem::element::medium_tag MediumTag, typename FillPoint>
void specfem::assembly::gravity_impl::fill_medium(const auto &mesh,
                                                  const auto &elements,
                                                  const auto &field,
                                                  const FillPoint &fill_point) {
  const int nglob = field.template get_nglob<MediumTag>();
  std::vector<Representative> representatives(nglob);
  // Retain the first occurrence in compute order, even at shared interfaces.
  for (int i = 0; i < elements.size(); ++i) {
    const int ispec = elements(i);
    for (int iz = 0; iz < mesh.element_grid.ngllz; ++iz) {
      for (int iy = 0; iy < mesh.element_grid.nglly; ++iy) {
        for (int ix = 0; ix < mesh.element_grid.ngllx; ++ix) {
          const int point =
              field.template get_iglob<false, MediumTag>(ispec, iz, iy, ix);
          if (representatives[point].ispec == -1) {
            representatives[point] = { ispec, iz, iy, ix };
          }
        }
      }
    }
  }

  const auto &coord = mesh.h_coord;
  using host_policy = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>;
  Kokkos::parallel_for(
      "fill_medium_gravity", host_policy(0, nglob), [&](int point) {
        const auto [ispec, iz, iy, ix] = representatives[point];
        if (ispec == -1) {
          return;
        }
        const vector_type position{ coord(ispec, iz, iy, ix, 0),
                                    coord(ispec, iz, iy, ix, 1),
                                    coord(ispec, iz, iy, ix, 2) };
        fill_point(point, position,
                   std::hypot(position[0], position[1], position[2]));
      });
  Kokkos::DefaultHostExecutionSpace().fence();
}

specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>::Gravity(
    const specfem::globe::ModelEvaluator &evaluator,
    const specfem::globe::PlanetConstants &planet, const bool ellipticity,
    const bool full_gravity, const specfem::assembly::mesh<dimension> &mesh,
    const specfem::assembly::element_types<dimension> &element_types,
    const simulation_field<dimension, specfem::simulation::field_type::buffer>
        &field) {
  using Medium = specfem::element::medium_tag;
  const auto radial = evaluator.gravity_tables();
  enabled = true;
  minus_g_cmb = static_cast<type_real>(radial.minus_g_cmb);
  minus_g_icb = static_cast<type_real>(radial.minus_g_icb);
  rho_top_oc = static_cast<type_real>(radial.rho_top_oc);
  rho_bottom_oc = static_cast<type_real>(radial.rho_bottom_oc);
  index_mapping = field.index_mapping;
  elastic_offset =
      field.dof_ranges
          .template get<specfem::tags::Tags<dimension, Medium::elastic>>()
          .begin_index();
  acoustic_offset =
      field.dof_ranges
          .template get<specfem::tags::Tags<dimension, Medium::acoustic>>()
          .begin_index();
  if (mesh.nspec == 0) {
    return;
  }
  if (mesh.h_coord.data() == nullptr) {
    throw std::runtime_error(
        "Gravity setup requires Cartesian GLL coordinates");
  }
  if (element_types.get_number_of_elements(Medium::elastic) +
          element_types.get_number_of_elements(Medium::acoustic) !=
      mesh.nspec) {
    throw std::runtime_error("Unsupported Globe medium in gravity setup");
  }

  const auto spline = ellipticity
                          ? evaluator.ellipticity_spline()
                          : specfem::globe::ModelEvaluator::EllipticitySpline{};
  const gravity_impl::RadialProfile profile{ radial, planet.r_planet(),
                                             ellipticity ? &spline : nullptr };
  specfem::tag_dispatch::for_each(
      DIMENSION_SET(dim3) * MEDIUM_SET(elastic, acoustic),
      [&]<typename TagsType>() {
        constexpr auto medium = TagsType::medium_tag;
        const auto elements = element_types.get_elements_on_host(medium);
        const int nglob = field.get_nglob<medium>();
        if constexpr (medium == Medium::elastic) {
          solid_density_gravity = { "solid_density_gravity", nglob };
          solid_density_gravity_gradient = { "solid_density_gravity_gradient",
                                             nglob };
          const auto vector = Kokkos::create_mirror_view(solid_density_gravity);
          const auto tensor =
              Kokkos::create_mirror_view(solid_density_gravity_gradient);
          gravity_impl::fill_medium<medium>(
              mesh, elements, field,
              [&](int point, const auto &position, double radius) {
                gravity_impl::fill_solid_point(profile, point, position, radius,
                                               vector, tensor);
              });
          Kokkos::deep_copy(solid_density_gravity, vector);
          Kokkos::deep_copy(solid_density_gravity_gradient, tensor);
        } else {
          if (elements.size() > 0) {
            gravity_impl::check_smooth_fluid_density(radial, planet.r_planet());
          }
          fluid_gravity_vector = { "fluid_gravity_vector", nglob };
          if (full_gravity) {
            fluid_minus_rho_g_over_kappa = { "fluid_minus_rho_g_over_kappa",
                                             nglob };
          }
          const auto vector = Kokkos::create_mirror_view(fluid_gravity_vector);
          const auto scalar =
              Kokkos::create_mirror_view(fluid_minus_rho_g_over_kappa);
          gravity_impl::fill_medium<medium>(
              mesh, elements, field,
              [&](int point, const auto &position, double radius) {
                gravity_impl::fill_fluid_point(profile, point, position, radius,
                                               vector, scalar);
              });
          Kokkos::deep_copy(fluid_gravity_vector, vector);
          if (full_gravity) {
            Kokkos::deep_copy(fluid_minus_rho_g_over_kappa, scalar);
          }
        }
      });
}
