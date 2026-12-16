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

void specfem::assembly::gravity_impl::check_smooth_fluid_density(
    const specfem::globe::ModelEvaluator::GravityTables &radial,
    const double planet_radius) {
  const auto &density = radial.density;
  const int size = static_cast<int>(density.size());
  // The fluid span uses the density profile's own boundaries: the table
  // follows the planet's gravity reference profile, not the selected model.
  const double r_icb = radial.density_r_icb;
  const double r_cmb = radial.density_r_cmb;
  if (!(r_icb > 0.0 && r_icb < r_cmb)) {
    throw std::runtime_error(
        "Cowling gravity: could not locate the outer core in the reference "
        "gravity table");
  }
  const auto sample_radius = [&](const int i) {
    return (i + 1.0) / size * radial.range_max * planet_radius;
  };
  constexpr double max_relative_jump = 1e-3;
  for (int i = 0; i + 1 < size; ++i) {
    if (sample_radius(i) <= r_icb || sample_radius(i + 1) >= r_cmb) {
      continue;
    }
    const double scale = std::max(std::abs(density[i]), 1.0);
    if (std::abs(density[i + 1] - density[i]) > max_relative_jump * scale) {
      std::ostringstream message;
      message
          << "Cowling gravity assumes a smooth, neutrally stratified fluid, "
             "but the reference density jumps from "
          << density[i] << " to " << density[i + 1]
          << " kg/m^3 inside the outer core (radius " << sample_radius(i + 1)
          << " m)";
      throw std::runtime_error(message.str());
    }
  }
}

template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::gravity_tag GravityTag>
specfem::assembly::gravity_impl::
    DomainGravity<DimensionTag, MediumTag, GravityTag>::DomainGravity(
        const specfem::datatype::ElementIndexRange &elements,
        const specfem::assembly::mesh<DimensionTag> &mesh,
        const RadialProfile &profile)
    : base_type(elements.size(), mesh.element_grid), element_range(elements) {
  specfem::assembly::gravity_impl::check_profile<MediumTag, GravityTag>(
      profile);

  const auto &grid = mesh.element_grid;
  const auto &coord = mesh.h_coord;
  Kokkos::parallel_for(
      "specfem::assembly::gravity_impl::DomainGravity::init_host_values",
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<4>>(
          { 0, 0, 0, 0 },
          { elements.size(), grid.ngllz, grid.nglly, grid.ngllx }),
      [&, this](const int i, const int iz, const int iy, const int ix) {
        const int ispec = elements(i);
        const vector_type position{ coord(ispec, iz, iy, ix, 0),
                                    coord(ispec, iz, iy, ix, 1),
                                    coord(ispec, iz, iy, ix, 2) };
        this->store_host_values(
            specfem::point::index<DimensionTag, false>(i, iz, iy, ix),
            specfem::assembly::gravity_impl::radial_coefficients<MediumTag,
                                                                 GravityTag>(
                profile, position));
      });
  Kokkos::DefaultHostExecutionSpace().fence();
  this->copy_to_device();
}

specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>::Gravity(
    const specfem::globe::ModelEvaluator &evaluator,
    const specfem::globe::PlanetConstants &planet, const bool ellipticity,
    const specfem::assembly::mesh<dimension> &mesh,
    const specfem::assembly::element_types<dimension> &element_types) {
  const auto radial = evaluator.gravity_tables();
  minus_g_cmb = static_cast<type_real>(radial.minus_g_cmb);
  minus_g_icb = static_cast<type_real>(radial.minus_g_icb);
  rho_top_oc = static_cast<type_real>(radial.rho_top_oc);
  rho_bottom_oc = static_cast<type_real>(radial.rho_bottom_oc);
  if (mesh.nspec > 0 && mesh.h_coord.data() == nullptr) {
    throw std::runtime_error(
        "Gravity setup requires Cartesian GLL coordinates");
  }

  const auto spline = ellipticity
                          ? evaluator.ellipticity_spline()
                          : specfem::globe::ModelEvaluator::EllipticitySpline{};
  const gravity_impl::RadialProfile profile{ radial, planet.r_planet(),
                                             ellipticity ? &spline : nullptr };
  containers = { [&]<typename TagsType>() -> ContainerType<TagsType> {
    return { element_types.get_elements_on_host(TagsType::medium_tag,
                                                TagsType::gravity_tag),
             mesh, profile };
  } };
}

type_real specfem::assembly::Gravity<specfem::element::dimension_tag::dim3>::
    solid_boundary_factor(
        const specfem::element::region_tag solid_region) const {
  switch (solid_region) {
  case specfem::element::region_tag::crust_mantle:
    // The solid normal is opposite to GLOBE's n_top_oc; the two signs cancel
    // in (u . n) n.
    return rho_top_oc * minus_g_cmb;
  case specfem::element::region_tag::inner_core:
    // The solid normal equals GLOBE's n_bottom_oc, and GLOBE subtracts the
    // ICB traction.
    return -rho_bottom_oc * minus_g_icb;
  default:
    throw std::runtime_error(
        "Gravity: the Cowling boundary factor is defined only for the "
        "crust-mantle and inner-core sides of the core boundaries.");
  }
}
