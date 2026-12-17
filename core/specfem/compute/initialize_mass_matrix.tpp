#pragma once

#include "impl/compute_mass_matrix.hpp"
#include "impl/compute_mass_matrix.tpp"
#include "impl/invert_mass_matrix.hpp"
#include "impl/invert_mass_matrix.tpp"
#include "initialize_mass_matrix.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>

template <int NGLL, typename Tags>
void specfem::compute::compute_mass_matrix(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const type_real &dt) {
  constexpr auto wavefield_tag = Tags::wavefield_tag;
  constexpr auto dimension_tag = Tags::dimension_tag;
  constexpr auto medium_tag = Tags::medium_tag;
  constexpr auto mpi_tag = Tags::mpi_tag;

  specfem::tag_dispatch::for_each(
      specfem::tag_dispatch::dimension_set<dimension_tag>{} *
          specfem::tag_dispatch::medium_set<medium_tag>{} *
          PROPERTY_SET(isotropic, anisotropic, isotropic_cosserat) *
          ATTENUATION_SET(none, constant_isotropic) *
          BOUNDARY_SET(none, acoustic_free_surface, stacey,
                       composite_stacey_dirichlet) *
          specfem::tag_dispatch::wavefield_set<wavefield_tag>{} *
          specfem::tag_dispatch::mpi_set<mpi_tag>{},
      [&]<typename ElementTags>() {
        specfem::compute::impl::compute_mass_matrix<NGLL, ElementTags>(
            dt, assembly);
      });
}

template <int NGLL, typename Tags>
void specfem::compute::invert_mass(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly) {
  specfem::compute::impl::invert_mass_matrix<specfem::tags::Tags<
      Tags::dimension_tag, Tags::wavefield_tag, Tags::medium_tag>>(assembly);
}
