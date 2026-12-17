#pragma once

#include "compute_derivatives.hpp"
#include "impl/compute_material_derivatives.hpp"
#include "impl/compute_material_derivatives.tpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/element.hpp"
#include "specfem/setup.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/tags.hpp"

template <int NGLL, typename Tags>
void specfem::compute::compute_derivatives(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const type_real &dt) {
  specfem::tag_dispatch::for_each(
      specfem::tag_dispatch::dimension_set<Tags::dimension_tag>{} *
          MEDIUM_SET(elastic, elastic_psv, elastic_sh, acoustic, poroelastic) *
          PROPERTY_SET(isotropic, anisotropic) *
          ATTENUATION_SET(none, constant_isotropic),
      [&]<typename ElementTags>() {
        specfem::compute::impl::compute_material_derivatives<NGLL, ElementTags>(
            assembly, dt);
      });
}
