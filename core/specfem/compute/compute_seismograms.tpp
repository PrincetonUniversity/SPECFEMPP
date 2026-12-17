#pragma once

#include "compute_seismograms.hpp"
#include "impl/compute_seismograms.hpp"
#include "impl/compute_seismograms.tpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/enums.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/tags.hpp"

template <int NGLL, typename Tags>
void specfem::compute::compute_seismograms(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int &isig_step) {
  specfem::tag_dispatch::for_each(
      specfem::tag_dispatch::dimension_set<Tags::dimension_tag>{} *
          MEDIUM_SET(elastic, elastic_psv, elastic_sh, acoustic, poroelastic,
                     elastic_psv_t, elastic_spin) *
          PROPERTY_SET(isotropic, anisotropic, isotropic_cosserat),
      [&]<typename ElementTags>() {
        specfem::compute::impl::compute_seismograms<
            NGLL, specfem::tags::expand<ElementTags, Tags::wavefield_tag>>(
            assembly, isig_step);
      });
}
