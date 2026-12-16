#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/element.hpp"
#include "specfem/tag_dispatch.hpp"

namespace specfem {
namespace compute {

namespace impl {
/**
 * @brief Store the strain of @p field in the attenuation strain views of the
 *        elements matching @p Tags.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam Tags Attenuating (dimension, medium, property, attenuation) tags
 * @tparam FieldType Simulation field holding the displacement
 * @param assembly Assembly holding the mesh and attenuation containers
 * @param field Field whose displacement gradient is used
 */
template <int NGLL, typename Tags, typename FieldType>
void compute_attenuation_strain(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const FieldType &field);
} // namespace impl

/**
 * @brief Recompute the stored attenuation strain from a displacement field.
 *
 * Overwrites the device strain views of every attenuating element with
 * \f$ \epsilon(u) = \tfrac{1}{2}(\nabla u + \nabla u^T) \f$ of the
 * displacement in @p field, the value the stiffness kernel stores after a
 * step. Memory variables and host mirrors are left unchanged.
 *
 * Only the specfem::attenuation::StrainSource::stored build keeps a strain;
 * call this under `if constexpr` on specfem::attenuation::strain_source.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam DimensionTag Spatial dimension
 * @tparam FieldType Simulation field holding the displacement
 * @param assembly Assembly holding the mesh and attenuation containers
 * @param field Field whose displacement gradient is used
 */
template <int NGLL, specfem::element::dimension_tag DimensionTag,
          typename FieldType>
void compute_attenuation_strain(
    const specfem::assembly::assembly<DimensionTag> &assembly,
    const FieldType &field) {
  specfem::tag_dispatch::for_each(
      specfem::assembly::Attenuation<
          DimensionTag>::attenuation_medium_combinations,
      [&]<typename ElementTags>() {
        impl::compute_attenuation_strain<NGLL, ElementTags>(assembly, field);
      });
}

} // namespace compute
} // namespace specfem
