#pragma once

#include "specfem/element/attributes.hpp"
#include "specfem/medium/dim2/elastic/isotropic/attenuation.hpp"
#include "specfem/medium/dim3/elastic/isotropic/attenuation.hpp"
#include <Kokkos_Core.hpp>

namespace specfem {
namespace medium_physics {

/**
 * @brief No-op: attenuation_tag::none, non-elastic, or non-isotropic.
 */
template <typename Tags, typename IndexType, typename GradientPackType,
          typename AttenuationContainer,
          std::enable_if_t<Tags::attenuation_tag ==
                               specfem::element::attenuation_tag::none,
                           int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_attenuation(const IndexType &index,
                    specfem::point::stress<Tags> &point_stress,
                    const GradientPackType &grad_pack,
                    const AttenuationContainer &attenuation) {}

/**
 * @brief Active attenuation update: elastic + isotropic + any attenuation.
 *
 * Delegates to the medium-specific impl_compute_attenuation.
 */
template <typename Tags, typename IndexType, typename GradientPackType,
          typename AttenuationContainer,
          std::enable_if_t<Tags::attenuation_tag !=
                               specfem::element::attenuation_tag::none,
                           int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_attenuation(const IndexType &index,
                    specfem::point::stress<Tags> &point_stress,
                    const GradientPackType &grad_pack,
                    const AttenuationContainer &attenuation) {
  specfem::medium_physics::impl_compute_attenuation<Tags>(
      index, point_stress, grad_pack, attenuation);
}

/**
 * @brief Overwrite the stored attenuation strain at a GLL point with the
 *        symmetrised strain of @p displacement_gradient.
 *
 * Memory variables are left unchanged. The container only stores whole point
 * states, so they are loaded and written back as they are.
 *
 * @tparam Tags Element tags of an attenuating medium
 * @tparam IndexType Point index type
 * @tparam AttenuationContainer Assembly attenuation container
 * @param index GLL point index
 * @param displacement_gradient Displacement gradient at the point
 * @param attenuation Assembly attenuation container
 */
template <typename Tags, typename IndexType, typename AttenuationContainer,
          std::enable_if_t<Tags::attenuation_tag !=
                               specfem::element::attenuation_tag::none,
                           int> = 0>
KOKKOS_INLINE_FUNCTION void compute_attenuation_strain(
    const IndexType &index,
    const specfem::point::field_derivatives<Tags> &displacement_gradient,
    const AttenuationContainer &attenuation) {
  using PointAttenuationType =
      specfem::point::attenuation<Tags::dimension_tag, Tags::medium_tag,
                                  Tags::attenuation_tag, Tags::using_simd>;

  PointAttenuationType point_attenuation;
  specfem::assembly::load_on_device<PointAttenuationType, IndexType,
                                    Tags::property_tag>(index, attenuation,
                                                        point_attenuation);
  specfem::medium_physics::impl_assign_strain<Tags>(point_attenuation,
                                                    displacement_gradient);
  specfem::assembly::store_on_device<PointAttenuationType, IndexType,
                                     Tags::property_tag>(index, attenuation,
                                                         point_attenuation);
}

} // namespace medium_physics
} // namespace specfem
