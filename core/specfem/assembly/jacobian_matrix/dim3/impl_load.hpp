#pragma once

#include "specfem/data_access.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/enums.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::assembly {

/**
 * @brief Internally load a 3D SIMD Jacobian matrix accessor.
 *
 * This is an internal implementation detail and is not part of the public API.
 */
template <
    bool on_device, typename IndexType, typename ContainerType,
    typename PointType,
    typename std::enable_if_t<
        specfem::data_access::is_index_type<IndexType>::value &&
            IndexType::dimension_tag == specfem::element::dimension_tag::dim3 &&
            IndexType::using_simd && PointType::simd::using_simd &&
            specfem::data_access::is_jacobian_matrix<ContainerType>::value,
        int> = 0>
KOKKOS_FORCEINLINE_FUNCTION void impl_load(const IndexType &index,
                                           const ContainerType &container,
                                           PointType &point) {

  using simd = typename PointType::simd;
  using mask_type = typename simd::mask_type;
  using tag_type = typename simd::tag_type;

  constexpr static bool load_jacobian = PointType::store_jacobian;

  const std::size_t _index =
      container.xix.offset(index.ispec, index.iz, index.iy, index.ix);
  const auto mask = index.template get_mask<simd>();

  const auto &reference_layout = container.xix.layout();
  if constexpr (on_device) {
    specfem::experimental::layout::require_layout(
        reference_layout, container.xiy, container.xiz, container.etax,
        container.etay, container.etaz, container.gammax, container.gammay,
        container.gammaz);
    point.xix() = Kokkos::Experimental::simd_partial_load(
        &container.xix.at_offset(_index), mask, tag_type());
    point.xiy() = Kokkos::Experimental::simd_partial_load(
        &container.xiy.at_offset(_index), mask, tag_type());
    point.xiz() = Kokkos::Experimental::simd_partial_load(
        &container.xiz.at_offset(_index), mask, tag_type());
    point.etax() = Kokkos::Experimental::simd_partial_load(
        &container.etax.at_offset(_index), mask, tag_type());
    point.etay() = Kokkos::Experimental::simd_partial_load(
        &container.etay.at_offset(_index), mask, tag_type());
    point.etaz() = Kokkos::Experimental::simd_partial_load(
        &container.etaz.at_offset(_index), mask, tag_type());
    point.gammax() = Kokkos::Experimental::simd_partial_load(
        &container.gammax.at_offset(_index), mask, tag_type());
    point.gammay() = Kokkos::Experimental::simd_partial_load(
        &container.gammay.at_offset(_index), mask, tag_type());
    point.gammaz() = Kokkos::Experimental::simd_partial_load(
        &container.gammaz.at_offset(_index), mask, tag_type());
    if constexpr (load_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.jacobian);
      point.jacobian() = Kokkos::Experimental::simd_partial_load(
          &container.jacobian.at_offset(_index), mask, tag_type());
    }
  } else {
    specfem::experimental::layout::require_layout(
        reference_layout, container.h_xix, container.h_xiy, container.h_xiz,
        container.h_etax, container.h_etay, container.h_etaz,
        container.h_gammax, container.h_gammay, container.h_gammaz);
    point.xix() = Kokkos::Experimental::simd_partial_load(
        &container.h_xix.at_offset(_index), mask, tag_type());
    point.xiy() = Kokkos::Experimental::simd_partial_load(
        &container.h_xiy.at_offset(_index), mask, tag_type());
    point.xiz() = Kokkos::Experimental::simd_partial_load(
        &container.h_xiz.at_offset(_index), mask, tag_type());
    point.etax() = Kokkos::Experimental::simd_partial_load(
        &container.h_etax.at_offset(_index), mask, tag_type());
    point.etay() = Kokkos::Experimental::simd_partial_load(
        &container.h_etay.at_offset(_index), mask, tag_type());
    point.etaz() = Kokkos::Experimental::simd_partial_load(
        &container.h_etaz.at_offset(_index), mask, tag_type());
    point.gammax() = Kokkos::Experimental::simd_partial_load(
        &container.h_gammax.at_offset(_index), mask, tag_type());
    point.gammay() = Kokkos::Experimental::simd_partial_load(
        &container.h_gammay.at_offset(_index), mask, tag_type());
    point.gammaz() = Kokkos::Experimental::simd_partial_load(
        &container.h_gammaz.at_offset(_index), mask, tag_type());
    if constexpr (load_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.h_jacobian);
      point.jacobian() = Kokkos::Experimental::simd_partial_load(
          &container.h_jacobian.at_offset(_index), mask, tag_type());
    }
  }
}

/**
 * @brief Internally load a 3D scalar Jacobian matrix accessor.
 *
 * This is an internal implementation detail and is not part of the public API.
 */
template <
    bool on_device, typename PointIndexType, typename ContainerType,
    typename PointType,
    typename std::enable_if_t<
        specfem::data_access::is_index_type<PointIndexType>::value &&
            PointIndexType::dimension_tag ==
                specfem::element::dimension_tag::dim3 &&
            !PointIndexType::using_simd && !PointType::simd::using_simd &&
            specfem::data_access::is_jacobian_matrix<ContainerType>::value,
        int> = 0>
KOKKOS_FORCEINLINE_FUNCTION void impl_load(const PointIndexType &index,
                                           const ContainerType &container,
                                           PointType &point) {

  constexpr static bool load_jacobian = PointType::store_jacobian;

  const std::size_t _index =
      container.xix.offset(index.ispec, index.iz, index.iy, index.ix);

  const auto &reference_layout = container.xix.layout();
  if constexpr (on_device) {
    specfem::experimental::layout::require_layout(
        reference_layout, container.xiy, container.xiz, container.etax,
        container.etay, container.etaz, container.gammax, container.gammay,
        container.gammaz);
    point.xix() = container.xix.at_offset(_index);
    point.xiy() = container.xiy.at_offset(_index);
    point.xiz() = container.xiz.at_offset(_index);
    point.etax() = container.etax.at_offset(_index);
    point.etay() = container.etay.at_offset(_index);
    point.etaz() = container.etaz.at_offset(_index);
    point.gammax() = container.gammax.at_offset(_index);
    point.gammay() = container.gammay.at_offset(_index);
    point.gammaz() = container.gammaz.at_offset(_index);
    if constexpr (load_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.jacobian);
      point.jacobian() = container.jacobian.at_offset(_index);
    }
  } else {
    specfem::experimental::layout::require_layout(
        reference_layout, container.h_xix, container.h_xiy, container.h_xiz,
        container.h_etax, container.h_etay, container.h_etaz,
        container.h_gammax, container.h_gammay, container.h_gammaz);
    point.xix() = container.h_xix.at_offset(_index);
    point.xiy() = container.h_xiy.at_offset(_index);
    point.xiz() = container.h_xiz.at_offset(_index);
    point.etax() = container.h_etax.at_offset(_index);
    point.etay() = container.h_etay.at_offset(_index);
    point.etaz() = container.h_etaz.at_offset(_index);
    point.gammax() = container.h_gammax.at_offset(_index);
    point.gammay() = container.h_gammay.at_offset(_index);
    point.gammaz() = container.h_gammaz.at_offset(_index);
    if constexpr (load_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.h_jacobian);
      point.jacobian() = container.h_jacobian.at_offset(_index);
    }
  }
}

} // namespace specfem::assembly
