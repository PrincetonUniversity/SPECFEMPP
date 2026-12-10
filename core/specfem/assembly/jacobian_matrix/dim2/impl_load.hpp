#pragma once

#include "specfem/data_access.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/enums.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::assembly {

/**
 * @brief Internally load a 2D SIMD Jacobian matrix accessor.
 *
 * This is an internal implementation detail and is not part of the public API.
 */
template <
    bool on_device, typename IndexType, typename ContainerType,
    typename PointType,
    typename std::enable_if_t<
        specfem::data_access::is_index_type<IndexType>::value &&
            IndexType::dimension_tag == specfem::element::dimension_tag::dim2 &&
            IndexType::using_simd && PointType::simd::using_simd &&
            specfem::data_access::is_jacobian_matrix<ContainerType>::value,
        int> = 0>
KOKKOS_FORCEINLINE_FUNCTION void impl_load(const IndexType &index,
                                           const ContainerType &container,
                                           PointType &point) {

  const int ispec = index.ispec;
  const int iz = index.iz;
  const int ix = index.ix;

  using simd = typename PointType::simd;
  using mask_type = typename simd::mask_type;
  using tag_type = typename simd::tag_type;

  constexpr static bool StoreJacobian = PointType::store_jacobian;

  const std::size_t _index = container.xix.offset(ispec, iz, ix);

  const auto mask = index.template get_mask<simd>();

  if constexpr (on_device) {
    point.xix() = Kokkos::Experimental::simd_partial_load(
        &container.xix.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammax);
    point.gammax() = Kokkos::Experimental::simd_partial_load(
        &container.gammax.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiz);
    point.xiz() = Kokkos::Experimental::simd_partial_load(
        &container.xiz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammaz);
    point.gammaz() = Kokkos::Experimental::simd_partial_load(
        &container.gammaz.at_offset(_index), mask, tag_type());
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.jacobian);
      point.jacobian() = Kokkos::Experimental::simd_partial_load(
          &container.jacobian.at_offset(_index), mask, tag_type());
    }
  } else {
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xix);
    point.xix() = Kokkos::Experimental::simd_partial_load(
        &container.h_xix.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammax);
    point.gammax() = Kokkos::Experimental::simd_partial_load(
        &container.h_gammax.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiz);
    point.xiz() = Kokkos::Experimental::simd_partial_load(
        &container.h_xiz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammaz);
    point.gammaz() = Kokkos::Experimental::simd_partial_load(
        &container.h_gammaz.at_offset(_index), mask, tag_type());
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.h_jacobian);
      point.jacobian() = Kokkos::Experimental::simd_partial_load(
          &container.h_jacobian.at_offset(_index), mask, tag_type());
    }
  }
}

/**
 * @brief Internally load a 2D scalar Jacobian matrix accessor.
 *
 * This is an internal implementation detail and is not part of the public API.
 */
template <
    bool on_device, typename IndexType, typename ContainerType,
    typename PointType,
    typename std::enable_if_t<
        specfem::data_access::is_index_type<IndexType>::value &&
            IndexType::dimension_tag == specfem::element::dimension_tag::dim2 &&
            !IndexType::using_simd && !PointType::simd::using_simd &&
            specfem::data_access::is_jacobian_matrix<ContainerType>::value,
        int> = 0>
KOKKOS_FORCEINLINE_FUNCTION void impl_load(const IndexType &index,
                                           const ContainerType &container,
                                           PointType &point) {

  const int ispec = index.ispec;
  const int iz = index.iz;
  const int ix = index.ix;

  constexpr static bool StoreJacobian = PointType::store_jacobian;

  const std::size_t _index = container.xix.offset(ispec, iz, ix);

  if constexpr (on_device) {
    point.xix() = container.xix.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammax);
    point.gammax() = container.gammax.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiz);
    point.xiz() = container.xiz.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammaz);
    point.gammaz() = container.gammaz.at_offset(_index);
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.jacobian);
      point.jacobian() = container.jacobian.at_offset(_index);
    }
  } else {
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xix);
    point.xix() = container.h_xix.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammax);
    point.gammax() = container.h_gammax.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiz);
    point.xiz() = container.h_xiz.at_offset(_index);
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammaz);
    point.gammaz() = container.h_gammaz.at_offset(_index);
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.h_jacobian);
      point.jacobian() = container.h_jacobian.at_offset(_index);
    }
  }
}

} // namespace specfem::assembly
