#pragma once

#include "specfem/data_access.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/enums.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::assembly {

/**
 * @brief Internally store a 3D SIMD Jacobian matrix accessor.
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
inline void impl_store(const IndexType &index, const ContainerType &container,
                       const PointType &point) {

  using simd = typename PointType::simd;
  using mask_type = typename simd::mask_type;
  using tag_type = typename simd::tag_type;

  constexpr static bool store_jacobian = PointType::store_jacobian;

  const std::size_t _index =
      container.xix.offset(index.ispec, index.iz, index.iy, index.ix);
  const auto mask = index.template get_mask<simd>();

  if constexpr (on_device) {
    Kokkos::Experimental::simd_partial_store(
        point.xix(), &container.xix.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiy);
    Kokkos::Experimental::simd_partial_store(
        point.xiy(), &container.xiy.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiz);
    Kokkos::Experimental::simd_partial_store(
        point.xiz(), &container.xiz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etax);
    Kokkos::Experimental::simd_partial_store(
        point.etax(), &container.etax.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etay);
    Kokkos::Experimental::simd_partial_store(
        point.etay(), &container.etay.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etaz);
    Kokkos::Experimental::simd_partial_store(
        point.etaz(), &container.etaz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammax);
    Kokkos::Experimental::simd_partial_store(
        point.gammax(), &container.gammax.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammay);
    Kokkos::Experimental::simd_partial_store(
        point.gammay(), &container.gammay.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammaz);
    Kokkos::Experimental::simd_partial_store(
        point.gammaz(), &container.gammaz.at_offset(_index), mask, tag_type());
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.jacobian);
      Kokkos::Experimental::simd_partial_store(
          point.jacobian(), &container.jacobian.at_offset(_index), mask,
          tag_type());
    }
  } else {
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xix);
    Kokkos::Experimental::simd_partial_store(
        point.xix(), &container.h_xix.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiy);
    Kokkos::Experimental::simd_partial_store(
        point.xiy(), &container.h_xiy.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiz);
    Kokkos::Experimental::simd_partial_store(
        point.xiz(), &container.h_xiz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etax);
    Kokkos::Experimental::simd_partial_store(
        point.etax(), &container.h_etax.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etay);
    Kokkos::Experimental::simd_partial_store(
        point.etay(), &container.h_etay.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etaz);
    Kokkos::Experimental::simd_partial_store(
        point.etaz(), &container.h_etaz.at_offset(_index), mask, tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammax);
    Kokkos::Experimental::simd_partial_store(
        point.gammax(), &container.h_gammax.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammay);
    Kokkos::Experimental::simd_partial_store(
        point.gammay(), &container.h_gammay.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammaz);
    Kokkos::Experimental::simd_partial_store(
        point.gammaz(), &container.h_gammaz.at_offset(_index), mask,
        tag_type());
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.h_jacobian);
      Kokkos::Experimental::simd_partial_store(
          point.jacobian(), &container.h_jacobian.at_offset(_index), mask,
          tag_type());
    }
  }
}

/**
 * @brief Internally store a 3D scalar Jacobian matrix accessor.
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
KOKKOS_FORCEINLINE_FUNCTION void impl_store(const PointIndexType &index,
                                            const ContainerType &container,
                                            const PointType &point) {

  constexpr static bool store_jacobian = PointType::store_jacobian;

  const std::size_t _index =
      container.xix.offset(index.ispec, index.iz, index.iy, index.ix);

  if constexpr (on_device) {
    container.xix.at_offset(_index) = point.xix();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiy);
    container.xiy.at_offset(_index) = point.xiy();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.xiz);
    container.xiz.at_offset(_index) = point.xiz();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etax);
    container.etax.at_offset(_index) = point.etax();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etay);
    container.etay.at_offset(_index) = point.etay();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.etaz);
    container.etaz.at_offset(_index) = point.etaz();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammax);
    container.gammax.at_offset(_index) = point.gammax();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammay);
    container.gammay.at_offset(_index) = point.gammay();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.gammaz);
    container.gammaz.at_offset(_index) = point.gammaz();
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.jacobian);
      container.jacobian.at_offset(_index) = point.jacobian();
    }
  } else {
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xix);
    container.h_xix.at_offset(_index) = point.xix();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiy);
    container.h_xiy.at_offset(_index) = point.xiy();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_xiz);
    container.h_xiz.at_offset(_index) = point.xiz();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etax);
    container.h_etax.at_offset(_index) = point.etax();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etay);
    container.h_etay.at_offset(_index) = point.etay();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_etaz);
    container.h_etaz.at_offset(_index) = point.etaz();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammax);
    container.h_gammax.at_offset(_index) = point.gammax();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammay);
    container.h_gammay.at_offset(_index) = point.gammay();
    specfem::experimental::layout::require_same_layout(container.xix,
                                                       container.h_gammaz);
    container.h_gammaz.at_offset(_index) = point.gammaz();
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_same_layout(container.xix,
                                                         container.h_jacobian);
      container.h_jacobian.at_offset(_index) = point.jacobian();
    }
  }
}

} // namespace specfem::assembly
