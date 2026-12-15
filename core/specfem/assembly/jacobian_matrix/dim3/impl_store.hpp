#pragma once

#include "specfem/data_access.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/enums.hpp"
#include "specfem/experimental/layout/physical.hpp"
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

  const auto &reference_layout = container.xix.layout();
  if constexpr (on_device) {
    specfem::experimental::layout::require_layout(
        reference_layout, container.xiy, container.xiz, container.etax,
        container.etay, container.etaz, container.gammax, container.gammay,
        container.gammaz);
    Kokkos::Experimental::simd_partial_store(
        point.xix(), &container.xix.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.xiy(), &container.xiy.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.xiz(), &container.xiz.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etax(), &container.etax.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etay(), &container.etay.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etaz(), &container.etaz.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammax(), &container.gammax.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammay(), &container.gammay.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammaz(), &container.gammaz.at_offset(_index), mask, tag_type());
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.jacobian);
      Kokkos::Experimental::simd_partial_store(
          point.jacobian(), &container.jacobian.at_offset(_index), mask,
          tag_type());
    }
  } else {
    specfem::experimental::layout::require_layout(
        reference_layout, container.h_xix, container.h_xiy, container.h_xiz,
        container.h_etax, container.h_etay, container.h_etaz,
        container.h_gammax, container.h_gammay, container.h_gammaz);
    Kokkos::Experimental::simd_partial_store(
        point.xix(), &container.h_xix.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.xiy(), &container.h_xiy.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.xiz(), &container.h_xiz.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etax(), &container.h_etax.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etay(), &container.h_etay.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.etaz(), &container.h_etaz.at_offset(_index), mask, tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammax(), &container.h_gammax.at_offset(_index), mask,
        tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammay(), &container.h_gammay.at_offset(_index), mask,
        tag_type());
    Kokkos::Experimental::simd_partial_store(
        point.gammaz(), &container.h_gammaz.at_offset(_index), mask,
        tag_type());
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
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

  const auto &reference_layout = container.xix.layout();
  if constexpr (on_device) {
    specfem::experimental::layout::require_layout(
        reference_layout, container.xiy, container.xiz, container.etax,
        container.etay, container.etaz, container.gammax, container.gammay,
        container.gammaz);
    container.xix.at_offset(_index) = point.xix();
    container.xiy.at_offset(_index) = point.xiy();
    container.xiz.at_offset(_index) = point.xiz();
    container.etax.at_offset(_index) = point.etax();
    container.etay.at_offset(_index) = point.etay();
    container.etaz.at_offset(_index) = point.etaz();
    container.gammax.at_offset(_index) = point.gammax();
    container.gammay.at_offset(_index) = point.gammay();
    container.gammaz.at_offset(_index) = point.gammaz();
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.jacobian);
      container.jacobian.at_offset(_index) = point.jacobian();
    }
  } else {
    specfem::experimental::layout::require_layout(
        reference_layout, container.h_xix, container.h_xiy, container.h_xiz,
        container.h_etax, container.h_etay, container.h_etaz,
        container.h_gammax, container.h_gammay, container.h_gammaz);
    container.h_xix.at_offset(_index) = point.xix();
    container.h_xiy.at_offset(_index) = point.xiy();
    container.h_xiz.at_offset(_index) = point.xiz();
    container.h_etax.at_offset(_index) = point.etax();
    container.h_etay.at_offset(_index) = point.etay();
    container.h_etaz.at_offset(_index) = point.etaz();
    container.h_gammax.at_offset(_index) = point.gammax();
    container.h_gammay.at_offset(_index) = point.gammay();
    container.h_gammaz.at_offset(_index) = point.gammaz();
    if constexpr (store_jacobian) {
      specfem::experimental::layout::require_layout(reference_layout,
                                                    container.h_jacobian);
      container.h_jacobian.at_offset(_index) = point.jacobian();
    }
  }
}

} // namespace specfem::assembly
