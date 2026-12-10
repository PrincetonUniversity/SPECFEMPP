#pragma once

#include "specfem/data_access.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/enums.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::assembly {

/**
 * @brief Internally store a 2D SIMD Jacobian matrix accessor.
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
inline void impl_store(const IndexType &index, const ContainerType &derivatives,
                       const PointType &jacobian_matrix) {

  const int ispec = index.ispec;
  const int nspec = derivatives.nspec;
  const int iz = index.iz;
  const int ix = index.ix;

  constexpr static bool StoreJacobian = PointType::store_jacobian;

  using simd = typename PointType::simd;
  using mask_type = typename simd::mask_type;
  using tag_type = typename simd::tag_type;

  const auto mask = index.template get_mask<simd>();

  const std::size_t _index = derivatives.xix.offset(ispec, iz, ix);

  if constexpr (on_device) {
    Kokkos::Experimental::simd_partial_store(jacobian_matrix.xix(),
                                             &derivatives.xix.at_offset(_index),
                                             mask, tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.gammax);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.gammax(), &derivatives.gammax.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.xiz);
    Kokkos::Experimental::simd_partial_store(jacobian_matrix.xiz(),
                                             &derivatives.xiz.at_offset(_index),
                                             mask, tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.gammaz);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.gammaz(), &derivatives.gammaz.at_offset(_index), mask,
        tag_type());
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                         derivatives.jacobian);
      Kokkos::Experimental::simd_partial_store(
          jacobian_matrix.jacobian(), &derivatives.jacobian.at_offset(_index),
          mask, tag_type());
    }
  } else {
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_xix);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.xix(), &derivatives.h_xix.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_gammax);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.gammax(), &derivatives.h_gammax.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_xiz);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.xiz(), &derivatives.h_xiz.at_offset(_index), mask,
        tag_type());
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_gammaz);
    Kokkos::Experimental::simd_partial_store(
        jacobian_matrix.gammaz(), &derivatives.h_gammaz.at_offset(_index), mask,
        tag_type());
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(
          derivatives.xix, derivatives.h_jacobian);
      Kokkos::Experimental::simd_partial_store(
          jacobian_matrix.jacobian(), &derivatives.h_jacobian.at_offset(_index),
          mask, tag_type());
    }
  }
}

/**
 * @brief Internally store a 2D scalar Jacobian matrix accessor.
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
inline void impl_store(const IndexType &index, const ContainerType &derivatives,
                       const PointType &jacobian_matrix) {

  const int ispec = index.ispec;
  const int iz = index.iz;
  const int ix = index.ix;

  constexpr static bool StoreJacobian = PointType::store_jacobian;

  const std::size_t _index = derivatives.xix.offset(ispec, iz, ix);

  if constexpr (on_device) {
    derivatives.xix.at_offset(_index) = jacobian_matrix.xix();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.gammax);
    derivatives.gammax.at_offset(_index) = jacobian_matrix.gammax();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.xiz);
    derivatives.xiz.at_offset(_index) = jacobian_matrix.xiz();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.gammaz);
    derivatives.gammaz.at_offset(_index) = jacobian_matrix.gammaz();
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                         derivatives.jacobian);
      derivatives.jacobian.at_offset(_index) = jacobian_matrix.jacobian();
    }
  } else {
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_xix);
    derivatives.h_xix.at_offset(_index) = jacobian_matrix.xix();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_gammax);
    derivatives.h_gammax.at_offset(_index) = jacobian_matrix.gammax();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_xiz);
    derivatives.h_xiz.at_offset(_index) = jacobian_matrix.xiz();
    specfem::experimental::layout::require_same_layout(derivatives.xix,
                                                       derivatives.h_gammaz);
    derivatives.h_gammaz.at_offset(_index) = jacobian_matrix.gammaz();
    if constexpr (StoreJacobian) {
      specfem::experimental::layout::require_same_layout(
          derivatives.xix, derivatives.h_jacobian);
      derivatives.h_jacobian.at_offset(_index) = jacobian_matrix.jacobian();
    }
  }
}
} // namespace specfem::assembly
