#pragma once

#include "specfem/experimental/layout/layout.hpp"
#include <span>
#include <utility>

/** @cond */
namespace specfem::experimental::layout_impl {
template <std::size_t I, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto domain_extent(const Extents &extents) {
  if constexpr (Extents::static_extent(I) != std::dynamic_extent) {
    return layout::c<Extents::static_extent(I)>;
  } else {
    return std::size_t(extents.extent(I));
  }
}

template <typename Extents, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr auto
domain_extents(const Extents &extents, std::index_sequence<I...>) {
  return layout::make_tuple(domain_extent<I>(extents)...);
}
} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {
/**
 * @brief Backend storage tile size for domain layouts.
 *
 * Deliberately independent of specfem::parallel_configuration so this module
 * depends only on Kokkos. The production DomainView alias must assert that the
 * two agree (storage_chunk_size on CUDA and HIP, one elsewhere); see
 * https://github.com/PrincetonUniversity/SPECFEMPP/issues/2285.
 */
#if defined(KOKKOS_ENABLE_CUDA)
inline constexpr std::size_t domain_tile_size = 32;
#elif defined(KOKKOS_ENABLE_HIP)
inline constexpr std::size_t domain_tile_size = 64;
#else
inline constexpr std::size_t domain_tile_size = 1;
#endif

/**
 * @brief Construct Left storage, optionally tiling the first logical axis.
 * @tparam B Positive storage tile size, defaulting to the backend tile size.
 * Explicit one selects ordinary LayoutLeft.
 * @tparam Extents Tuple of logical scalar extents or an mdspan extents type.
 * @param extents Logical extents, with static values retained.
 * @return Shared Layout with physical envelope and logical bounds.
 */
template <std::size_t B = domain_tile_size, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto
make_domain_layout(const Extents &extents) {
  static_assert(B > 0, "layout storage tile size must be positive");
  if constexpr (!is_tuple_v<Extents>) {
    return make_domain_layout<B>(layout_impl::domain_extents(
        extents, std::make_index_sequence<Extents::rank()>{}));
  } else {
    static_assert(tuple_size_v<Extents> > 0,
                  "domain layout requires positive rank");
    layout_impl::validate_leaves(extents);
    const bool empty = layout_impl::has_zero(extents);
    const auto shape = layout_impl::domain_shape<B>(extents);
    const auto strides = layout_impl::domain_strides_of<B>(extents, empty);
    if constexpr (B == 1) {
      return make_layout(shape, strides);
    } else {
      return make_layout(shape, strides, extents);
    }
  }
}

/** @brief Backend domain mapping expressed by the shared Layout.
 * @tparam Extents Logical extents type.
 * @tparam B Storage tile size, independent of execution chunks. */
template <typename Extents, std::size_t B = domain_tile_size>
using DomainLayout = decltype(make_domain_layout<B>(std::declval<Extents>()));
} // namespace specfem::experimental::layout
