#pragma once

#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <type_traits>

/** @cond */
namespace specfem::datatype::impl {

template <typename Mapping> struct IsDomainLayout : std::false_type {};
template <typename Extents, std::size_t B>
struct IsDomainLayout<specfem::datatype::DomainLayout<Extents, B>>
    : std::true_type {};

// A view whose whole physical allocation is one domain layout: a root over
// Kokkos-backed storage. Transformed and raw-pointer views are excluded.
template <typename View>
concept DomainRoot =
    specfem::experimental::layout_impl::PhysicalView<View> &&
    IsDomainLayout<std::remove_cv_t<typename View::mapping_type>>::value;

} // namespace specfem::datatype::impl
/** @endcond */

namespace specfem::datatype {

/**
 * @brief Element-first field over spectral elements.
 *
 * An alias of the shared hierarchical view over a domain layout, not a
 * separate class. The first extent counts elements. On CPU builds the layout
 * is LayoutLeft, so the element axis has stride 1 and SIMD vectors can start
 * at any element. CUDA and HIP builds tile the element axis by
 * domain_tile_size (32 or 64); host mirrors in those builds keep the tiling.
 *
 * Construct with a label and one extent per axis, or with a label and the
 * layout of an existing field. Physical copies, fills and mirrors use
 * specfem::experimental::layout::deep_copy, fill and create_mirror_view.
 * Raw-offset access uses offset(), at_offset() and require_same_layout().
 *
 * @code
 * namespace hl = specfem::experimental::layout;
 * using V = specfem::datatype::DomainView<float, 3, Kokkos::HostSpace>;
 * V field("field", 7, 3, 2);
 * auto host = hl::create_mirror_view(field);
 * host(6, 1, 0) = 4.0f;
 * hl::deep_copy(field, host);
 * V snapshot("snapshot", field.layout());
 * hl::deep_copy(snapshot, field);
 * const std::size_t offset = field.offset(6, 1, 0);
 * hl::require_same_layout(field, snapshot);
 * snapshot.at_offset(offset) = 5.0f;
 * @endcode
 *
 * Equal ranks give one type whatever the spatial dimension: the 2D vector and
 * the 3D scalar containers are the same type.
 *
 * @tparam T Stored element type.
 * @tparam Rank Number of logical axes, at least one.
 * @tparam MemorySpace Memory space owning the allocation.
 */
template <typename T, std::size_t Rank, typename MemorySpace>
using DomainView = specfem::experimental::layout::ManagedView<
    T, DomainLayout<Kokkos::dextents<std::size_t, Rank>>, MemorySpace>;

/**
 * @brief Rank-1 view of the flat storage of a domain view.
 *
 * Interim support for raw attenuation checkpoints, removed once each
 * checkpoint stores its layout. The result is unmanaged: keep @p view alive
 * while the returned view is in use.
 * @tparam View Root over Kokkos-backed storage whose mapping is a
 * DomainLayout. Transformed views do not compile.
 * @param view Domain view.
 * @return Unmanaged view over every storage entry, including padding.
 */
template <typename View>
  requires impl::DomainRoot<View>
auto storage_view(const View &view) {
  using memory_space =
      typename specfem::experimental::layout_impl::PhysicalRoot<
          View>::memory_space;
  return Kokkos::View<typename View::value_type *, memory_space,
                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
      view.flat_storage().data(), view.required_span_size());
}

/**
 * @brief Element-axis tile width of a domain view's storage.
 *
 * Together with the logical extents, the tile width fixes where every entry
 * sits in the flat storage, so it identifies a raw storage dump. The width
 * comes from the view's own layout: the tile size when it is greater than
 * one, and the element count for untiled LayoutLeft storage, which is one
 * tile spanning every element. Interim support for raw attenuation
 * checkpoints, removed once each checkpoint stores its layout.
 * @tparam View Root over Kokkos-backed storage whose mapping is a
 * DomainLayout. Transformed views do not compile.
 * @param view Domain view.
 * @return Number of elements per storage tile.
 */
template <typename View>
  requires impl::DomainRoot<View>
std::size_t storage_tile_width(const View &view) {
  constexpr std::size_t tile =
      std::remove_cv_t<typename View::mapping_type>::tile_size;
  return tile > 1 ? tile : view.extent(0);
}

} // namespace specfem::datatype
