#pragma once

#include "specfem/experimental/layout/descriptor.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include <stdexcept>
#include <string>

/** @cond */
namespace specfem::experimental::layout_impl {

// Physical operations need the storage's memory space. Only Kokkos-backed
// storage knows it, so raw-pointer views are not eligible.
template <typename T> struct PhysicalRoot : std::false_type {};
template <typename T, typename Mapping, typename NativeView>
struct PhysicalRoot<layout::View<T, Mapping, KokkosStorage<NativeView>>>
    : std::bool_constant<layout::View<
          T, Mapping, KokkosStorage<NativeView>>::is_physical_root> {
  using native_type = NativeView;
  using memory_space = typename NativeView::memory_space;
};

template <typename View>
concept PhysicalView = PhysicalRoot<View>::value;

template <typename View>
concept MutableRoot =
    PhysicalView<View> && !std::is_const_v<typename View::value_type>;

// False only for two constant extents that differ. A runtime extent on either
// side leaves the comparison to the runtime check.
template <typename A, typename B> constexpr bool static_extent_agrees() {
  if constexpr (Constant<A> && Constant<B>) {
    return integer(A{}) == integer(B{});
  } else {
    return true;
  }
}

// Compares the top-level logical extents that are constants on both sides.
// Unequal constants are incompatible whatever the runtime state of the views.
template <typename DstView, typename SrcView>
constexpr bool static_extents_agree() {
  using Dst = std::remove_cv_t<typename DstView::mapping_type>;
  using Src = std::remove_cv_t<typename SrcView::mapping_type>;
  return []<std::size_t... I>(std::index_sequence<I...>) {
    return (static_extent_agrees<
                decltype(std::declval<const Dst &>().template extent<I>()),
                decltype(std::declval<const Src &>().template extent<I>())>() &&
            ...);
  }(std::make_index_sequence<Dst::rank()>{});
}

// Kokkos copies contiguous same-type storage with memcpy and never calls the
// element's copy assignment, so only trivially copyable elements are safe.
template <typename DstView, typename SrcView>
concept PhysicalCopy =
    MutableRoot<DstView> && PhysicalView<SrcView> && DescribableRoot<DstView> &&
    DescribableRoot<SrcView> &&
    std::is_same_v<typename DstView::non_const_value_type,
                   typename SrcView::non_const_value_type> &&
    std::is_trivially_copyable_v<typename SrcView::non_const_value_type> &&
    (DstView::rank() == SrcView::rank()) &&
    static_extents_agree<DstView, SrcView>();

inline const char *layout_mismatch_name(layout::LayoutMismatch mismatch) {
  using enum layout::LayoutMismatch;
  switch (mismatch) {
  case value_kind:
    return "value kind";
  case value_size:
    return "value size";
  case logical_rank:
    return "logical rank";
  case logical_extents:
    return "logical extents";
  case disabled:
    return "disabled flag";
  case empty:
    return "empty flag";
  case displacement:
    return "displacement";
  case span:
    return "span";
  case mode_offsets:
    return "mode offsets";
  }
  return "unknown field";
}

template <typename A, typename B>
KOKKOS_INLINE_FUNCTION constexpr bool equal_physical_tree(const A &a,
                                                          const B &b) {
  if constexpr (layout::is_tuple_v<A>) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return (equal_physical_tree(layout::get<I>(a), layout::get<I>(b)) && ...);
    }(std::make_index_sequence<layout::tuple_size_v<A>>{});
  } else {
    return integer(a) == integer(b);
  }
}

// Exact equality of shape, strides, displacement, logical extents, emptiness
// and physical span.
template <typename A, typename B>
KOKKOS_INLINE_FUNCTION constexpr bool same_physical_descriptor(const A &a,
                                                               const B &b) {
  return equal_physical_tree(physical_descriptor(a), physical_descriptor(b)) &&
         a.empty() == b.empty() &&
         a.required_span_size() == b.required_span_size();
}

// Runs in every build type. A mismatched copy writes the wrong elements, and
// the check is host code that costs far less than the copy.
template <typename DstView, typename SrcView>
void require_physical_descriptor(const DstView &destination,
                                 const SrcView &source) {
  const auto mismatch = layout::first_layout_mismatch(
      layout::describe(destination), layout::describe(source));
  if (mismatch) {
    throw std::runtime_error(
        std::string("layout physical descriptor mismatch: ") +
        layout_mismatch_name(*mismatch));
  }
}

template <typename View, typename Mapping>
concept ViewWithMapping =
    ViewTraits<View>::is_view &&
    std::is_same_v<std::remove_cv_t<typename View::mapping_type>,
                   std::remove_cv_t<Mapping>>;

// Physical operations write [data, data + span). A native view owns every
// element in that range only when its span is contiguous. A strided or sliced
// Kokkos subview also spans parent elements it does not select. This check runs
// in every build type because a violation corrupts memory outside the view.
template <typename View> void require_contiguous_storage(const View &view) {
  const auto &native = view.flat_storage().native;
  if (native.span() != 0 && !native.span_is_contiguous()) {
    throw std::runtime_error(
        "layout physical operation requires a contiguous native span");
  }
}

template <typename View> void require_physical_region(const View &view) {
  require(view.storage_span_size() == view.required_span_size(),
          "layout physical operation requires exact storage span");
  require_contiguous_storage(view);
}

template <typename View> auto physical_storage(const View &view) {
  using Native = Kokkos::View<typename View::value_type *,
                              typename PhysicalRoot<View>::memory_space,
                              Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  return Native(view.flat_storage().data(), view.required_span_size());
}

} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {

/**
 * @brief Check that each view can reuse an offset from the given layout.
 *
 * Debug builds abort if shape, strides, displacement, logical extents,
 * emptiness or physical span differ. Optimized release builds elide the
 * check. Device callable.
 *
 * @tparam Mapping Mapping type that supplies the offset.
 * @tparam Views One or more view types with the same mapping type.
 * @param reference_layout Layout used to compute the offset.
 * @param views Views that reuse the offset.
 */
template <typename Mapping, typename... Views>
  requires(sizeof...(Views) > 0 &&
           (layout_impl::ViewWithMapping<Views, Mapping> && ...))
KOKKOS_INLINE_FUNCTION void
require_layout([[maybe_unused]] const Mapping &reference_layout,
               [[maybe_unused]] const Views &...views) {
#ifndef NDEBUG
  layout_impl::require((layout_impl::same_physical_descriptor(reference_layout,
                                                              views.layout()) &&
                        ...),
                       "layout mismatch at a raw offset site");
#endif
}

/**
 * @brief Require two views to have exactly equal layouts before they share a
 * raw offset.
 *
 * Raw-offset sites compute one offset with offset() and apply it with
 * at_offset() to several fields, such as a device root and its host mirror.
 * That is correct only when the layouts are equal, so each site calls this
 * check. Layouts of different types do not compile. Builds with checks abort
 * when shape, strides, displacement, logical extents, emptiness or physical
 * span differ; release builds compile the call to nothing. Device callable.
 * @tparam A First view type. @tparam B Second view type, with the same
 * mapping type and any storage.
 * @param first View whose layout the offset was computed from.
 * @param second View that reuses the offset.
 */
template <typename A, typename B>
  requires layout_impl::ViewTraits<A>::is_view &&
           layout_impl::ViewWithMapping<B, typename A::mapping_type>
KOKKOS_INLINE_FUNCTION void
require_same_layout([[maybe_unused]] const A &first,
                    [[maybe_unused]] const B &second) {
#ifndef NDEBUG
  require_layout(first.layout(), second);
#endif
}

/**
 * @brief Create a mutable host mirror without copying source values.
 * @tparam T Element type. @tparam Mapping Root mapping.
 * @tparam Storage Backing storage.
 * @param source Root representing exactly its full physical allocation.
 * @return Mutable host view, sharing only matching host element storage.
 * @throws std::runtime_error If native storage has a non-contiguous span.
 *
 * Requires Kokkos-backed storage. To borrow a raw pointer, wrap it in an
 * unmanaged Kokkos::View tagged with its memory space. Shared borrowed
 * mirrors retain the caller's lifetime responsibility. Other mirrors allocate
 * without copying. Transformed views are rejected. Runtime span checks run only
 * in debug builds.
 */
template <typename T, typename Mapping, typename Storage>
  requires layout_impl::PhysicalView<View<T, Mapping, Storage>>
auto create_mirror_view(const View<T, Mapping, Storage> &source) {
  layout_impl::require_physical_region(source);
  using Source = View<T, Mapping, Storage>;
  using Mirror = typename Source::host_mirror_type;
  if constexpr (std::is_same_v<Mirror, Source>) {
    return source;
  } else {
    return Mirror("layout_mirror", source.layout());
  }
}

/**
 * @brief Fill every physical element, including padding and holes.
 * @tparam T Mutable element type. @tparam Mapping Root mapping.
 * @tparam Storage Backing storage.
 * @param destination Root representing exactly its full physical allocation.
 * @param value Value assigned to every physical element.
 * @throws std::runtime_error If native storage has a non-contiguous span.
 *
 * Uses default Kokkos completion semantics. Complete producer work first and
 * retain borrowed storage until all related asynchronous work completes.
 * Invalid runtime spans are undefined behavior in release builds. Native
 * storage whose span is not contiguous throws std::runtime_error in every
 * build type.
 */
template <typename T, typename Mapping, typename Storage>
  requires layout_impl::MutableRoot<View<T, Mapping, Storage>>
void fill(const View<T, Mapping, Storage> &destination,
          const std::remove_const_t<T> &value) {
  layout_impl::require_physical_region(destination);
  if (destination.required_span_size() != 0) {
    Kokkos::deep_copy(layout_impl::physical_storage(destination), value);
  }
}

/**
 * @brief Copy the entire physical region between compatible roots.
 * @tparam DstView Root with mutable elements. @tparam SrcView Root source.
 * @param destination Exact physical region receiving all elements.
 * @param source Exact physical region with the same logical rank and underlying
 * element type. The element type must be trivially copyable because the copy is
 * byte-wise and never calls the element's copy assignment.
 * @throws std::runtime_error If either operand's native storage has a
 * non-contiguous span, or if the layouts are incompatible. The message names
 * the first mismatched LayoutMismatch field.
 *
 * Compatibility requires equal logical extents, valid offsets and physical
 * spans, as compatible() defines it for the operands' descriptors. Every
 * build type checks it. Two constant logical extents that differ on the same
 * axis do not compile. Complete producer work before copying. Borrowed
 * storage must outlive related asynchronous work. Both operands require
 * Kokkos-backed storage and a mapping representable by describe(). A root
 * whose mapping defines its own valid() is therefore not copyable, even to a
 * view of the same type, because a descriptor cannot record its holes.
 * Wrap raw pointers in unmanaged Kokkos views tagged with their memory space.
 * Partial overlaps follow native Kokkos preconditions.
 */
template <typename DstView, typename SrcView>
  requires layout_impl::PhysicalCopy<DstView, SrcView>
void deep_copy(const DstView &destination, const SrcView &source) {
  layout_impl::require_physical_region(destination);
  layout_impl::require_physical_region(source);
  layout_impl::require_physical_descriptor(destination, source);
  if (destination.required_span_size() != 0) {
    Kokkos::deep_copy(layout_impl::physical_storage(destination),
                      layout_impl::physical_storage(source));
  }
}

} // namespace specfem::experimental::layout
