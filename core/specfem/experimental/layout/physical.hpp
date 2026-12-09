#pragma once

#include "specfem/experimental/layout/kokkos.hpp"
#include <stdexcept>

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
  using host_mirror_memory_space =
      typename NativeView::host_mirror_type::memory_space;
  // Shares the source when it is already mutable host-mirror storage.
  using host_mirror_type = std::conditional_t<
      std::is_same_v<memory_space, host_mirror_memory_space> &&
          !std::is_const_v<T>,
      layout::View<T, Mapping, KokkosStorage<NativeView>>,
      layout::View<std::remove_const_t<T>, Mapping,
                   KokkosStorage<Kokkos::View<std::remove_const_t<T> *,
                                              host_mirror_memory_space>>>>;
};

template <typename View>
concept PhysicalView = PhysicalRoot<View>::value;

// Every part of a root mapping that two copy operands must agree on, as one
// tree: shape, strides, displacement and logical extents. The compile-time
// constraint and the debug runtime check both walk this tree, so a new part is
// one more element here.
template <typename Mapping>
KOKKOS_INLINE_FUNCTION constexpr auto physical_descriptor(const Mapping &m) {
  const auto logical_extents =
      [&]<std::size_t... I>(std::index_sequence<I...>) {
        return layout::make_tuple(m.template extent<I>()...);
      }(std::make_index_sequence<Mapping::rank()>{});
  return layout::make_tuple(m.shape(), m.strides(), m.displacement(),
                            logical_extents);
}

template <typename View>
using PhysicalDescriptor = std::remove_cvref_t<decltype(physical_descriptor(
    std::declval<const View &>().layout()))>;

// Rejects operands whose descriptors differ in their types: a different
// nesting, or two unequal constants. Pairs with a runtime side stay eligible
// and are checked at runtime in debug builds.
template <typename A, typename B>
inline constexpr bool physical_descriptor_compatible =
    !statically_unequal<PhysicalDescriptor<A>, PhysicalDescriptor<B>>();

template <typename View>
concept MutableRoot =
    PhysicalView<View> && !std::is_const_v<typename View::value_type>;

// Kokkos copies contiguous same-type storage with memcpy and never calls the
// element's copy assignment, so only trivially copyable elements are safe.
template <typename DstView, typename SrcView>
concept PhysicalCopy =
    MutableRoot<DstView> && PhysicalView<SrcView> &&
    std::is_same_v<typename DstView::non_const_value_type,
                   typename SrcView::non_const_value_type> &&
    std::is_trivially_copyable_v<typename SrcView::non_const_value_type> &&
    physical_descriptor_compatible<DstView, SrcView>;

template <typename A, typename B>
constexpr bool equal_physical_tree(const A &a, const B &b) {
  if constexpr (layout::is_tuple_v<A>) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return (equal_physical_tree(layout::get<I>(a), layout::get<I>(b)) && ...);
    }(std::make_index_sequence<layout::tuple_size_v<A>>{});
  } else {
    return integer(a) == integer(b);
  }
}

template <typename DstView, typename SrcView>
void require_physical_descriptor([[maybe_unused]] const DstView &destination,
                                 [[maybe_unused]] const SrcView &source) {
#ifndef NDEBUG
  const auto &a = destination.layout();
  const auto &b = source.layout();
  require(equal_physical_tree(physical_descriptor(a), physical_descriptor(b)) &&
              a.empty() == b.empty() &&
              destination.required_span_size() == source.required_span_size(),
          "layout physical descriptor mismatch");
#endif
}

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
  using Mirror = typename layout_impl::PhysicalRoot<Source>::host_mirror_type;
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
 * @brief Copy the entire physical region between matching root descriptors.
 * @tparam DstView Root with mutable elements. @tparam SrcView Root source.
 * @param destination Exact physical region receiving all elements.
 * @param source Exact physical region with the same descriptor and element
 * type. The element type must be trivially copyable because the copy is
 * byte-wise and never calls the element's copy assignment.
 * @throws std::runtime_error If either operand's native storage has a
 * non-contiguous span.
 *
 * Descriptor equality compares logical extents, shape/stride hierarchies and
 * values, and full physical spans. Mismatched compile-time values fail
 * compilation. Runtime mismatches are diagnosed only in debug builds and are
 * undefined behavior in release builds. Complete producer
 * work before copying. Borrowed storage must outlive related asynchronous work.
 * Both operands require Kokkos-backed storage; wrap raw pointers in unmanaged
 * Kokkos views tagged with their memory space. Partial overlaps follow native
 * Kokkos preconditions.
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
