#pragma once

#include "specfem/experimental/layout/layout.hpp"
#include <string>
#include <type_traits>

/** @cond */
namespace specfem::experimental::layout_impl {

template <typename T> class BorrowedStorage {
public:
  using const_type = BorrowedStorage<const std::remove_const_t<T>>;
  KOKKOS_INLINE_FUNCTION constexpr BorrowedStorage() = default;

  KOKKOS_INLINE_FUNCTION constexpr BorrowedStorage(T *data, std::size_t size)
      : pointer_(data), capacity_(size) {}

  template <typename U>
    requires std::is_convertible_v<U (*)[], T (*)[]>
  KOKKOS_INLINE_FUNCTION constexpr BorrowedStorage(
      const BorrowedStorage<U> &other)
      : pointer_(other.data()), capacity_(other.size()) {}

  KOKKOS_INLINE_FUNCTION constexpr T *data() const { return pointer_; }
  KOKKOS_INLINE_FUNCTION constexpr std::size_t size() const {
    return capacity_;
  }
  KOKKOS_INLINE_FUNCTION constexpr T &access(std::size_t offset) const {
    require(offset < capacity_, "layout flat offset out of bounds");
    return pointer_[offset];
  }
  KOKKOS_INLINE_FUNCTION constexpr T &operator()(std::size_t offset) const {
    return access(offset);
  }

private:
  T *pointer_ = nullptr;
  std::size_t capacity_ = 0;
};

template <typename... Indices>
inline constexpr bool scalar_coordinates_v =
    ((!layout::is_tuple_v<Indices>) && ...);

template <typename Storage>
concept AllocatingStorage =
    requires(const std::string &label, std::size_t count) {
      Storage::allocate(label, count);
    };

struct ViewAccess;

// cute.hpp specializes this for void. Without that header, View::to_cute
// instantiates the primary template and fails with a diagnostic.
template <typename Bridge> struct CuteBridge {
  template <typename View>
  KOKKOS_INLINE_FUNCTION static constexpr void convert(const View &) {
    static_assert(
        !std::is_same_v<Bridge, Bridge>,
        "layout to_cute: include specfem/experimental/layout/cute.hpp "
        "in a CUDA build with SPECFEM_CUTLASS_ROOT");
  }
};

// Base of View that supplies its public host_mirror_type. It is empty here;
// kokkos.hpp defines the member for roots over Kokkos-backed storage, the only
// views with a memory space to mirror from.
template <typename T, typename Mapping, typename Storage>
struct HostMirrorMember {};

} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {

/**
 * @brief Backing storage interpreted through a standalone layout.
 *
 * A view holds only its storage handle and its mapping. Every coordinate
 * query forwards to the mapping. Managed handles retain allocation ownership.
 * Callers retain responsibility for borrowed storage lifetime, memory-space
 * access and asynchronous completion. Const element types remain const;
 * constness of the view object alone does not make its elements const.
 *
 * Roots over managed Kokkos storage also have a public `host_mirror_type`,
 * the type create_mirror_view returns. Borrowed and transformed views have
 * none.
 * @tparam T Element type, possibly const.
 * @tparam Mapping Layout describing valid coordinates and element offsets.
 * @tparam Storage Internal backing handle, borrowed by default.
 */
template <typename T, typename Mapping,
          typename Storage = layout_impl::BorrowedStorage<T>>
class View : public layout_impl::HostMirrorMember<T, Mapping, Storage> {
public:
  using value_type = T;
  using non_const_value_type = std::remove_const_t<T>;
  using mapping_type = Mapping;
  /// Whether this view describes its whole backing region. Any public
  /// transformation produces a derived mapping, which is not a root.
  static constexpr bool is_physical_root =
      !layout_impl::transformed_mapping<std::remove_cv_t<Mapping>>;

  /** @brief Construct an empty handle without allocation.
   *
   * Only views over a root mapping have an empty state. A transformed view is
   * always made from an existing view. */
  KOKKOS_INLINE_FUNCTION View()
    requires layout_impl::default_mapping_v<Mapping>
  = default;

  /** @brief Allocate the span the mapping requires.
   * @param label Kokkos allocation label. @param mapping Exact descriptor. */
  View(const std::string &label, const Mapping &mapping)
    requires layout_impl::AllocatingStorage<Storage>
      : View(Storage::allocate(label, mapping.required_span_size()), mapping) {}

  /** @brief Allocate storage for a mapping built from logical extents.
   *
   * Forwards the extents to the mapping's own extents constructor, so the
   * constraint is whatever that constructor requires.
   * @tparam Indices Integer or integral-constant extent types.
   * @param label Allocation label. @param indices Logical extents. */
  template <typename... Indices>
  View(const std::string &label, Indices... indices)
    requires layout_impl::AllocatingStorage<Storage> &&
             (sizeof...(Indices) > 0) &&
             (layout_impl::ExtentLike<Indices> && ...) &&
             std::is_constructible_v<Mapping, Indices...>
      : View(label, Mapping(indices...)) {}

  /**
   * @brief Associate a borrowed allocation with a mapping.
   * @param data Original backing pointer, null only for an empty mapping.
   * @param capacity Accessible element capacity measured from data.
   * @param mapping Mapping whose required span must fit capacity.
   */
  KOKKOS_INLINE_FUNCTION constexpr View(T *data, std::size_t capacity,
                                        Mapping mapping)
    requires std::is_same_v<Storage, layout_impl::BorrowedStorage<T>>
      : View(Storage{ data, capacity }, mapping) {}

  /**
   * @brief Convert from a view whose elements convert to T, such as a mutable
   * view to a read-only one.
   *
   * Array-pointer convertibility admits added const but rejects
   * derived-to-base conversions, which would break element arithmetic.
   * @tparam U Source element type.
   * @tparam OtherStorage Source backing handle, convertible to Storage.
   * @param other View sharing this mapping type and the same backing storage.
   */
  template <typename U, typename OtherStorage>
    requires(std::is_convertible_v<U (*)[], T (*)[]> &&
             std::is_convertible_v<OtherStorage, Storage>)
  KOKKOS_INLINE_FUNCTION constexpr View(
      const View<U, Mapping, OtherStorage> &other)
      : storage_(other.storage_), layout_(other.layout_) {}

  /** @brief Inspect the mapping. @return Original coordinate layout. */
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr const Mapping &layout() const {
    return layout_;
  }

  /**
   * @brief Access one valid element without changing storage ownership.
   * @tparam Coordinate Coordinate tuple accepted by the layout.
   * @param coordinate Valid logical coordinate.
   * @return Reference preserving element constness.
   */
  template <typename Coordinate>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr T &
  operator()(const Coordinate &coordinate) const
    requires is_tuple_v<Coordinate>
  {
    return storage_.access(offset(coordinate));
  }

  /** @brief Access a valid scalar-indexed coordinate.
   * @tparam Indices Scalar coordinate types. @param indices Logical indices.
   * @return Element reference preserving constness. */
  template <
      typename... Indices,
      std::enable_if_t<layout_impl::scalar_coordinates_v<Indices...>, int> = 0>
  KOKKOS_INLINE_FUNCTION T &operator()(Indices... indices) const {
    return (*this)(layout::make_tuple(indices...));
  }

  /** @brief Coordinate rank. @return Number of top-level modes. */
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t rank() {
    return Mapping::rank();
  }

  /** @brief Inspect a static-axis extent. @tparam I Axis.
   * @return Logical extent, preserving static metadata. */
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION constexpr auto extent() const {
    return layout_.template extent<I>();
  }

  /** @brief Inspect an extent. @param axis Axis. @return Logical extent. */
  KOKKOS_INLINE_FUNCTION std::size_t extent(std::size_t axis) const {
    return layout_impl::runtime_extent(layout_, axis);
  }

  /** @brief Test membership. @tparam Coordinate Tuple type.
   * @param coordinate Coordinate to test. @return Whether access is valid. */
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr bool
  valid(const Coordinate &coordinate) const
    requires is_tuple_v<Coordinate>
  {
    return layout_.valid(coordinate);
  }
  /** @brief Test scalar membership. @tparam Indices Scalar types.
   * @param indices Logical indices. @return Whether access is valid. */
  template <
      typename... Indices,
      std::enable_if_t<layout_impl::scalar_coordinates_v<Indices...>, int> = 0>
  KOKKOS_INLINE_FUNCTION constexpr bool valid(Indices... indices) const {
    return valid(layout::make_tuple(indices...));
  }

  /** @brief Original-pointer-relative offset. @tparam Coordinate Tuple type.
   * @param coordinate Valid coordinate.
   * @return Element offset, as `std::integral_constant<std::size_t, N>` when
   * the mapping and coordinate are fully static, otherwise `std::size_t`.
   * Store the result in `std::size_t` to modify it. */
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  offset(const Coordinate &coordinate) const
    requires is_tuple_v<Coordinate>
  {
    return layout_.offset(coordinate);
  }
  /** @brief Scalar coordinate offset. @tparam Indices Scalar types.
   * @param indices Valid logical indices.
   * @return Element offset, with the same type as the tuple overload. */
  template <
      typename... Indices,
      std::enable_if_t<layout_impl::scalar_coordinates_v<Indices...>, int> = 0>
  KOKKOS_INLINE_FUNCTION constexpr auto offset(Indices... indices) const {
    return offset(layout::make_tuple(indices...));
  }

  /**
   * @brief Access the element at a raw storage offset.
   *
   * Applies an offset computed once with offset() to this view or to another
   * root with an exactly equal layout, without recomputing coordinates.
   * Taking the address of the result gives the storage address used by
   * contiguous SIMD loads and stores. Builds with checks abort when the offset
   * is outside the required span; release builds perform no check.
   * @param offset Storage offset below required_span_size().
   * @return Storage reference preserving element constness.
   */
  [[nodiscard]] KOKKOS_INLINE_FUNCTION decltype(auto)
  at_offset(std::size_t offset) const
    requires is_physical_root
  {
#ifndef NDEBUG
    layout_impl::require(offset < layout_.required_span_size(),
                         "layout raw offset out of bounds");
#endif
    return storage_.access(offset);
  }

  /** @brief Retain flat storage access.
   * @return Backing adapter preserving element constness. */
  KOKKOS_INLINE_FUNCTION auto flat_storage() const {
    if constexpr (std::is_const_v<T>) {
      return typename Storage::const_type(storage_);
    } else {
      return storage_;
    }
  }
  /** @brief Allocation label of managed storage.
   *
   * Exists only for storage that carries a label, such as managed Kokkos
   * storage. Borrowed raw-pointer storage has none.
   * @return Label given when the storage was allocated. */
  [[nodiscard]] std::string label() const
    requires requires(const Storage &storage) { storage.label(); }
  {
    return storage_.label();
  }
  /**
   * @brief Export the view as a CuTe tensor and its valid box.
   *
   * Requires `specfem/experimental/layout/cute.hpp`, which is available only
   * in CUDA builds configured with SPECFEM_CUTLASS_ROOT. Without that include
   * the call fails to compile. See layout::CuteExport for the result.
   * @tparam Bridge Leave as the default. It delays the lookup of the bridge
   * until the call is instantiated.
   * @return layout::CuteExport borrowing this view's storage.
   */
  template <typename Bridge = void>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION auto to_cute() const {
    return layout_impl::CuteBridge<Bridge>::convert(*this);
  }
  /** @brief Declared backing region. @return Number of storage elements. */
  KOKKOS_INLINE_FUNCTION constexpr std::size_t storage_span_size() const {
    return storage_.size();
  }
  /** @brief Span the mapping requires from the backing pointer.
   * @return Mapping requirement, zero for an empty view. */
  KOKKOS_INLINE_FUNCTION constexpr std::size_t required_span_size() const {
    return layout_.required_span_size();
  }

private:
  friend struct layout_impl::ViewAccess;
  template <typename, typename, typename> friend class View;

  KOKKOS_INLINE_FUNCTION constexpr View(const Storage &storage, Mapping mapping)
      : storage_(storage), layout_(mapping) {
    layout_impl::require(layout_.required_span_size() <= storage_.size(),
                         "layout exceeds backing capacity");
    layout_impl::require(storage_.data() != nullptr || layout_.empty(),
                         "layout requires nonnull backing storage");
  }

  // Only layout transformations should rewrap storage. They must establish
  // parent-domain correspondence and retain pointer-relative displacement.
  template <typename NewMapping>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
  rebind_layout(const NewMapping &mapping) const {
    return View<T, NewMapping, Storage>(storage_, mapping);
  }

  Storage storage_{};
  Mapping layout_{};
};

/**
 * @brief Deduce a borrowed view without allocating or copying elements.
 * @tparam T Backing element type, possibly const.
 * @tparam Mapping Layout type.
 * @param data Original backing pointer in caller-accessible memory.
 * @param capacity Number of accessible elements, including allocation padding.
 * @param mapping Coordinate mapping with required span no greater than
 * capacity.
 * @return Borrowed view retaining the pointer and capacity.
 */
template <typename T, typename Mapping>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
make_view(T *data, std::size_t capacity, const Mapping &mapping) {
  return View<T, Mapping>(data, capacity, mapping);
}

/**
 * @brief Return the exact valid box of a view without accessing its storage.
 * @tparam T View element type.
 * @tparam Mapping Mapping type with a certified interval rule.
 * @tparam Storage Backing handle type.
 * @param view View to query.
 * @return An aggregate with `begin` and `end` tuples of std::size_t, one
 * half-open interval per top-level mode.
 */
template <typename T, typename Mapping, typename Storage>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
valid_intervals(const View<T, Mapping, Storage> &view) {
  return valid_intervals(view.layout());
}

} // namespace specfem::experimental::layout

/** @cond */
namespace specfem::experimental::layout_impl {

// Views are recognised by type only, never by their members, so a mapping that
// happens to expose layout() is still a mapping.
template <typename T> struct ViewTraits {
  static constexpr bool is_view = false;
};

template <typename T, typename Mapping, typename Storage>
struct ViewTraits<layout::View<T, Mapping, Storage>> {
  static constexpr bool is_view = true;
};

// The single propagation operation shared by future layout transformations.
struct ViewAccess {
  template <typename T, typename Storage, typename Mapping>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr auto
  make_view(const Storage &storage, const Mapping &mapping) {
    return layout::View<T, Mapping, Storage>(storage, mapping);
  }

  template <typename View, typename Mapping>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr auto
  rebind_layout(const View &view, const Mapping &mapping) {
    return view.rebind_layout(mapping);
  }
};

} // namespace specfem::experimental::layout_impl
/** @endcond */
