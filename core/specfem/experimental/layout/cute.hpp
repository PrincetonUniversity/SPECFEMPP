#pragma once

#include "specfem/experimental/layout/view.hpp"

// cmake/cute.cmake defines SPECFEM_ENABLE_CUTE only for targets that link
// specfem::cute, which exists only in CUDA builds.
#if !defined(SPECFEM_ENABLE_CUTE)
#error "CuTe support requires a CUDA build with SPECFEM_CUTLASS_ROOT"
#else

#include <cute/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace specfem::experimental::layout {

/**
 * @brief CuTe tensor over a view's envelope and the valid box within it.
 *
 * View::to_cute() returns this aggregate. It borrows the view's storage, keeps
 * element constness and copies only metadata. The caller keeps the allocation
 * alive until asynchronous work completes and dereferences the tensor only in
 * a memory space that can access it.
 *
 * Padding is part of the envelope, so only coordinates inside the box are
 * valid. For each mode `m`, a scalar coordinate `c` with
 * `get<m>(begin) <= c < get<m>(end)` is valid; coordinates use
 * first-leaf-fastest order, which CuTe also uses. When any `begin` equals its
 * `end` the view is empty: the pointer is null, every runtime shape and stride
 * leaf is zero, static leaves keep their values and every interval is
 * `[0, 0)`. Do not dereference the tensor in that case. A value-initialized
 * export has the same empty form.
 *
 * Runtime shape leaves and the box endpoints are `int`. Exports on the host
 * always check that every top-level mode extent fits in `int`, so coordinates
 * within a mode do too; device exports check it only in debug builds. Runtime
 * strides are `int64_t`, so offsets past `INT_MAX` stay exact. `cute::size` of
 * the whole tensor can still exceed `int`, so iterate the box mode by mode.
 * An empty export skips the extent check and keeps its static leaves, so never
 * take `cute::size` of it.
 * @tparam Tensor CuTe tensor type with a global-memory pointer.
 * @tparam Interval `cute::tuple` of `int`, one entry per top-level mode.
 */
template <typename Tensor, typename Interval> struct CuteExport {
  Tensor tensor{};  ///< Envelope tensor; never dereferenced if a box is empty.
  Interval begin{}; ///< Inclusive start of each mode.
  Interval end{};   ///< Exclusive end of each mode.
};

} // namespace specfem::experimental::layout

/** @cond */
namespace specfem::experimental::layout_impl {

template <typename T> struct HasEmptyTuple {
  static constexpr bool value = false;
};
template <typename... Values> struct HasEmptyTuple<Tuple<Values...>> {
  static constexpr bool value =
      sizeof...(Values) == 0 || (HasEmptyTuple<Values>::value || ...);
};

inline constexpr std::size_t cute_int_max =
    static_cast<std::size_t>(std::numeric_limits<int>::max());
inline constexpr std::size_t cute_int64_max =
    static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());

// Narrowing a mode extent silently would corrupt addresses, and the check costs
// one comparison per mode per export, so it runs in every host build. Device
// exports keep the debug-only policy of the rest of the module.
KOKKOS_INLINE_FUNCTION void require_export(bool condition,
                                           const char *message) {
  KOKKOS_IF_ON_HOST((if (!condition) { Kokkos::abort(message); }))
  KOKKOS_IF_ON_DEVICE((require(condition, message);))
}

// Static leaves become cute::Int, or a 64-bit cute::C for a static stride past
// INT_MAX. Runtime shape leaves become int and runtime strides int64_t, or zero
// when the view is empty.
template <bool IsStride, typename Leaf>
KOKKOS_INLINE_FUNCTION auto cute_leaf(const Leaf &leaf, bool empty) {
  if constexpr (Constant<Leaf>) {
    if constexpr (IsStride && std::cmp_greater(Leaf::value, cute_int_max)) {
      static_assert(std::cmp_less_equal(Leaf::value, cute_int64_max),
                    "layout to_cute: static stride leaf exceeds int64 range");
      return cute::C<static_cast<std::int64_t>(Leaf::value)>{};
    } else {
      static_assert(IsStride || std::cmp_less_equal(Leaf::value, cute_int_max),
                    "layout to_cute: static shape leaf exceeds int range");
      return cute::Int<static_cast<int>(Leaf::value)>{};
    }
  } else if constexpr (IsStride) {
    const std::size_t value = empty ? 0 : integer(leaf);
    require(value <= cute_int64_max,
            "layout to_cute: runtime stride exceeds int64 range");
    return static_cast<std::int64_t>(value);
  } else {
    // A nonempty view has no zero leaf, so require_mode_extents bounds every
    // shape leaf and every box endpoint by its mode extent.
    return static_cast<int>(empty ? 0 : integer(leaf));
  }
}

template <bool IsStride, typename Tree>
KOKKOS_INLINE_FUNCTION auto cute_tree(const Tree &tree, bool empty) {
  if constexpr (TupleTraits<Tree>::is_tuple) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return cute::make_tuple(
          cute_tree<IsStride>(tuple_get<I>(tree), empty)...);
    }(tuple_indices<Tree>);
  } else {
    return cute_leaf<IsStride>(tree, empty);
  }
}

template <typename Shape, std::size_t... I>
KOKKOS_INLINE_FUNCTION void require_mode_extents(const Shape &shape,
                                                 std::index_sequence<I...>) {
  (require_export(extent(tuple_get<I>(shape)) <= cute_int_max,
                  "layout to_cute: mode extent exceeds int range"),
   ...);
}

template <> struct CuteBridge<void> {
  template <typename View>
  KOKKOS_INLINE_FUNCTION static auto convert(const View &view) {
    const auto &mapping = view.layout();
    using Shape = std::remove_cvref_t<decltype(mapping.shape())>;
    if constexpr (View::rank() == 0) {
      static_assert(View::rank() > 0,
                    "layout to_cute: rank zero is unsupported");
    } else if constexpr (HasEmptyTuple<Shape>::value) {
      static_assert(!HasEmptyTuple<Shape>::value,
                    "layout to_cute: empty tuple mode is unsupported");
    } else {
      const auto box = layout::valid_intervals(view);
      const bool empty = mapping.empty();
      const std::size_t displacement = integer(mapping.displacement());
      if (!empty) {
        require_mode_extents(mapping.shape(), tuple_indices<Shape>);
        if (checks_enabled()) {
          require(add(displacement, span(mapping.shape(), mapping.strides())) <=
                      view.storage_span_size(),
                  "layout to_cute: envelope exceeds backing capacity");
        }
      }
      const auto data = view.flat_storage().data();
      const auto pointer = empty ? nullptr : data + displacement;
      const auto tensor = cute::make_tensor(
          cute::make_gmem_ptr(pointer),
          cute::make_layout(cute_tree<false>(mapping.shape(), empty),
                            cute_tree<true>(mapping.strides(), empty)));
      const auto begin = cute_tree<false>(box.begin, empty);
      const auto end = cute_tree<false>(box.end, empty);
      return layout::CuteExport<std::remove_cv_t<decltype(tensor)>,
                                std::remove_cv_t<decltype(begin)>>{ tensor,
                                                                    begin,
                                                                    end };
    }
  }
};

} // namespace specfem::experimental::layout_impl
/** @endcond */

#endif
