#pragma once

#include "specfem/experimental/layout/tuple.hpp"

/** @cond */
namespace specfem::experimental::layout_impl {

struct FullInterval {};
struct RuntimeInterval {
  std::size_t begin = 0;
  std::size_t end = 0;
};
struct OpaqueIntervals {};

// Custom roots can certify an exact box by returning a tuple with one
// FullInterval or RuntimeInterval per mode, in first-leaf-fastest order.
template <typename Object> struct IntervalRule {
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Object &) {
    static_assert(!std::is_same_v<Object, Object>,
                  "layout valid_intervals: root mapping has no interval rule");
    return OpaqueIntervals{};
  }

  template <std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Steps &,
                                                     const Shape &) {
    static_assert(!std::is_same_v<Object, Object>,
                  "layout valid_intervals: mapping step has no interval rule");
    return OpaqueIntervals{};
  }
};

template <typename... Modes>
KOKKOS_INLINE_FUNCTION constexpr auto full_intervals(const Tuple<Modes...> &) {
  return tuple_make((static_cast<void>(sizeof(Modes)), FullInterval{})...);
}

template <typename T>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto extent(const T &tree);
KOKKOS_INLINE_FUNCTION constexpr void require(bool condition,
                                              const char *message);

template <typename Shape>
KOKKOS_INLINE_FUNCTION constexpr RuntimeInterval
resolve_interval(const Shape &shape, FullInterval) {
  return { 0, extent(shape) };
}

template <typename Shape>
KOKKOS_INLINE_FUNCTION constexpr RuntimeInterval
resolve_interval(const Shape &shape, RuntimeInterval interval) {
  require(interval.begin <= interval.end && interval.end <= extent(shape),
          "layout valid_intervals: interval rule exceeds the mode envelope");
  return interval;
}

template <typename Endpoints> struct IntervalBox {
  Endpoints begin{};
  Endpoints end{};
};

template <typename Shape, typename Modes, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr auto
resolve_intervals(const Shape &shape, const Modes &modes,
                  std::index_sequence<I...>) {
  const auto intervals =
      tuple_make(resolve_interval(tuple_get<I>(shape), tuple_get<I>(modes))...);
  using Box =
      IntervalBox<decltype(tuple_make(tuple_get<I>(intervals).begin...))>;
  if (((tuple_get<I>(intervals).begin == tuple_get<I>(intervals).end) || ...)) {
    return Box{};
  }
  return Box{ tuple_make(tuple_get<I>(intervals).begin...),
              tuple_make(tuple_get<I>(intervals).end...) };
}

} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {

/**
 * @brief Return the exact valid box of a layout mapping.
 * Coordinates within each mode use first-leaf-fastest order. Empty mappings
 * report zero endpoints in every mode. Rank-zero and uncertified mappings
 * fail at compile time.
 * @tparam Object Mapping type with a certified interval rule.
 * @param object Mapping whose metadata defines the box.
 * @return An aggregate with `begin` and `end` tuples of std::size_t, one
 * half-open interval per top-level mode.
 */
template <typename Object>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
valid_intervals(const Object &object) {
  using Rule = layout_impl::IntervalRule<Object>;
  if constexpr (Object::rank() == 0) {
    static_assert(
        Object::rank() > 0,
        "layout valid_intervals: rank zero cannot encode an empty box");
  } else if constexpr (is_tuple_v<decltype(Rule::apply(object))>) {
    using Shape = std::remove_cvref_t<decltype(object.shape())>;
    using Box = decltype(layout_impl::resolve_intervals(
        object.shape(), Rule::apply(object),
        layout_impl::tuple_indices<Shape>));
    if (object.empty()) {
      return Box{};
    }
    return layout_impl::resolve_intervals(object.shape(), Rule::apply(object),
                                          layout_impl::tuple_indices<Shape>);
  }
}

} // namespace specfem::experimental::layout
