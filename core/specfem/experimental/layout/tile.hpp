#pragma once

#include "specfem/experimental/layout/subview.hpp"

/** @cond */
namespace specfem::experimental::layout_impl {

template <typename A, typename B>
KOKKOS_INLINE_FUNCTION constexpr auto tile_product(A a, B b, bool enabled) {
  if constexpr (Constant<A> && Constant<B>) {
    return std::integral_constant<std::size_t,
                                  multiply(integer(A{}), integer(B{}))>{};
  } else {
    return enabled ? multiply(integer(a), integer(b)) : std::size_t{ 0 };
  }
}

// Runs before any division by the size.
template <typename Size>
KOKKOS_INLINE_FUNCTION constexpr void check_tile_size(Size size) {
  if constexpr (Constant<Size>) {
    static_assert(Size::value > 0, "layout tile size must be positive");
  }
  if (checks_enabled()) {
    require(nonnegative(size) && unsigned_value(size) != 0,
            "layout tile size must be positive");
  }
}

template <typename Shape, typename Stride, typename Size>
KOKKOS_INLINE_FUNCTION constexpr auto
tile_leaf(const Shape &shape, const Stride &stride, Size size, bool enabled) {
  check_tile_size(size);
  return make_selected(
      layout::make_tuple(size, block_count(shape, size)),
      layout::make_tuple(stride, tile_product(size, stride, enabled)),
      static_zero{});
}

template <typename Tree>
KOKKOS_INLINE_FUNCTION constexpr std::size_t first_leaf_child() {
  if constexpr (LeafCount<tuple_element_t<0, Tree>>::value != 0) {
    return 0;
  } else {
    return 1 + first_leaf_child<decltype(tuple_tail(Tree{}))>();
  }
}

template <typename Tree>
KOKKOS_INLINE_FUNCTION constexpr auto first_leaf(const Tree &tree) {
  if constexpr (!TupleTraits<Tree>::is_tuple) {
    return tree;
  } else {
    return first_leaf(layout::get<first_leaf_child<Tree>()>(tree));
  }
}

template <typename Tree, typename Value>
KOKKOS_INLINE_FUNCTION constexpr auto replace_first_leaf(const Tree &tree,
                                                         Value value) {
  if constexpr (!TupleTraits<Tree>::is_tuple) {
    return value;
  } else {
    constexpr auto k = first_leaf_child<Tree>();
    return replace_child<k>(
        tree, replace_first_leaf(layout::get<k>(tree), value),
        std::make_index_sequence<TupleTraits<Tree>::rank>{});
  }
}

template <typename Leaf, typename Size>
KOKKOS_INLINE_FUNCTION constexpr auto tile_quotient(Leaf leaf, Size size) {
  if constexpr (Constant<Leaf> && Constant<Size>) {
    static_assert(integer(Size{}) != 0, "layout tile size must be positive");
    static_assert(integer(Leaf{}) % integer(Size{}) == 0,
                  "layout tile size must divide the fastest leaf");
    return std::integral_constant<std::size_t,
                                  integer(Leaf{}) / integer(Size{})>{};
  } else {
    if (checks_enabled()) {
      require(integer(leaf) % integer(size) == 0,
              "layout tile size must divide the fastest leaf");
    }
    return integer(leaf) / integer(size);
  }
}

template <typename Shape, typename Strides, typename Selectors>
KOKKOS_INLINE_FUNCTION constexpr auto
tile_children(const Shape &shape, const Strides &strides,
              const Selectors &selectors, bool enabled);

template <typename Shape, typename Stride, typename Selector>
KOKKOS_INLINE_FUNCTION constexpr auto
tile_node(const Shape &shape, const Stride &stride, const Selector &selector,
          bool enabled) {
  if constexpr (is_all_v<Selector>) {
    return make_selected(shape, stride, static_zero{});
  } else if constexpr (!TupleTraits<Shape>::is_tuple && is_index_v<Selector>) {
    return tile_leaf(shape, stride, selector, enabled);
  } else if constexpr (TupleTraits<Selector>::is_tuple) {
    static_assert(selector_matches<Shape, Selector>(),
                  "layout tile tuple selector must match nested children");
    if constexpr (selector_matches<Shape, Selector>()) {
      return tile_children(shape, stride, selector, enabled);
    }
  } else {
    static_assert(is_index_v<Selector>,
                  "layout tile selector must be a size, all or tuple");
    static_assert(LeafCount<Shape>::value != 0, "layout tile requires a leaf");
    if constexpr (is_index_v<Selector> && LeafCount<Shape>::value != 0) {
      check_tile_size(selector);
      const auto rest = tile_quotient(first_leaf(shape), selector);
      return make_selected(
          layout::make_tuple(selector, replace_first_leaf(shape, rest)),
          layout::make_tuple(
              first_leaf(stride),
              replace_first_leaf(
                  stride, tile_product(selector, first_leaf(stride), enabled))),
          static_zero{});
    }
  }
}

template <typename Shape, typename Strides, typename Selectors>
KOKKOS_INLINE_FUNCTION constexpr auto
tile_children(const Shape &shape, const Strides &strides,
              const Selectors &selectors, bool enabled) {
  if constexpr (TupleTraits<Shape>::rank == 0) {
    return make_selected(layout::make_tuple(), layout::make_tuple(),
                         static_zero{});
  } else {
    const auto head = tile_node(tuple_head(shape), tuple_head(strides),
                                tuple_head(selectors), enabled);
    const auto tail = tile_children(tuple_tail(shape), tuple_tail(strides),
                                    tuple_tail(selectors), enabled);
    return make_selected(tuple_prepend(head.shape, tail.shape),
                         tuple_prepend(head.strides, tail.strides),
                         static_zero{});
  }
}

template <typename Shape, typename ParentShape, typename Selector,
          typename Coordinate>
KOKKOS_INLINE_FUNCTION constexpr auto
tile_back(const Shape &shape, const ParentShape &parent,
          const Selector &selector, const Coordinate &coord, bool &ok) {
  if constexpr (is_index_v<Selector>) {
    const auto scalar = linearize(shape, coord);
    if constexpr (!TupleTraits<ParentShape>::is_tuple) {
      // Only a leaf has a rounded tail. A nested node's envelope is exact.
      ok = ok && scalar < integer(parent);
    }
    return scalar;
  } else if constexpr (is_all_v<Selector>) {
    return coord;
  } else if constexpr (TupleTraits<Selector>::rank == 0) {
    return layout::make_tuple();
  } else {
    const auto head = tile_back(tuple_head(shape), tuple_head(parent),
                                tuple_head(selector), tuple_head(coord), ok);
    const auto tail = tile_back(tuple_tail(shape), tuple_tail(parent),
                                tuple_tail(selector), tuple_tail(coord), ok);
    return tuple_prepend(head, tail);
  }
}

// Whether splitting the leaves Selector picks under Shape can leave padding
// before the last scalar of the node. A split pads only past the end of its
// own leaf, so splitting the slowest leaf, or splitting a static leaf by a
// static divisor, keeps every scalar index of the node in place.
template <typename Shape, typename Selector, bool Slowest>
KOKKOS_INLINE_FUNCTION constexpr bool tile_pads_inside();

template <typename Shape, typename Selector, bool Slowest, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr bool
tile_children_pad(std::index_sequence<I...>) {
  constexpr std::size_t last = sizeof...(I) - 1;
  return (tile_pads_inside<std::remove_cvref_t<tuple_element_t<I, Shape>>,
                           std::remove_cvref_t<tuple_element_t<I, Selector>>,
                           Slowest && I == last>() ||
          ...);
}

template <typename Shape, typename Selector, bool Slowest>
KOKKOS_INLINE_FUNCTION constexpr bool tile_pads_inside() {
  if constexpr (is_all_v<Selector>) {
    return false;
  } else if constexpr (TupleTraits<Selector>::is_tuple) {
    return tile_children_pad<Shape, Selector, Slowest>(
        std::make_index_sequence<TupleTraits<Selector>::rank>{});
  } else if constexpr (TupleTraits<Shape>::is_tuple || Slowest) {
    // A nested node's size divides its fastest leaf, and padding after the
    // slowest leaf follows every scalar of the node.
    return false;
  } else if constexpr (Constant<Shape> && Constant<Selector>) {
    return integer(Selector{}) == 0 ||
           integer(Shape{}) % integer(Selector{}) != 0;
  } else {
    return true;
  }
}

// Stores the parent's shape: tile sizes come from the carried shape, and only
// the parent's leaf extents identify the overhang of a partial last tile. The
// selector values are not needed, so the step keeps only their types. A leaf
// tile rejects the overhang and a nested tile is exact, so an accepted
// coordinate lies inside the parent's envelope.
template <typename Selectors, typename ParentShape> struct TileStep {
  ParentShape parent_shape;
  template <typename Shape, typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  back(const Shape &shape, const Coordinate &coord, bool &ok) const {
    return make_level(parent_shape,
                      tile_back(shape, parent_shape, Selectors{}, coord, ok));
  }
  // A mode keeps its parent's logical extent unless a split may leave padding
  // before its last scalar; then it reports its envelope.
  template <std::size_t I, std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION constexpr auto extent(const Steps &steps,
                                               const Shape &shape) const {
    using mode = std::remove_cvref_t<tuple_element_t<I, ParentShape>>;
    using selector = std::remove_cvref_t<tuple_element_t<I, Selectors>>;
    if constexpr (tile_pads_inside<mode, selector, true>()) {
      return layout_impl::extent(layout::get<I>(shape));
    } else {
      return walk_extent<I, K + 1>(steps, parent_shape);
    }
  }
};

template <typename Selectors, typename ParentShape>
struct IntervalRule<TileStep<Selectors, ParentShape>> {
  template <std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Steps &,
                                                     const Shape &) {
    static_assert(!std::is_same_v<Steps, Steps>,
                  "layout valid_intervals: TileStep requires "
                  "PrincetonUniversity/SPECFEMPP#2273");
    return OpaqueIntervals{};
  }
};

struct TileKind {
  static constexpr SpanRule span_rule = SpanRule::parent;
  KOKKOS_INLINE_FUNCTION static constexpr const char *message() {
    return "layout tile coordinate out of bounds";
  }
};

template <typename Selectors> struct Tiling {
  Selectors selectors;
  template <typename Parent>
  KOKKOS_INLINE_FUNCTION constexpr auto operator()(const Parent &parent) const {
    using shape_type = std::remove_cvref_t<decltype(parent.shape())>;
    constexpr bool matching = selector_matches<shape_type, Selectors>();
    static_assert(matching,
                  "layout tile needs one selector per top-level mode");
    if constexpr (matching) {
      const auto selected = tile_children(parent.shape(), parent.strides(),
                                          selectors, !parent.empty());
      const auto descriptor =
          LayoutAccess::derive(selected.shape, selected.strides,
                               !parent.empty(), parent.displacement());
      using parent_shape = std::remove_cvref_t<decltype(parent.shape())>;
      return derive_mapping<TileKind>(
          parent, descriptor,
          TileStep<Selectors, parent_shape>{ parent.shape() });
    }
  }
};
} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {
/**
 * @brief Partition selected modes into nested tiles without copying elements.
 * @tparam Object Mapping or layout View type. Other types do not satisfy
 * the constraint.
 * @tparam Selectors One size, all, or nested selector tuple per top-level mode.
 * @param object Parent whose validity and backing lifetime are retained.
 * @param selectors Positive sizes, all, or tuples selecting nested children.
 * @return Mapping or view with each tiled node replaced by (size, rest).
 *
 * Check valid() before access. Boundary padding is outside the logical domain.
 * A nested node requires a size dividing its fastest leaf. Static invalid
 * requests fail compilation. Runtime-invalid requests abort in debug builds
 * and have undefined behavior in release builds.
 */
template <typename Object, typename... Selectors>
  requires layout_impl::Transformable<Object>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
tile(const Object &object, Selectors... selectors) {
  return layout_impl::transform_object(
      object,
      layout_impl::Tiling<decltype(layout_impl::tuple_make(selectors...))>{
          layout_impl::tuple_make(selectors...) });
}
} // namespace specfem::experimental::layout
