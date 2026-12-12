#pragma once

#include "specfem/experimental/layout/view.hpp"
#include <utility>

namespace specfem::experimental::layout {

/**
 * @brief Compile-time child indices selecting a node in a layout hierarchy.
 * @tparam Indices Child positions. An empty path selects the root tuple.
 */
template <std::size_t... Indices> struct ModePath {};

} // namespace specfem::experimental::layout

/** @cond */
namespace specfem::experimental::layout_impl {

template <std::size_t I, typename Tree, typename Child, std::size_t... J>
KOKKOS_INLINE_FUNCTION constexpr auto
replace_child(const Tree &tree, const Child &child, std::index_sequence<J...>);

template <std::size_t I, std::size_t J, typename Tree, typename Child>
KOKKOS_INLINE_FUNCTION constexpr auto select_child(const Tree &tree,
                                                   const Child &child) {
  if constexpr (I == J) {
    return child;
  } else {
    return layout::get<J>(tree);
  }
}

template <std::size_t I, typename Tree, typename Child, std::size_t... J>
KOKKOS_INLINE_FUNCTION constexpr auto
replace_child(const Tree &tree, const Child &child, std::index_sequence<J...>) {
  return layout::make_tuple(select_child<I, J>(tree, child)...);
}

template <typename Path, typename Operation> struct AtPath;

template <typename Operation> struct AtPath<layout::ModePath<>, Operation> {
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &tree) {
    return Operation::forward(tree);
  }
  template <typename Shape, typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto backward(const Shape &shape,
                                                        const Tree &tree) {
    return Operation::backward(shape, tree);
  }
};

template <std::size_t I, std::size_t... Rest, typename Operation>
struct AtPath<layout::ModePath<I, Rest...>, Operation> {
  using next = AtPath<layout::ModePath<Rest...>, Operation>;
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &tree) {
    static_assert(TupleTraits<Tree>::is_tuple,
                  "layout transform path must select tuple children");
    if constexpr (TupleTraits<Tree>::is_tuple) {
      static_assert(I < TupleTraits<Tree>::rank,
                    "layout transform path out of range");
      if constexpr (I < TupleTraits<Tree>::rank) {
        return replace_child<I>(
            tree, next::forward(layout::get<I>(tree)),
            std::make_index_sequence<TupleTraits<Tree>::rank>{});
      }
    }
  }
  template <typename Shape, typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto backward(const Shape &shape,
                                                        const Tree &tree) {
    return replace_child<I>(
        tree, next::backward(layout::get<I>(shape), layout::get<I>(tree)),
        std::make_index_sequence<TupleTraits<Tree>::rank>{});
  }
};

template <std::size_t... Order> struct Permutation {
  template <std::size_t Rank>
  KOKKOS_INLINE_FUNCTION static constexpr bool correct_order() {
    if constexpr (sizeof...(Order) != Rank) {
      return false;
    } else if constexpr (Rank == 0) {
      return true;
    } else {
      bool seen[Rank == 0 ? 1 : Rank]{};
      const std::size_t order[] = { Order..., 0 };
      for (std::size_t i = 0; i < Rank; ++i) {
        if (order[i] >= Rank || seen[order[i]]) {
          return false;
        }
        seen[order[i]] = true;
      }
      return true;
    }
  }
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &tree) {
    static_assert(TupleTraits<Tree>::is_tuple,
                  "layout permutation requires a tuple");
    if constexpr (TupleTraits<Tree>::is_tuple) {
      constexpr bool valid = correct_order<TupleTraits<Tree>::rank>();
      static_assert(valid, "layout permutation must list every child once");
      if constexpr (valid) {
        return layout::make_tuple(layout::get<Order>(tree)...);
      }
    }
  }
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t position() {
    constexpr std::size_t order[] = { Order..., 0 };
    for (std::size_t j = 0; j < sizeof...(Order); ++j) {
      if (order[j] == I) {
        return j;
      }
    }
    return 0;
  }
  template <typename Tree, std::size_t... I>
  KOKKOS_INLINE_FUNCTION static constexpr auto
  inverse(const Tree &tree, std::index_sequence<I...>) {
    return layout::make_tuple(layout::get<position<I>()>(tree)...);
  }
  template <typename Shape, typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto backward(const Shape &,
                                                        const Tree &tree) {
    return inverse(tree, std::make_index_sequence<sizeof...(Order)>{});
  }
};

template <typename... A, typename... B>
KOKKOS_INLINE_FUNCTION constexpr auto concatenate(const Tuple<A...> &a,
                                                  const Tuple<B...> &b) {
  if constexpr (sizeof...(A) == 0) {
    return b;
  } else {
    return tuple_prepend(tuple_head(a), concatenate(tuple_tail(a), b));
  }
}

template <std::size_t Begin, typename Tree, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr auto children(const Tree &tree,
                                               std::index_sequence<I...>) {
  return layout::make_tuple(layout::get<Begin + I>(tree)...);
}

template <std::size_t First, std::size_t Count> struct Grouping {
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &tree) {
    static_assert(TupleTraits<Tree>::is_tuple, "layout group requires a tuple");
    if constexpr (TupleTraits<Tree>::is_tuple) {
      constexpr auto rank = TupleTraits<Tree>::rank;
      static_assert(First <= rank && Count > 0 && Count <= rank - First,
                    "layout group interval out of range or empty");
      if constexpr (First <= rank && Count > 0 && Count <= rank - First) {
        return concatenate(
            children<0>(tree, std::make_index_sequence<First>{}),
            tuple_prepend(
                children<First>(tree, std::make_index_sequence<Count>{}),
                children<First + Count>(
                    tree, std::make_index_sequence<rank - First - Count>{})));
      }
    }
  }
  template <typename Shape, typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto backward(const Shape &,
                                                        const Tree &tree) {
    return concatenate(
        children<0>(tree, std::make_index_sequence<First>{}),
        concatenate(layout::get<First>(tree),
                    children<First + 1>(
                        tree, std::make_index_sequence<TupleTraits<Tree>::rank -
                                                       First - 1>{})));
  }
};

template <std::size_t I> struct Ungrouping {
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &tree) {
    static_assert(TupleTraits<Tree>::is_tuple,
                  "layout ungroup requires a tuple parent");
    if constexpr (TupleTraits<Tree>::is_tuple) {
      static_assert(I < TupleTraits<Tree>::rank,
                    "layout ungroup path out of range");
      if constexpr (I < TupleTraits<Tree>::rank) {
        using child = std::remove_cvref_t<decltype(layout::get<I>(tree))>;
        static_assert(TupleTraits<child>::is_tuple,
                      "layout ungroup requires a tuple child");
        if constexpr (TupleTraits<child>::is_tuple) {
          return concatenate(
              children<0>(tree, std::make_index_sequence<I>{}),
              concatenate(layout::get<I>(tree),
                          children<I + 1>(
                              tree, std::make_index_sequence<
                                        TupleTraits<Tree>::rank - I - 1>{})));
        }
      }
    }
  }
  template <typename Shape, typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto backward(const Shape &shape,
                                                        const Tree &tree) {
    using child = std::remove_cvref_t<decltype(layout::get<I>(shape))>;
    constexpr auto count = TupleTraits<child>::rank;
    // Unlike public grouping, inverse ungrouping can insert an empty tuple.
    return concatenate(
        children<0>(tree, std::make_index_sequence<I>{}),
        tuple_prepend(children<I>(tree, std::make_index_sequence<count>{}),
                      children<I + count>(
                          tree, std::make_index_sequence<
                                    TupleTraits<Tree>::rank - I - count>{})));
  }
};

template <typename Path> struct UngroupOperation;
template <> struct UngroupOperation<layout::ModePath<>> {
  template <typename Tree>
  KOKKOS_INLINE_FUNCTION static constexpr auto forward(const Tree &) {
    static_assert(!std::is_same_v<Tree, Tree>,
                  "layout ungroup cannot select root");
  }
};
template <std::size_t I>
struct UngroupOperation<layout::ModePath<I>> : Ungrouping<I> {};
template <std::size_t I, std::size_t J, std::size_t... Rest>
struct UngroupOperation<layout::ModePath<I, J, Rest...>>
    : AtPath<layout::ModePath<I>,
             UngroupOperation<layout::ModePath<J, Rest...>>> {};

// Logical extents of derived mappings. Result mode I takes the logical extent
// of a parent top-level mode when the transformation keeps that mode's scalar
// linearization; otherwise it reports its envelope extent. no_parent_mode
// selects the envelope.
inline constexpr std::size_t no_parent_mode = static_cast<std::size_t>(-1);

template <typename Operation> struct ReordersLeaves {
  static constexpr bool value = false;
};
template <std::size_t... Order> struct ReordersLeaves<Permutation<Order...>> {
  static constexpr bool value = [] {
    constexpr std::size_t order[] = { Order..., 0 };
    for (std::size_t i = 0; i < sizeof...(Order); ++i) {
      if (order[i] != i) {
        return true;
      }
    }
    return false;
  }();
};
template <typename Path, typename Operation>
struct ReordersLeaves<AtPath<Path, Operation>> : ReordersLeaves<Operation> {};

template <typename Operation> struct ModeSource;

template <std::size_t... Order>
struct ModeSource<AtPath<layout::ModePath<>, Permutation<Order...>>> {
  template <std::size_t I, typename ParentShape>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t value() {
    constexpr std::size_t order[] = { Order..., 0 };
    return order[I];
  }
};

template <std::size_t First, std::size_t Count>
struct ModeSource<AtPath<layout::ModePath<>, Grouping<First, Count>>> {
  template <std::size_t I, typename ParentShape>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t value() {
    if constexpr (I < First) {
      return I;
    } else if constexpr (I == First) {
      // Grouping one mode only adds a level and keeps its scalar order.
      return Count == 1 ? First : no_parent_mode;
    } else {
      return I + Count - 1;
    }
  }
};

template <std::size_t K>
struct ModeSource<UngroupOperation<layout::ModePath<K>>> {
  template <std::size_t I, typename ParentShape>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t value() {
    constexpr std::size_t count =
        TupleTraits<std::remove_cvref_t<decltype(layout::get<K>(
            std::declval<ParentShape>()))>>::rank;
    if constexpr (I < K) {
      return I;
    } else if constexpr (I < K + count) {
      // Ungrouping a mode with one child only removes a level and keeps its
      // scalar order.
      return count == 1 ? K : no_parent_mode;
    } else {
      return I + 1 - count;
    }
  }
};

// Ungrouping below a top-level mode keeps its leaf order.
template <std::size_t K, std::size_t J, std::size_t... Rest>
struct ModeSource<UngroupOperation<layout::ModePath<K, J, Rest...>>> {
  template <std::size_t I, typename ParentShape>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t value() {
    return I;
  }
};

// Grouping below a top-level mode keeps its leaf order; a nontrivial
// permutation there does not.
template <std::size_t K, std::size_t... Rest, typename Operation>
struct ModeSource<AtPath<layout::ModePath<K, Rest...>, Operation>> {
  template <std::size_t I, typename ParentShape>
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t value() {
    if constexpr (I == K && ReordersLeaves<Operation>::value) {
      return no_parent_mode;
    } else {
      return I;
    }
  }
};

// Logical extent of a parent mode. Mappings without extent<I>() report their
// envelope.
template <std::size_t J, typename Mapping>
KOKKOS_INLINE_FUNCTION constexpr auto mapping_extent(const Mapping &mapping) {
  if constexpr (requires { mapping.template extent<J>(); }) {
    return mapping.template extent<J>();
  } else {
    return layout_impl::extent(layout::get<J>(mapping.shape()));
  }
}

// Expand scalar subtrees only after their complete envelope bounds pass.
template <typename Shape, typename Coordinate>
KOKKOS_INLINE_FUNCTION constexpr auto
expand_coordinate(const Shape &shape, const Coordinate &coord);

template <typename Shape>
KOKKOS_INLINE_FUNCTION constexpr auto expand_scalar(const Shape &shape,
                                                    std::size_t index) {
  if constexpr (!TupleTraits<Shape>::is_tuple) {
    return index;
  } else if constexpr (TupleTraits<Shape>::rank == 0) {
    return layout::make_tuple();
  } else {
    const auto extent = product(tuple_head(shape));
    return tuple_prepend(expand_scalar(tuple_head(shape), index % extent),
                         expand_scalar(tuple_tail(shape), index / extent));
  }
}

// Bounds have already passed, so the leaf is nonnegative. valid() still
// instantiates this for a negative constant, which integer() would reject at
// compile time, so convert without its leaf checks.
template <typename T>
KOKKOS_INLINE_FUNCTION constexpr std::size_t coordinate_index(T value) {
  if constexpr (Constant<T>) {
    return static_cast<std::size_t>(T::value);
  } else {
    return static_cast<std::size_t>(value);
  }
}

template <typename Shape, typename Coordinate>
KOKKOS_INLINE_FUNCTION constexpr auto
expand_coordinate(const Shape &shape, const Coordinate &coord) {
  if constexpr (!TupleTraits<Coordinate>::is_tuple) {
    return expand_scalar(shape, coordinate_index(coord));
  } else if constexpr (TupleTraits<Coordinate>::rank == 0) {
    return layout::make_tuple();
  } else {
    return tuple_prepend(
        expand_coordinate(tuple_head(shape), tuple_head(coord)),
        expand_coordinate(tuple_tail(shape), tuple_tail(coord)));
  }
}

// A derived mapping keeps one descriptor for shape, strides, displacement and
// offsets. Validity needs more: every level that can reject a coordinate inside
// its envelope keeps the data to recognize those holes. The steps below hold
// only that data, so a mapping never stores a copy of its parent.
//
// A step maps a coordinate one level back toward the root. Its back() takes the
// shape and the expanded coordinate at its level, returns the parent's shape
// and coordinate, and clears ok to reject a hole. Every step guarantees that an
// accepted coordinate lands inside the parent's envelope, so the walk never
// checks envelope bounds again. A new transformation must document how it meets
// this contract.

template <typename Shape, typename Coordinate> struct Level {
  Shape shape;
  Coordinate coordinate;
};

template <typename Shape, typename Coordinate>
KOKKOS_INLINE_FUNCTION constexpr Level<Shape, Coordinate>
make_level(const Shape &shape, const Coordinate &coordinate) {
  return { shape, coordinate };
}

// Logical extent of mode I at step level K, walking toward the root. A step
// either maps the mode to a parent mode, ends the walk with a value it knows,
// or reports the envelope extent at its own level.
template <std::size_t I, std::size_t K, typename Steps, typename Shape>
KOKKOS_INLINE_FUNCTION constexpr auto walk_extent(const Steps &steps,
                                                  const Shape &shape);

template <std::size_t K, typename Steps, typename Shape>
KOKKOS_INLINE_FUNCTION constexpr auto walk_intervals(const Steps &steps,
                                                     const Shape &shape) {
  if constexpr (K == TupleTraits<Steps>::rank) {
    return full_intervals(shape);
  } else {
    using Step = tuple_element_t<K, Steps>;
    return IntervalRule<Step>::template apply<K>(steps, shape);
  }
}

// Permute, group and ungroup are bijections between envelopes. Their inverse
// depends only on the parent shape's type, so the step stores nothing.
template <typename Operation, typename ParentShape> struct ReorganizationStep {
  template <typename Shape, typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  back(const Shape &shape, const Coordinate &coord, bool &) const {
    return make_level(Operation::backward(ParentShape{}, shape),
                      Operation::backward(ParentShape{}, coord));
  }
  template <std::size_t I, std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION constexpr auto extent(const Steps &steps,
                                               const Shape &shape) const {
    constexpr std::size_t source =
        ModeSource<Operation>::template value<I, ParentShape>();
    if constexpr (source == no_parent_mode) {
      return layout_impl::extent(layout::get<I>(shape));
    } else {
      return walk_extent<source, K + 1>(
          steps, Operation::backward(ParentShape{}, shape));
    }
  }
};

template <typename Operation, typename ParentShape>
struct IntervalRule<ReorganizationStep<Operation, ParentShape>> {
  template <std::size_t I, typename Modes>
  KOKKOS_INLINE_FUNCTION static constexpr auto mode(const Modes &parent) {
    constexpr auto source =
        ModeSource<Operation>::template value<I, ParentShape>();
    if constexpr (source == no_parent_mode) {
      return FullInterval{};
    } else {
      return tuple_get<source>(parent);
    }
  }

  // Parent mode J keeps its scalar order when some result mode takes J as its
  // source. A merged, split or reordered mode has no such result mode, so its
  // interval must already be the full envelope.
  template <std::size_t J, std::size_t... I>
  KOKKOS_INLINE_FUNCTION static constexpr bool kept(std::index_sequence<I...>) {
    return ((ModeSource<Operation>::template value<I, ParentShape>() == J) ||
            ...);
  }

  template <typename Modes, typename Shape, std::size_t... J>
  KOKKOS_INLINE_FUNCTION static constexpr bool
  exact(std::index_sequence<J...>) {
    return ((kept<J>(tuple_indices<Shape>) ||
             std::is_same_v<tuple_element_t<J, Modes>, FullInterval>) &&
            ...);
  }

  template <typename Modes, std::size_t... I>
  KOKKOS_INLINE_FUNCTION static constexpr auto
  forward(const Modes &parent, std::index_sequence<I...>) {
    return tuple_make(mode<I>(parent)...);
  }

  template <std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Steps &steps,
                                                     const Shape &shape) {
    const auto parent =
        walk_intervals<K + 1>(steps, Operation::backward(ParentShape{}, shape));
    using Modes = std::remove_cv_t<decltype(parent)>;
    if constexpr (std::is_same_v<Modes, OpaqueIntervals>) {
      return parent;
    } else {
      static_assert(
          exact<Modes, Shape>(tuple_indices<Modes>),
          "layout valid_intervals: reorganization touches a bounded mode");
      return forward(parent, tuple_indices<Shape>);
    }
  }
};

// Root steps check the root level and map nothing further.
template <typename Bounds> struct LogicalBoundsStep {
  Bounds bounds;
  template <typename Shape, typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  back(const Shape &shape, const Coordinate &coord, bool &ok) const {
    ok = ok && logical_contains(shape, bounds, coord);
    return make_level(shape, coord);
  }
  template <std::size_t I, std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION constexpr auto extent(const Steps &,
                                               const Shape &) const {
    return tuple_get<I>(bounds);
  }
};

template <typename Bounds> struct IntervalRule<LogicalBoundsStep<Bounds>> {
  template <std::size_t... I>
  KOKKOS_INLINE_FUNCTION static constexpr auto
  bounded(const Bounds &bounds, std::index_sequence<I...>) {
    return tuple_make(RuntimeInterval{ 0, integer(tuple_get<I>(bounds)) }...);
  }

  template <std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Steps &steps,
                                                     const Shape &) {
    return bounded(tuple_get<K>(steps).bounds, tuple_indices<Shape>);
  }
};

// A root that is not exactly a Layout defines its own validity, so it is the
// only step that keeps a full copy.
template <typename Root> struct MappingStep {
  Root root;
  template <typename Shape, typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  back(const Shape &shape, const Coordinate &coord, bool &ok) const {
    ok = ok && root.valid(coord);
    return make_level(shape, coord);
  }
  template <std::size_t I, std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION constexpr auto extent(const Steps &,
                                               const Shape &) const {
    return mapping_extent<I>(root);
  }
};

template <typename Root> struct IntervalRule<MappingStep<Root>> {
  template <std::size_t K, typename Steps, typename Shape>
  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Steps &steps,
                                                     const Shape &) {
    return IntervalRule<Root>::apply(tuple_get<K>(steps).root);
  }
};

// Walk the steps from the derived mapping toward the root. Each level expands
// scalar subtrees with its own shape first, because a subview or tile step can
// return a scalar for a node that is nested at the parent level.
template <std::size_t I, typename Steps, typename Shape, typename Coordinate>
KOKKOS_INLINE_FUNCTION constexpr bool
walk_steps(const Steps &steps, const Shape &shape, const Coordinate &coord) {
  if constexpr (I == TupleTraits<Steps>::rank) {
    return true;
  } else {
    bool ok = true;
    const auto parent =
        tuple_get<I>(steps).back(shape, expand_coordinate(shape, coord), ok);
    return ok && walk_steps<I + 1>(steps, parent.shape, parent.coordinate);
  }
}

// A walk that runs past the last step reached a root without logical bounds,
// whose extents are its envelope extents.
template <std::size_t I, std::size_t K, typename Steps, typename Shape>
KOKKOS_INLINE_FUNCTION constexpr auto walk_extent(const Steps &steps,
                                                  const Shape &shape) {
  if constexpr (K == TupleTraits<Steps>::rank) {
    return layout_impl::extent(layout::get<I>(shape));
  } else {
    return tuple_get<K>(steps).template extent<I, K>(steps, shape);
  }
}

// A required span that cannot be recomputed from the descriptor is stored. In
// the descriptor state it equals the descriptor's span; in the required state
// it is stored.
enum class SpanState { descriptor, required };

// How a transformation's required span relates to its parent's: unchanged
// offsets (same), the parent's span (parent), or the smaller of the
// descriptor's span and the parent's (bounded).
enum class SpanRule { same, parent, bounded };

KOKKOS_INLINE_FUNCTION constexpr SpanState next_span_state(SpanState parent,
                                                           SpanRule rule) {
  return rule == SpanRule::same ? parent : SpanState::required;
}

template <SpanState State> struct Spans {
  template <typename Descriptor>
  KOKKOS_INLINE_FUNCTION constexpr std::size_t
  required(const Descriptor &descriptor) const {
    return descriptor.required_span_size();
  }
};

template <> struct Spans<SpanState::required> {
  std::size_t required_span = 0;
  template <typename Descriptor>
  KOKKOS_INLINE_FUNCTION constexpr std::size_t
  required(const Descriptor &) const {
    return required_span;
  }
};

/**
 * @brief Mapping produced by every transformation.
 *
 * Shape, strides, displacement, emptiness and offsets come from the
 * descriptor. valid() checks the descriptor's envelope, then walks the steps;
 * extent() walks them too, so no logical extent is stored.
 * Kind supplies the debug message for an invalid offset() and the span rule.
 * The type is not default-constructible, as before.
 */
template <typename Descriptor, typename Steps, SpanState State, typename Kind>
class DerivedMapping {
public:
  static constexpr bool is_transformed = true;
  KOKKOS_INLINE_FUNCTION constexpr DerivedMapping(Descriptor descriptor,
                                                  Steps steps,
                                                  Spans<State> spans)
      : descriptor_(descriptor), steps_(steps), spans_(spans) {}
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t rank() {
    return Descriptor::rank();
  }
  KOKKOS_INLINE_FUNCTION constexpr const auto &shape() const {
    return descriptor_.shape();
  }
  KOKKOS_INLINE_FUNCTION constexpr const auto &strides() const {
    return descriptor_.strides();
  }
  KOKKOS_INLINE_FUNCTION constexpr auto displacement() const {
    return descriptor_.displacement();
  }
  // Logical extent: the root's logical extent where every step keeps the
  // mode's scalar order, otherwise the envelope extent where the order changes.
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION constexpr auto extent() const {
    return walk_extent<I, 0>(steps_, descriptor_.shape());
  }
  KOKKOS_INLINE_FUNCTION constexpr std::size_t extent(std::size_t axis) const {
    return runtime_extent(*this, axis);
  }
  KOKKOS_INLINE_FUNCTION constexpr auto envelope_size() const {
    return descriptor_.envelope_size();
  }
  // Every transformation passes its parent's emptiness into the descriptor.
  KOKKOS_INLINE_FUNCTION constexpr bool empty() const {
    return descriptor_.empty();
  }
  KOKKOS_INLINE_FUNCTION constexpr std::size_t required_span_size() const {
    return spans_.required(descriptor_);
  }
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr bool valid(const Coordinate &coord) const {
    return descriptor_.valid(coord) && walk_steps<0>(steps_, shape(), coord);
  }
  // Same return type as Layout::offset, so fully static offsets stay constants.
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto offset(const Coordinate &coord) const {
    if (checks_enabled()) {
      require(valid(coord), Kind::message());
    }
    return descriptor_.offset(coord);
  }

private:
  friend struct DerivedAccess;
  Descriptor descriptor_;
  [[no_unique_address]] Steps steps_;
  [[no_unique_address]] Spans<State> spans_;
};

template <typename T> struct DerivedTraits {
  static constexpr bool is_derived = false;
};
template <typename Descriptor, typename Steps, SpanState State, typename Kind>
struct DerivedTraits<DerivedMapping<Descriptor, Steps, State, Kind>> {
  static constexpr bool is_derived = true;
  static constexpr SpanState span_state = State;
};
template <typename T>
inline constexpr bool is_derived_v = DerivedTraits<T>::is_derived;

struct DerivedAccess {
  template <typename Descriptor, typename Steps, SpanState State, typename Kind>
  KOKKOS_INLINE_FUNCTION static constexpr const Steps &
  steps(const DerivedMapping<Descriptor, Steps, State, Kind> &mapping) {
    return mapping.steps_;
  }
};

template <typename Descriptor, typename Steps, SpanState State, typename Kind>
struct IntervalRule<DerivedMapping<Descriptor, Steps, State, Kind>> {
  using Mapping = DerivedMapping<Descriptor, Steps, State, Kind>;

  KOKKOS_INLINE_FUNCTION static constexpr auto apply(const Mapping &mapping) {
    return walk_intervals<0>(DerivedAccess::steps(mapping), mapping.shape());
  }
};

template <typename Parent>
KOKKOS_INLINE_FUNCTION constexpr SpanState parent_span_state() {
  if constexpr (is_derived_v<Parent>) {
    return DerivedTraits<Parent>::span_state;
  } else if constexpr (is_layout_v<Parent>) {
    return SpanState::descriptor;
  } else {
    return SpanState::required;
  }
}

template <typename Parent, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr auto
logical_bounds(const Parent &parent, std::index_sequence<I...>) {
  return tuple_make(parent.template extent<I>()...);
}

// The steps a parent passes on: its own steps if it is derived, nothing for a
// layout without logical bounds, its bounds for a domain layout, or a copy of
// any other mapping.
template <typename Parent>
KOKKOS_INLINE_FUNCTION constexpr auto inherited_steps(const Parent &parent) {
  if constexpr (is_derived_v<Parent>) {
    return DerivedAccess::steps(parent);
  } else if constexpr (is_layout_v<Parent>) {
    if constexpr (std::is_void_v<typename Parent::logical_bounds_type>) {
      return Tuple<>{};
    } else {
      const auto bounds =
          logical_bounds(parent, std::make_index_sequence<Parent::rank()>{});
      return tuple_make(
          LogicalBoundsStep<std::remove_cvref_t<decltype(bounds)>>{ bounds });
    }
  } else {
    return tuple_make(MappingStep<Parent>{ parent });
  }
}

template <SpanState State, typename Parent, typename Descriptor>
KOKKOS_INLINE_FUNCTION constexpr Spans<State>
make_spans(const Parent &parent, const Descriptor &descriptor, SpanRule rule) {
  if constexpr (State == SpanState::descriptor) {
    return {};
  } else {
    const std::size_t parent_span = parent.required_span_size();
    const std::size_t required =
        rule == SpanRule::bounded
            ? Kokkos::min(descriptor.required_span_size(), parent_span)
            : parent_span;
    return { required };
  }
}

// The only construction path for derived mappings. A transformation supplies
// its full descriptor (shape, strides, displacement and enabled flag, which
// must include the parent's emptiness) and its step. Kind supplies the span
// rule and the debug message.
template <typename Kind, typename Parent, typename Descriptor, typename Step>
KOKKOS_INLINE_FUNCTION constexpr auto
derive_mapping(const Parent &parent, const Descriptor &descriptor,
               const Step &step) {
  const auto steps = tuple_prepend(step, inherited_steps(parent));
  constexpr SpanState state =
      next_span_state(parent_span_state<Parent>(), Kind::span_rule);
  return DerivedMapping<Descriptor, std::remove_cvref_t<decltype(steps)>, state,
                        Kind>(
      descriptor, steps,
      make_spans<state>(parent, descriptor, Kind::span_rule));
}

struct ReorganizationKind {
  static constexpr SpanRule span_rule = SpanRule::same;
  KOKKOS_INLINE_FUNCTION static constexpr const char *message() {
    return "layout transformed coordinate out of bounds";
  }
};

// A layout View or a mapping. Views transform their mapping and keep their
// storage.
template <typename Object>
concept Transformable = ViewTraits<Object>::is_view || Mapping<Object>;

// Apply a mapping transformation to a mapping, or to a view's mapping while
// retaining the view's backing storage through the single rewrap operation.
template <typename Object, typename Transformation>
KOKKOS_INLINE_FUNCTION constexpr auto
transform_object(const Object &object, const Transformation &transformation) {
  if constexpr (ViewTraits<Object>::is_view) {
    return ViewAccess::rebind_layout(object, transformation(object.layout()));
  } else {
    return transformation(object);
  }
}

template <typename Operation> struct Reorganization {
  template <typename Parent>
  KOKKOS_INLINE_FUNCTION constexpr auto operator()(const Parent &parent) const {
    const auto descriptor =
        LayoutAccess::derive(Operation::forward(parent.shape()),
                             Operation::forward(parent.strides()),
                             !parent.empty(), parent.displacement());
    using parent_shape = std::remove_cvref_t<decltype(parent.shape())>;
    return derive_mapping<ReorganizationKind>(
        parent, descriptor, ReorganizationStep<Operation, parent_shape>{});
  }
};

template <typename Operation, typename Object>
KOKKOS_INLINE_FUNCTION constexpr auto reorganize(const Object &object) {
  return transform_object(object, Reorganization<Operation>{});
}

} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {

/**
 * @brief Reorder all immediate children of a selected tuple without copying.
 * @tparam Path ModePath selecting a tuple, including the root.
 * @tparam Order Every child index exactly once in its new order.
 * @tparam Object Mapping or layout View type. Other types do not satisfy
 * the constraint.
 * @param object Parent whose domain, offsets and storage lifetime are retained.
 * @return Mapping or view with reordered metadata and transported validity.
 *
 * Scalar coordinates use first-leaf-fastest order in the resulting hierarchy.
 * Invalid static selections fail compilation. Runtime-invalid access fails in
 * debug builds and is undefined behavior in release builds.
 */
template <typename Path, std::size_t... Order, typename Object>
  requires layout_impl::Transformable<Object>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
permute(const Object &object) {
  return layout_impl::reorganize<
      layout_impl::AtPath<Path, layout_impl::Permutation<Order...>>>(object);
}

/**
 * @brief Group consecutive children into one nested mode without copying.
 * @tparam Path ModePath selecting the tuple containing the children.
 * @tparam First First child to group.
 * @tparam Count Positive number of children to group. One adds a tuple level.
 * @tparam Object Mapping or layout View type. Other types do not satisfy
 * the constraint.
 * @param object Parent whose offsets, domain and ownership are retained.
 * @return Mapping or view with a nested mode in first-leaf-fastest order.
 *
 * Invalid static intervals fail compilation. Nonconsecutive grouping requires
 * permutation first. Runtime-invalid access has the same rules as permute.
 */
template <typename Path, std::size_t First, std::size_t Count, typename Object>
  requires layout_impl::Transformable<Object>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
group(const Object &object) {
  return layout_impl::reorganize<
      layout_impl::AtPath<Path, layout_impl::Grouping<First, Count>>>(object);
}

/**
 * @brief Replace a nonroot tuple mode with its immediate children, without
 * copying.
 * @tparam Path ModePath selecting a tuple child. Root and leaf paths are
 * invalid.
 * @tparam Object Mapping or layout View type. Other types do not satisfy
 * the constraint.
 * @param object Parent whose offsets, domain and ownership are retained.
 * @return Mapping or view with the selected tuple level removed.
 *
 * Deeper descendants retain their nesting. An empty tuple child is removed.
 * Runtime-invalid access has the same rules as permute.
 */
template <typename Path, typename Object>
  requires layout_impl::Transformable<Object>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr auto
ungroup(const Object &object) {
  return layout_impl::reorganize<layout_impl::UngroupOperation<Path>>(object);
}

} // namespace specfem::experimental::layout
