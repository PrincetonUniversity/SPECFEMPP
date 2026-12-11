#pragma once

#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/layout.hpp"
#include "specfem/parallel_configuration/chunk_config.hpp"
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

namespace specfem::datatype {
/**
 * @brief Storage tile size of domain layouts on the active backend.
 *
 * CUDA and HIP tile the element axis by the storage chunk size. Every other
 * backend stores domain fields in plain LayoutLeft.
 */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
inline constexpr std::size_t domain_tile_size = static_cast<std::size_t>(
    specfem::parallel_configuration::storage_chunk_size);
#else
inline constexpr std::size_t domain_tile_size = 1;
#endif
} // namespace specfem::datatype

/** @cond */
namespace specfem::datatype::impl {

template <typename A, typename B>
KOKKOS_INLINE_FUNCTION constexpr auto domain_product(A a, B b, bool empty) {
  if constexpr (specfem::experimental::layout_impl::StaticTree<A>::value &&
                specfem::experimental::layout_impl::StaticTree<B>::value) {
    return specfem::experimental::layout::c<
        specfem::experimental::layout_impl::multiply(
            specfem::experimental::layout_impl::product(A{}),
            specfem::experimental::layout_impl::product(B{}))>;
  } else {
    return empty ? std::size_t{ 0 }
                 : specfem::experimental::layout_impl::multiply(
                       specfem::experimental::layout_impl::product(a),
                       specfem::experimental::layout_impl::product(b));
  }
}

// Left strides: the first extent varies fastest, starting from stride.
template <typename Tuple, typename Stride>
KOKKOS_INLINE_FUNCTION constexpr auto
domain_strides(const Tuple &extents, Stride stride, bool empty) {
  if constexpr (specfem::experimental::layout::tuple_size_v<Tuple> == 0) {
    return specfem::experimental::layout::make_tuple();
  } else {
    return specfem::experimental::layout_impl::tuple_prepend(
        stride,
        domain_strides(
            specfem::experimental::layout_impl::tuple_tail(extents),
            domain_product(
                stride, specfem::experimental::layout_impl::tuple_head(extents),
                empty),
            empty));
  }
}

template <std::size_t B, typename N>
KOKKOS_INLINE_FUNCTION constexpr auto domain_tiles(N n) {
  if constexpr (specfem::experimental::layout_impl::Constant<N>) {
    constexpr auto count = specfem::experimental::layout_impl::integer(N{});
    return specfem::experimental::layout::c<count / B + (count % B != 0)>;
  } else {
    const auto count = specfem::experimental::layout_impl::integer(n);
    return count / B + (count % B != 0);
  }
}

// For B > 1 the first mode is (lane, tile). Lanes are contiguous, the other
// axes follow, and the tile index is slowest.
template <std::size_t B, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto domain_shape(const Extents &extents) {
  if constexpr (B == 1) {
    return extents;
  } else {
    return specfem::experimental::layout_impl::tuple_prepend(
        specfem::experimental::layout::make_tuple(
            specfem::experimental::layout::c<B>,
            domain_tiles<B>(
                specfem::experimental::layout_impl::tuple_head(extents))),
        specfem::experimental::layout_impl::tuple_tail(extents));
  }
}

template <std::size_t B, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto domain_strides_of(const Extents &extents,
                                                        bool empty) {
  if constexpr (B == 1) {
    return domain_strides(
        extents, specfem::experimental::layout::c<std::size_t{ 1 }>, empty);
  } else {
    const auto tail = specfem::experimental::layout_impl::tuple_tail(extents);
    const auto tile_stride =
        domain_product(specfem::experimental::layout::c<B>, tail, empty);
    return specfem::experimental::layout_impl::tuple_prepend(
        specfem::experimental::layout::make_tuple(
            specfem::experimental::layout::c<std::size_t{ 1 }>, tile_stride),
        domain_strides(tail, specfem::experimental::layout::c<B>, empty));
  }
}

// Static extents become integral constants; dynamic extents keep the index
// type of the extents object.
template <std::size_t I, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto domain_extent(const Extents &extents) {
  if constexpr (Extents::static_extent(I) != std::dynamic_extent) {
    return specfem::experimental::layout::c<Extents::static_extent(I)>;
  } else {
    return extents.extent(I);
  }
}

template <typename Extents, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr auto
domain_extents(const Extents &extents, std::index_sequence<I...>) {
  return specfem::experimental::layout::make_tuple(
      domain_extent<I>(extents)...);
}

template <std::size_t B, typename Extents>
KOKKOS_INLINE_FUNCTION constexpr auto make_domain_base(const Extents &extents) {
  static_assert(B > 0, "domain layout tile size must be positive");
  static_assert(Extents::rank() > 0, "domain layout requires positive rank");
  const auto logical =
      domain_extents(extents, std::make_index_sequence<Extents::rank()>{});
  bool empty = false;
  for (std::size_t r = 0; r < Extents::rank(); ++r) {
    empty = empty || extents.extent(r) == 0;
  }
  const auto shape = domain_shape<B>(logical);
  const auto strides = domain_strides_of<B>(logical, empty);
  if constexpr (B == 1) {
    return specfem::experimental::layout::make_layout(shape, strides);
  } else {
    return specfem::experimental::layout::make_layout(shape, strides, logical);
  }
}

template <typename Extents, std::size_t B>
using domain_base_t =
    decltype(make_domain_base<B>(std::declval<const Extents &>()));

// Static extent requested by one factory argument, or dynamic_extent.
template <typename T> struct ArgumentExtent {
  static constexpr std::size_t value = std::dynamic_extent;
};
template <typename T, T Value>
struct ArgumentExtent<std::integral_constant<T, Value>> {
  static_assert(Value >= 0, "layout leaf must be nonnegative");
  static_assert(static_cast<std::make_unsigned_t<T>>(Value) <
                    std::numeric_limits<std::size_t>::max(),
                "domain static extent overflow");
  static constexpr std::size_t value = static_cast<std::size_t>(Value);
};

template <typename... Args>
using deduced_extents_t =
    Kokkos::extents<std::size_t,
                    ArgumentExtent<std::remove_cvref_t<Args>>::value...>;

// Checks Kokkos leaves as preconditions: nonnegative values that fit the index
// type and agree with static extents.
template <typename Extents, std::size_t I, typename Arg>
KOKKOS_INLINE_FUNCTION constexpr void check_extent_argument(Arg arg) {
  using index_type = typename Extents::index_type;
  constexpr std::size_t fixed = Extents::static_extent(I);
  if constexpr (specfem::experimental::layout_impl::Constant<Arg>) {
    static_assert(Arg::value >= 0, "layout leaf must be nonnegative");
    if constexpr (fixed != std::dynamic_extent) {
      static_assert(static_cast<std::size_t>(Arg::value) == fixed,
                    "layout static extent mismatch");
    }
  } else {
    const auto value = specfem::experimental::layout_impl::integer(arg);
    if constexpr (std::numeric_limits<index_type>::digits <
                  std::numeric_limits<std::size_t>::digits) {
      specfem::experimental::layout_impl::require(
          value <=
              static_cast<std::size_t>(std::numeric_limits<index_type>::max()),
          "layout extent exceeds the extents index type");
    }
    if constexpr (fixed != std::dynamic_extent) {
      specfem::experimental::layout_impl::require(
          value == fixed, "layout static extent mismatch");
    }
  }
}

template <typename Extents, typename... Args, std::size_t... I>
KOKKOS_INLINE_FUNCTION constexpr Extents make_extents(std::index_sequence<I...>,
                                                      Args... args) {
  (check_extent_argument<Extents, I>(args), ...);
  return Extents(args...);
}

} // namespace specfem::datatype::impl
/** @endcond */

namespace specfem::datatype {

/**
 * @brief Hierarchical layout of a field over spectral elements.
 *
 * The first extent counts elements. For B > 1 the first mode is
 * (c<B>, ceil(N/B)): lanes of one storage tile are contiguous, the other axes
 * follow, and the tile index is slowest. The element count is recorded as the
 * logical extent of that mode, so padding lanes are invalid and extent(0) is N.
 * For B = 1 the layout is plain LayoutLeft. Queries, transformations and
 * coordinate access are those of the base Layout.
 *
 * @tparam Extents Kokkos extents type. Dynamic leaves keep its index type and
 * static extents stay integral constants.
 * @tparam B Positive storage tile size, defaulting to the backend tile size.
 */
template <typename Extents, std::size_t B = domain_tile_size>
class DomainLayout : public impl::domain_base_t<Extents, B> {
  using base_type = impl::domain_base_t<Extents, B>;

public:
  /// The Layout this mapping describes. DomainLayout adds no state and no
  /// validity of its own, so derived mappings treat it as that Layout.
  using layout_type = base_type;
  using extents_type = Extents;
  static constexpr std::size_t tile_size = B;

  /** @brief Disabled mapping, the empty state of a default-constructed view.
   */
  KOKKOS_INLINE_FUNCTION constexpr DomainLayout() : base_type() {
    static_assert(sizeof(DomainLayout) == sizeof(base_type),
                  "DomainLayout must not add data to its Layout");
  }

  /** @brief Build the layout for a Kokkos extents object.
   * @param extents Logical extents excluding padding. */
  KOKKOS_INLINE_FUNCTION constexpr explicit DomainLayout(const Extents &extents)
      : base_type(impl::make_domain_base<B>(extents)) {
    static_assert(sizeof(DomainLayout) == sizeof(base_type),
                  "DomainLayout must not add data to its Layout");
  }

  /**
   * @brief Build the layout from one logical extent per axis.
   *
   * Follows Kokkos::extents construction. Integer arguments convert to the
   * index type. Integral constants must match static extents. Negative values
   * and values that do not fit the index type abort in builds with checks.
   * @tparam Args Non-boolean integer or integral-constant types.
   * @param args Logical extents excluding padding.
   */
  template <typename... Args>
    requires(sizeof...(Args) == Extents::rank() && sizeof...(Args) > 0 &&
             (specfem::experimental::layout_impl::ExtentLike<Args> && ...) &&
             std::is_constructible_v<Extents, Args...>)
  KOKKOS_INLINE_FUNCTION constexpr explicit DomainLayout(Args... args)
      : DomainLayout(impl::make_extents<Extents>(
            std::index_sequence_for<Args...>{}, args...)) {}
};

/**
 * @brief Build a domain layout from one logical extent per axis.
 *
 * The extents type follows Kokkos deduction: std::size_t indices, with an
 * integral-constant argument giving a static extent.
 * @tparam B Positive storage tile size, defaulting to the backend tile size.
 * @param args Logical extents excluding padding; the first counts elements.
 * @return DomainLayout for those extents.
 */
template <std::size_t B = domain_tile_size, typename... Args>
  requires(sizeof...(Args) > 0 &&
           (specfem::experimental::layout_impl::ExtentLike<Args> && ...))
KOKKOS_INLINE_FUNCTION constexpr auto make_domain_layout(Args... args) {
  return DomainLayout<impl::deduced_extents_t<Args...>, B>(args...);
}

/**
 * @brief Build a domain layout from a Kokkos extents object.
 * @tparam B Positive storage tile size, defaulting to the backend tile size.
 * @param extents Logical extents; dynamic leaves keep its index type.
 * @return DomainLayout for those extents.
 */
template <std::size_t B = domain_tile_size, typename IndexType,
          std::size_t... E>
KOKKOS_INLINE_FUNCTION constexpr auto
make_domain_layout(const Kokkos::extents<IndexType, E...> &extents) {
  return DomainLayout<Kokkos::extents<IndexType, E...>, B>(extents);
}

/**
 * @brief Allocate a managed field over a domain layout.
 * @tparam T Element type.
 * @tparam B Positive storage tile size, defaulting to the backend tile size.
 * @tparam MemorySpace Allocation memory space.
 * @param label Kokkos allocation label.
 * @param args Logical extents; the first counts elements.
 * @return Managed view whose mapping is make_domain_layout<B>(args...).
 */
template <
    typename T, std::size_t B = domain_tile_size,
    typename MemorySpace = typename Kokkos::DefaultExecutionSpace::memory_space,
    typename... Args>
  requires(sizeof...(Args) > 0 &&
           (specfem::experimental::layout_impl::ExtentLike<Args> && ...))
auto make_domain_view(const std::string &label, Args... args) {
  const auto mapping = make_domain_layout<B>(args...);
  return specfem::experimental::layout::ManagedView<
      T, std::remove_cv_t<decltype(mapping)>, MemorySpace>(label, mapping);
}

} // namespace specfem::datatype
