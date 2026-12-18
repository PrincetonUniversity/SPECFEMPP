#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#define DERIVED_SUITE DerivedMappingDebug
#else
#define DERIVED_SUITE DerivedMapping
#endif
#include "restricted_mapping.hpp"
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/tile.hpp"
#include <gtest/gtest.h>
#include <type_traits>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

namespace specfem::testing::derived_mapping_impl {

constexpr std::size_t word = alignof(std::size_t);

constexpr std::size_t round_up(std::size_t bytes) {
  return (bytes + word - 1) / word * word;
}

// Upper bound for a tile or subview T(X): X itself, plus the new descriptor
// (shape, strides, displacement and enabled flag), one stored span, X's shape
// and the selectors. Every member is rounded up to a word, so interior padding
// is covered.
template <typename Result, typename Parent, typename Selectors>
constexpr std::size_t size_bound() {
  using shape = std::remove_cvref_t<decltype(std::declval<Result>().shape())>;
  using strides =
      std::remove_cvref_t<decltype(std::declval<Result>().strides())>;
  using displacement =
      std::remove_cvref_t<decltype(std::declval<Result>().displacement())>;
  using parent_shape =
      std::remove_cvref_t<decltype(std::declval<Parent>().shape())>;
  return sizeof(Parent) + round_up(sizeof(shape)) + round_up(sizeof(strides)) +
         round_up(sizeof(displacement)) + round_up(sizeof(bool)) + word +
         round_up(sizeof(parent_shape)) + round_up(sizeof(Selectors));
}

// A user mapping that is not a Layout.
struct Forwarding {
  using base =
      decltype(hl::make_layout(hl::make_tuple(4, 3), hl::make_tuple(1, 4)));
  base layout = hl::make_layout(hl::make_tuple(4, 3), hl::make_tuple(1, 4));
  KOKKOS_INLINE_FUNCTION static constexpr std::size_t rank() { return 2; }
  KOKKOS_INLINE_FUNCTION constexpr const auto &shape() const {
    return layout.shape();
  }
  KOKKOS_INLINE_FUNCTION constexpr const auto &strides() const {
    return layout.strides();
  }
  KOKKOS_INLINE_FUNCTION constexpr auto displacement() const {
    return layout.displacement();
  }
  KOKKOS_INLINE_FUNCTION constexpr auto envelope_size() const {
    return layout.envelope_size();
  }
  KOKKOS_INLINE_FUNCTION constexpr bool empty() const { return false; }
  // Smaller than the descriptor span: the last row is outside the domain.
  KOKKOS_INLINE_FUNCTION constexpr std::size_t required_span_size() const {
    return 8;
  }
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr bool valid(const Coordinate &c) const {
    return layout.valid(c) && layout.offset(c) < 8;
  }
  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto offset(const Coordinate &c) const {
    return layout.offset(c);
  }
};

} // namespace specfem::testing::derived_mapping_impl

namespace dm = specfem::testing::derived_mapping_impl;

// Reorganizations of a plain layout add no stored state.
TEST(DERIVED_SUITE, PlainReorganizationChainsKeepLayoutSize) {
  const auto dynamic =
      hl::make_layout(hl::make_tuple(2, 3), hl::make_tuple(1, 2));
  const auto p = hl::permute<hl::ModePath<>, 1, 0>(dynamic);
  const auto g = hl::group<hl::ModePath<>, 0, 2>(p);
  const auto u = hl::ungroup<hl::ModePath<0>>(g);
  const auto twice = hl::permute<hl::ModePath<>, 1, 0>(p);
  static_assert(sizeof(p) == sizeof(dynamic));
  static_assert(sizeof(g) == sizeof(dynamic));
  static_assert(sizeof(u) == sizeof(dynamic));
  // The same permutation twice repeats a step type.
  static_assert(sizeof(twice) == sizeof(dynamic));

  constexpr auto fixed = hl::make_layout(hl::make_tuple(hl::c<2>, hl::c<3>),
                                         hl::make_tuple(hl::c<1>, hl::c<2>));
  constexpr auto fixed_chain =
      hl::ungroup<hl::ModePath<0>>(hl::group<hl::ModePath<>, 0, 2>(
          hl::permute<hl::ModePath<>, 1, 0>(fixed)));
  static_assert(sizeof(fixed_chain) == sizeof(fixed));

  const auto nested = hl::make_layout(hl::make_tuple(hl::make_tuple(2, 3), 4),
                                      hl::make_tuple(hl::make_tuple(1, 2), 6));
  const auto deep = hl::permute<hl::ModePath<1>, 1, 0>(
      hl::permute<hl::ModePath<>, 1, 0>(nested));
  static_assert(sizeof(deep) == sizeof(nested));
  for (int c = 0; c < 4; ++c) {
    for (int b = 0; b < 3; ++b) {
      for (int a = 0; a < 2; ++a) {
        const auto coordinate = hl::make_tuple(c, hl::make_tuple(b, a));
        EXPECT_TRUE(deep.valid(coordinate));
        EXPECT_EQ(deep.offset(coordinate), a + 2 * b + 6 * c);
      }
    }
  }
}

// After the first transformation of a root, a reorganization adds nothing.
// All runtime leaves share one type, so reordering them adds no padding.
TEST(DERIVED_SUITE, ReorganizationOfDerivedMappingAddsNoState) {
  using index = std::size_t;
  const auto plain = hl::make_layout(hl::make_tuple(index{ 7 }, index{ 3 }),
                                     hl::make_tuple(index{ 1 }, index{ 7 }));
  const auto nested = hl::make_layout(
      hl::make_tuple(hl::make_tuple(hl::c<8>, index{ 3 }), index{ 2 }),
      hl::make_tuple(hl::make_tuple(hl::c<1>, index{ 16 }), hl::c<8>));
  const auto tiled = hl::tile(plain, index{ 4 }, hl::all);
  const auto ranged =
      hl::subview(nested, hl::range(index{ 0 }, index{ 13 }), hl::all);
  const auto tiled_subview =
      hl::subview(tiled, hl::all, hl::range(index{ 1 }, index{ 3 }));
  const auto domain = sd::make_domain_layout<32>(index{ 40 }, index{ 2 });
  const auto domain_once = hl::permute<hl::ModePath<>, 1, 0>(domain);
  const specfem::testing::layout_transform_impl::RestrictedMapping restricted;
  const auto restricted_once = hl::permute<hl::ModePath<>, 1, 0>(restricted);

  const auto expect_free = [](const auto &x) {
    const auto once = hl::permute<hl::ModePath<>, 1, 0>(x);
    const auto twice = hl::permute<hl::ModePath<>, 1, 0>(once);
    const auto thrice = hl::group<hl::ModePath<>, 0, 2>(twice);
    EXPECT_EQ(sizeof(once), sizeof(x));
    EXPECT_EQ(sizeof(twice), sizeof(x));
    EXPECT_EQ(sizeof(thrice), sizeof(x));
  };
  expect_free(tiled);
  expect_free(ranged);
  expect_free(tiled_subview);
  expect_free(domain_once);
  expect_free(restricted_once);

  // A domain root adds only its logical bounds, exactly as the Layout it
  // describes does. A user mapping root adds a copy of itself and its
  // required span.
  EXPECT_LE(sizeof(domain_once), sizeof(domain) + 2 * dm::word);
  using DomainBase = typename std::remove_cv_t<decltype(domain)>::layout_type;
  const DomainBase &base = domain;
  EXPECT_EQ(sizeof(domain_once),
            sizeof(hl::permute<hl::ModePath<>, 1, 0>(base)));
  EXPECT_LE(sizeof(restricted_once),
            sizeof(restricted) + sizeof(restricted) + dm::word);
}

TEST(DERIVED_SUITE, TileAndSubviewSizeBounds) {
  using index = std::size_t;
  const auto plain = hl::make_layout(hl::make_tuple(index{ 7 }, index{ 3 }),
                                     hl::make_tuple(index{ 1 }, index{ 7 }));
  const auto tiled = hl::tile(plain, index{ 4 }, hl::all);
  const auto retiled =
      hl::tile(hl::permute<hl::ModePath<>, 1, 0>(tiled), hl::all, hl::all);
  const auto fixed =
      hl::subview(plain, hl::range(index{ 0 }, index{ 2 }), index{ 1 });
  const auto fixed_tile = hl::subview(tiled, index{ 1 }, hl::all);
  using one = decltype(hl::make_tuple(index{}));
  EXPECT_LE(sizeof(tiled),
            (dm::size_bound<decltype(tiled), decltype(plain), one>()));
  // The tile of a tile keeps the first tile's step.
  EXPECT_LE(sizeof(retiled),
            (dm::size_bound<decltype(retiled),
                            decltype(hl::permute<hl::ModePath<>, 1, 0>(tiled)),
                            one>()));
  // A runtime selector gives the subview a runtime displacement.
  static_assert(std::is_same_v<decltype(fixed.displacement()), std::size_t>);
  EXPECT_LE(
      sizeof(fixed),
      (dm::size_bound<decltype(fixed), decltype(plain),
                      decltype(hl::make_tuple(index{}, index{}, index{}))>()));
  EXPECT_LE(sizeof(fixed_tile),
            (dm::size_bound<decltype(fixed_tile), decltype(tiled), one>()));
  // Strides and intermediate descriptors are never copied: the derived chain
  // is smaller than a descriptor per level.
  EXPECT_LT(sizeof(retiled), 3 * sizeof(plain));
}

// A 3-cycle is not its own inverse. Composing it with a group and an ungroup
// on a mapping with holes checks the inversion order of every step.
TEST(DERIVED_SUITE, ThreeCycleComposition) {
  const specfem::testing::layout_transform_impl::RestrictedMapping parent;
  const auto flat = hl::ungroup<hl::ModePath<0>>(parent);         // (a, b, c)
  const auto cycled = hl::permute<hl::ModePath<>, 1, 2, 0>(flat); // (b, c, a)
  const auto grouped = hl::group<hl::ModePath<>, 0, 2>(cycled);   // ((b, c), a)
  const auto swapped =
      hl::permute<hl::ModePath<0>, 1, 0>(grouped);         // ((c, b), a)
  const auto back = hl::ungroup<hl::ModePath<0>>(swapped); // (c, b, a)
  const auto restored = hl::permute<hl::ModePath<>, 2, 1, 0>(back);
  for (int c = 0; c < 2; ++c) {
    for (int b = 0; b < 3; ++b) {
      for (int a = 0; a < 2; ++a) {
        const bool expected =
            !(c == 0 && b == 0 && a == 1) && !(c == 1 && b == 2);
        const std::size_t offset = a + 2 * b + 6 * c;
        EXPECT_EQ(flat.valid(hl::make_tuple(a, b, c)), expected);
        EXPECT_EQ(cycled.valid(hl::make_tuple(b, c, a)), expected);
        EXPECT_EQ(grouped.valid(hl::make_tuple(b + 3 * c, a)), expected);
        EXPECT_EQ(grouped.valid(hl::make_tuple(hl::make_tuple(b, c), a)),
                  expected);
        EXPECT_EQ(swapped.valid(hl::make_tuple(c + 2 * b, a)), expected);
        EXPECT_EQ(back.valid(hl::make_tuple(c, b, a)), expected);
        EXPECT_EQ(restored.valid(hl::make_tuple(a, b, c)), expected);
        if (expected) {
          EXPECT_EQ(cycled.offset(hl::make_tuple(b, c, a)), offset);
          EXPECT_EQ(swapped.offset(hl::make_tuple(c + 2 * b, a)), offset);
          EXPECT_EQ(restored.offset(hl::make_tuple(a, b, c)), offset);
        }
      }
    }
  }
}

// A subview that fixes a reorganized nested mode turns it into a scalar. Lower
// levels must expand that scalar with their own shape before inverting.
TEST(DERIVED_SUITE, ScalarizedCoordinateBelowSubview) {
  const auto domain = sd::make_domain_layout<32>(40, 2);
  const auto lanes_slow = hl::permute<hl::ModePath<0>, 1, 0>(domain);
  for (int k = 0; k < 64; ++k) {
    // Shape (tiles, lanes) = (2, 32): k is tile k % 2, lane k / 2.
    const int element = k / 2 + 32 * (k % 2);
    const auto fixed = hl::subview(lanes_slow, k, hl::all);
    for (int j = 0; j < 2; ++j) {
      const bool expected = element < 40;
      EXPECT_EQ(fixed.valid(hl::make_tuple(j)), expected) << k;
      EXPECT_EQ(lanes_slow.valid(hl::make_tuple(k, j)), expected) << k;
      if (expected) {
        EXPECT_EQ(fixed.offset(hl::make_tuple(j)),
                  domain.offset(hl::make_tuple(element, j)));
      }
    }
  }
}

// A reorganization between a nested-range subview and a tile, in both orders.
TEST(DERIVED_SUITE, NestedRangeTailAcrossReorganizationAndTile) {
  const auto m =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<8>, 3), 2),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, 16), hl::c<8>));
  const auto s = hl::subview(m, hl::range(hl::c<0>, 13), hl::all);
  const auto tile_after =
      hl::tile(hl::permute<hl::ModePath<>, 1, 0>(s), hl::all, hl::c<4>);
  const auto permute_after =
      hl::permute<hl::ModePath<>, 1, 0>(hl::tile(s, hl::c<4>, hl::all));
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 16; ++i) {
      const bool expected = i < 13;
      const std::size_t offset = i % 8 + 16 * (i / 8) + 8 * j;
      EXPECT_EQ(tile_after.valid(hl::make_tuple(j, i)), expected) << i;
      EXPECT_EQ(permute_after.valid(hl::make_tuple(j, i)), expected) << i;
      if (expected) {
        EXPECT_EQ(tile_after.offset(hl::make_tuple(j, i)), offset);
        EXPECT_EQ(permute_after.offset(hl::make_tuple(j, i)), offset);
      }
    }
  }
}

// Holes from every root and step type survive reorganization chains.
TEST(DERIVED_SUITE, HolesSurviveReorganizationChains) {
  const auto chain = [](const auto &x) {
    return hl::ungroup<hl::ModePath<0>>(
        hl::group<hl::ModePath<>, 0, 2>(hl::permute<hl::ModePath<>, 1, 0>(x)));
  };
  // Partial last tile: element t + 4 k < 7.
  const auto plain =
      hl::make_layout(hl::make_tuple(7, 3), hl::make_tuple(1, 7));
  const auto tiled = chain(hl::tile(plain, 4, hl::all)); // (j, (t, k))
  // Domain bounds: element < 40.
  const auto domain = chain(sd::make_domain_layout<32>(40, 2));
  // Subview of a tile: tile rows 1 and 2 only.
  const auto sub_tile =
      chain(hl::subview(hl::tile(plain, 4, hl::all), hl::all, hl::range(1, 3)));
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 8; ++i) {
      EXPECT_EQ(tiled.valid(hl::make_tuple(j, i)), i < 7);
      if (j < 2) {
        EXPECT_EQ(sub_tile.valid(hl::make_tuple(j, i)), i < 7);
        if (i < 7) {
          EXPECT_EQ(sub_tile.offset(hl::make_tuple(j, i)),
                    plain.offset(hl::make_tuple(i, j + 1)));
        }
      }
    }
  }
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 64; ++i) {
      EXPECT_EQ(domain.valid(hl::make_tuple(j, i)), i < 40);
    }
  }
}

TEST(DERIVED_SUITE, StaticOffsetsThroughSubviewAndTile) {
  constexpr auto m = hl::make_layout(hl::make_tuple(hl::c<4>, hl::c<3>),
                                     hl::make_tuple(hl::c<1>, hl::c<4>));
  constexpr auto s = hl::subview(m, hl::c<1>, hl::all);
  static_assert(std::is_same_v<decltype(s.offset(hl::make_tuple(hl::c<2>))),
                               std::integral_constant<std::size_t, 9>>);
  constexpr auto t = hl::tile(m, hl::c<2>, hl::all);
  constexpr auto pt = hl::permute<hl::ModePath<>, 1, 0>(t);
  static_assert(
      std::is_same_v<decltype(pt.offset(hl::make_tuple(
                         hl::c<2>, hl::make_tuple(hl::c<1>, hl::c<1>)))),
                     std::integral_constant<std::size_t, 11>>);
  static_assert(sizeof(pt) == sizeof(t));
}

// Derived mappings of a user mapping keep its required span, bounded by a
// subview's descriptor.
TEST(DERIVED_SUITE, UserMappingRootSpans) {
  const dm::Forwarding root;
  const auto p = hl::permute<hl::ModePath<>, 1, 0>(root);
  const auto t = hl::tile(p, hl::all, 2);
  // The descriptor span is 4, below the parent's 8.
  const auto s = hl::subview(t, hl::range(0, 1), hl::all);
  // The descriptor span is 12, above the parent's 8.
  const auto whole = hl::subview(p, hl::all, hl::all);
  EXPECT_EQ(p.required_span_size(), 8u);
  EXPECT_EQ(t.required_span_size(), 8u);
  EXPECT_EQ(s.required_span_size(), 4u);
  EXPECT_EQ(whole.required_span_size(), 8u);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(p.valid(hl::make_tuple(i, j)), j + 4 * i < 8);
    }
  }
}

#ifdef NDEBUG
// Release builds skip the selector checks. valid() still rejects the result of
// an out-of-range runtime index, as it did before mappings dropped their
// parent copies. Debug builds abort at construction instead.
TEST(DERIVED_SUITE, InvalidRuntimeSelectorStaysInvalidInRelease) {
  const auto plain =
      hl::make_layout(hl::make_tuple(10, 4), hl::make_tuple(1, 10));
  int index = 12;
  const auto fixed = hl::subview(plain, index, hl::all);
  const auto reorganized = hl::permute<hl::ModePath<>, 0>(fixed);
  for (int j = 0; j < 4; ++j) {
    EXPECT_FALSE(fixed.valid(hl::make_tuple(j)));
    EXPECT_FALSE(reorganized.valid(hl::make_tuple(j)));
  }
}
#endif

TEST(DERIVED_SUITE, DerivedMappingsAreTransformedAndNotDefaultConstructible) {
  const auto plain =
      hl::make_layout(hl::make_tuple(2, 3), hl::make_tuple(1, 2));
  using permuted = decltype(hl::permute<hl::ModePath<>, 1, 0>(plain));
  using tiled = decltype(hl::tile(plain, 2, hl::all));
  static_assert(permuted::is_transformed);
  static_assert(tiled::is_transformed);
  static_assert(!std::is_default_constructible_v<permuted>);
  static_assert(!std::is_default_constructible_v<tiled>);
}

namespace specfem::testing::derived_mapping_impl {
void expect_device_validity();
} // namespace specfem::testing::derived_mapping_impl

// Hole data must reach the device in every build, for tail masking.
void specfem::testing::derived_mapping_impl::expect_device_validity() {
  const auto plain =
      hl::make_layout(hl::make_tuple(7, 3), hl::make_tuple(1, 7));
  const auto chain = hl::permute<hl::ModePath<>, 1, 0>(
      hl::subview(hl::tile(plain, 4, hl::all), hl::all, hl::range(1, 3)));
  Kokkos::View<int *> count("count", 1);
  Kokkos::parallel_for(
      "derived_validity", 16, KOKKOS_LAMBDA(int i) {
        if (chain.valid(hl::make_tuple(i / 8, i % 8))) {
          Kokkos::atomic_add(&count(0), 1);
        }
      });
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, count);
  EXPECT_EQ(host(0), 14);
}

TEST(DERIVED_SUITE, DeviceValidity) {
  specfem::testing::derived_mapping_impl::expect_device_validity();
}

namespace specfem::testing::derived_mapping_impl {
class DerivedMappingEnvironment : public ::testing::Environment {
public:
  void SetUp() override { Kokkos::initialize(); }
  void TearDown() override { Kokkos::finalize(); }
};
} // namespace specfem::testing::derived_mapping_impl

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new specfem::testing::derived_mapping_impl::DerivedMappingEnvironment);
  return RUN_ALL_TESTS();
}
