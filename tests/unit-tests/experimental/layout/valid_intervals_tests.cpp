#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#endif
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/transform.hpp"
#include <gtest/gtest.h>

#include <array>

namespace hl = specfem::experimental::layout;

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#define INTERVAL_SUITE LayoutValidIntervalsDebug
#else
#define INTERVAL_SUITE LayoutValidIntervals
#endif

namespace specfem::testing::valid_intervals_impl {

template <std::size_t I = 0, typename Object, typename Box, typename... Indices>
void expect_box_membership(const Object &object, const Box &box, bool inside,
                           Indices... indices) {
  if constexpr (I == Object::rank()) {
    EXPECT_EQ(object.valid(hl::make_tuple(indices...)), inside)
        << ::testing::PrintToString(std::array{ indices... });
  } else {
    const auto &mapping = [&]() -> const auto & {
      if constexpr (requires { object.layout(); }) {
        return object.layout();
      } else {
        return object;
      }
    }();
    const std::size_t extent =
        specfem::experimental::layout_impl::extent(hl::get<I>(mapping.shape()));
    for (std::size_t coord = 0; coord <= extent; ++coord) {
      expect_box_membership<I + 1>(object, box,
                                   inside && hl::get<I>(box.begin) <= coord &&
                                       coord < hl::get<I>(box.end),
                                   indices..., coord);
    }
  }
}

template <typename Object, std::size_t Rank, std::size_t... I>
void expect_box(const Object &object,
                const std::array<std::size_t, Rank> &begin,
                const std::array<std::size_t, Rank> &end,
                std::index_sequence<I...>) {
  const auto box = hl::valid_intervals(object);
  static_assert(std::is_same_v<decltype(hl::get<0>(box.begin)), std::size_t>);
  EXPECT_EQ((std::array{ hl::get<I>(box.begin)... }), begin);
  EXPECT_EQ((std::array{ hl::get<I>(box.end)... }), end);
  expect_box_membership(object, box, true);
}

template <typename Object>
void expect_box(const Object &object,
                const std::array<std::size_t, Object::rank()> &begin,
                const std::array<std::size_t, Object::rank()> &end) {
  expect_box(object, begin, end, std::make_index_sequence<Object::rank()>{});
}

// Query both boxes in a kernel. nvcc rejects device lambdas inside a gtest
// body, so the kernel lives here.
template <typename Root, typename Permuted>
int device_box_errors(const Root &mapping, const Permuted &permuted) {
  int errors = 0;
  Kokkos::parallel_reduce(
      "valid_interval_device_box", 1,
      KOKKOS_LAMBDA(int, int &count) {
        const auto root_box = hl::valid_intervals(mapping);
        const auto device_box = hl::valid_intervals(permuted);
        if (hl::get<0>(root_box.begin) != 0 || hl::get<0>(root_box.end) != 10 ||
            hl::get<1>(root_box.begin) != 0 || hl::get<1>(root_box.end) != 5 ||
            hl::get<0>(device_box.begin) != 0 ||
            hl::get<0>(device_box.end) != 5 ||
            hl::get<1>(device_box.begin) != 0 ||
            hl::get<1>(device_box.end) != 10) {
          ++count;
        }
      },
      errors);
  return errors;
}

using TrimmedBase =
    decltype(hl::make_layout(hl::make_tuple(6, 3), hl::make_tuple(1, 6)));

struct TrimmedRoot : TrimmedBase {
  KOKKOS_INLINE_FUNCTION TrimmedRoot()
      : TrimmedBase(hl::make_tuple(6, 3), hl::make_tuple(1, 6)) {}

  template <typename Coordinate>
  KOKKOS_INLINE_FUNCTION bool valid(const Coordinate &coord) const {
    const auto row = hl::get<0>(coord);
    return TrimmedBase::valid(coord) && 2 <= row && row < 5;
  }
};

// Claims rows [2, 9) on a mode of extent 6, so the box leaves the envelope.
struct OverreachingRoot : TrimmedBase {
  KOKKOS_INLINE_FUNCTION OverreachingRoot()
      : TrimmedBase(hl::make_tuple(6, 3), hl::make_tuple(1, 6)) {}
};

} // namespace specfem::testing::valid_intervals_impl

template <>
struct specfem::experimental::layout_impl::IntervalRule<
    specfem::testing::valid_intervals_impl::OverreachingRoot> {
  KOKKOS_INLINE_FUNCTION static constexpr auto
  apply(const specfem::testing::valid_intervals_impl::OverreachingRoot &) {
    return tuple_make(RuntimeInterval{ 2, 9 }, FullInterval{});
  }
};

template <>
struct specfem::experimental::layout_impl::IntervalRule<
    specfem::testing::valid_intervals_impl::TrimmedRoot> {
  KOKKOS_INLINE_FUNCTION static constexpr auto
  apply(const specfem::testing::valid_intervals_impl::TrimmedRoot &) {
    return tuple_make(RuntimeInterval{ 2, 5 }, FullInterval{});
  }
};

TEST(INTERVAL_SUITE, NestedRoot) {
  constexpr auto mapping = hl::make_layout(
      hl::make_tuple(hl::make_tuple(hl::c<4>, hl::c<3>), hl::c<5>),
      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<20>), hl::c<4>));
  constexpr auto box = hl::valid_intervals(mapping);
  static_assert(hl::get<0>(box.end) == 12 && hl::get<1>(box.end) == 5);

  int data[60]{};
  const auto view = hl::make_view(data, 60, mapping);
  specfem::testing::valid_intervals_impl::expect_box(view, { 0, 0 }, { 12, 5 });
}

TEST(INTERVAL_SUITE, BoundedRoot) {
  const auto mapping = hl::make_layout(
      hl::make_tuple(hl::make_tuple(hl::c<4>, 3), 5),
      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<20>), hl::c<4>),
      hl::make_tuple(10, 5));
  specfem::testing::valid_intervals_impl::expect_box(mapping, { 0, 0 },
                                                     { 10, 5 });
}

TEST(INTERVAL_SUITE, PaddedDomain) {
  using Extents = Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 5>;
  const specfem::datatype::DomainLayout<Extents, 4> mapping(10, 5);
  specfem::testing::valid_intervals_impl::expect_box(mapping, { 0, 0 },
                                                     { 10, 5 });
}

TEST(INTERVAL_SUITE, EmptyRoots) {
  const auto disabled =
      hl::make_layout(hl::make_tuple(4, hl::c<5>), hl::make_tuple(1, 4), false);
  const auto no_storage =
      hl::make_view(static_cast<int *>(nullptr), 0, disabled);
  specfem::testing::valid_intervals_impl::expect_box(no_storage, { 0, 0 },
                                                     { 0, 0 });

  const auto zero_bound = hl::make_layout(
      hl::make_tuple(4, 5), hl::make_tuple(1, 4), hl::make_tuple(0, 5));
  specfem::testing::valid_intervals_impl::expect_box(zero_bound, { 0, 0 },
                                                     { 0, 0 });
}

TEST(INTERVAL_SUITE, FullReorganizations) {
  const auto mapping = hl::make_layout(
      hl::make_tuple(hl::make_tuple(hl::c<4>, 3), 5),
      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<20>), hl::c<4>));
  const auto grouped = hl::group<hl::ModePath<>, 0, 2>(mapping);
  const auto expanded = hl::ungroup<hl::ModePath<0>>(mapping);
  const auto nested = hl::permute<hl::ModePath<0>, 1, 0>(mapping);
  const auto restored = hl::ungroup<hl::ModePath<0>>(grouped);
  specfem::testing::valid_intervals_impl::expect_box(grouped, { 0 }, { 60 });
  specfem::testing::valid_intervals_impl::expect_box(expanded, { 0, 0, 0 },
                                                     { 4, 3, 5 });
  specfem::testing::valid_intervals_impl::expect_box(nested, { 0, 0 },
                                                     { 12, 5 });
  specfem::testing::valid_intervals_impl::expect_box(restored, { 0, 0 },
                                                     { 12, 5 });
}

TEST(INTERVAL_SUITE, OrderPreservingReorganizationsCarryBounds) {
  const auto bounded = hl::make_layout(hl::make_tuple(hl::make_tuple(2, 3), 2),
                                       hl::make_tuple(hl::make_tuple(1, 2), 6),
                                       hl::make_tuple(5, 2));
  const auto wrapped = hl::group<hl::ModePath<>, 0, 1>(bounded);
  const auto unwrapped = hl::ungroup<hl::ModePath<0>>(wrapped);
  const auto nested_group = hl::group<hl::ModePath<0>, 0, 2>(bounded);
  const auto nested_ungroup = hl::ungroup<hl::ModePath<0, 0>>(nested_group);
  const auto identity = hl::permute<hl::ModePath<0>, 0, 1>(bounded);
  specfem::testing::valid_intervals_impl::expect_box(wrapped, { 0, 0 },
                                                     { 5, 2 });
  specfem::testing::valid_intervals_impl::expect_box(unwrapped, { 0, 0 },
                                                     { 5, 2 });
  specfem::testing::valid_intervals_impl::expect_box(nested_group, { 0, 0 },
                                                     { 5, 2 });
  specfem::testing::valid_intervals_impl::expect_box(nested_ungroup, { 0, 0 },
                                                     { 5, 2 });
  specfem::testing::valid_intervals_impl::expect_box(identity, { 0, 0 },
                                                     { 5, 2 });
}

#ifndef NDEBUG
TEST(INTERVAL_SUITE, RuleOutsideEnvelopeAborts) {
  const specfem::testing::valid_intervals_impl::OverreachingRoot mapping;
  EXPECT_DEATH((void)hl::valid_intervals(mapping),
               "interval rule exceeds the mode envelope");
}
#endif

TEST(INTERVAL_SUITE, PermutationCarriesLogicalBounds) {
  using Extents = Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 5>;
  const specfem::datatype::DomainLayout<Extents, 4> mapping(10, 5);
  const auto permuted = hl::permute<hl::ModePath<>, 1, 0>(mapping);
  specfem::testing::valid_intervals_impl::expect_box(permuted, { 0, 0 },
                                                     { 5, 10 });

  EXPECT_EQ(specfem::testing::valid_intervals_impl::device_box_errors(mapping,
                                                                      permuted),
            0);
}

TEST(INTERVAL_SUITE, CustomRootOptIn) {
  const specfem::testing::valid_intervals_impl::TrimmedRoot mapping;
  int data[18]{};
  const auto view = hl::make_view(data, 18, mapping);
  const auto permuted = hl::permute<hl::ModePath<>, 1, 0>(view);
  specfem::testing::valid_intervals_impl::expect_box(view, { 2, 0 }, { 5, 3 });
  specfem::testing::valid_intervals_impl::expect_box(permuted, { 0, 2 },
                                                     { 3, 5 });
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  Kokkos::ScopeGuard guard(argc, argv);
  return RUN_ALL_TESTS();
}
