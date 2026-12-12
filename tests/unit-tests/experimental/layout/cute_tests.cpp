#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#endif
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/cute.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/transform.hpp"
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace hl = specfem::experimental::layout;

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#define CUTE_SUITE LayoutCuteDebug
#else
#define CUTE_SUITE LayoutCute
#endif

namespace specfem::testing::cute_impl {

template <typename Export, std::size_t... I>
KOKKOS_INLINE_FUNCTION std::size_t box_size(const Export &exported,
                                            std::index_sequence<I...>) {
  return (std::size_t{ 1 } * ... *
          static_cast<std::size_t>(cute::get<I>(exported.end) -
                                   cute::get<I>(exported.begin)));
}

// Decompose a flat index over the valid box, first mode fastest, and compare
// the exported offset with the view's offset at that coordinate.
template <typename View, typename Export, std::size_t... I>
KOKKOS_INLINE_FUNCTION bool
offset_matches(const View &view, const Export &exported, std::size_t index,
               std::size_t displacement, std::index_sequence<I...>) {
  std::size_t coordinate[sizeof...(I)]{};
  ((coordinate[I] =
        static_cast<std::size_t>(cute::get<I>(exported.begin)) +
        index % static_cast<std::size_t>(cute::get<I>(exported.end) -
                                         cute::get<I>(exported.begin)),
    index /= static_cast<std::size_t>(cute::get<I>(exported.end) -
                                      cute::get<I>(exported.begin))),
   ...);
  const std::size_t expected = view.offset(coordinate[I]...);
  const std::size_t actual = static_cast<std::size_t>(
      exported.tensor.layout()(static_cast<int>(coordinate[I])...));
  return displacement + actual == expected;
}

// Check every valid coordinate on the host and in a kernel, with exports made
// on the host and on the device.
template <typename View>
void expect_offsets(const View &view, std::size_t displacement) {
  constexpr auto modes = std::make_index_sequence<View::rank()>{};
  const auto exported = view.to_cute();
  const std::size_t count = box_size(exported, modes);
  ASSERT_GT(count, 0);

  std::size_t host_errors = 0;
  for (std::size_t index = 0; index < count; ++index) {
    host_errors += !offset_matches(view, exported, index, displacement, modes);
  }
  EXPECT_EQ(host_errors, 0);

  std::size_t device_errors = 0;
  Kokkos::parallel_reduce(
      "layout_cute_offsets",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, count),
      KOKKOS_LAMBDA(std::size_t index, std::size_t &errors) {
        const auto device_export = view.to_cute();
        errors +=
            !offset_matches(view, exported, index, displacement, modes) ||
            !offset_matches(view, device_export, index, displacement, modes) ||
            cute::raw_pointer_cast(device_export.tensor.data()) !=
                cute::raw_pointer_cast(exported.tensor.data());
      },
      device_errors);
  EXPECT_EQ(device_errors, 0);
}

template <typename Export, std::size_t... I>
void expect_empty_box(const Export &exported, std::index_sequence<I...>) {
  EXPECT_EQ(cute::raw_pointer_cast(exported.tensor.data()), nullptr);
  EXPECT_EQ((std::array{ cute::get<I>(exported.begin)... }),
            (std::array{ (static_cast<void>(I), 0)... }));
  EXPECT_EQ((std::array{ cute::get<I>(exported.end)... }),
            (std::array{ (static_cast<void>(I), 0)... }));
}

using Dim3Extents =
    Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 5, 5, 5>;
using Tile4Mapping = specfem::datatype::DomainLayout<Dim3Extents, 4>;
using Dim2Extents = Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 5>;

} // namespace specfem::testing::cute_impl

TEST(CUTE_SUITE, Tile4Offsets) {
  namespace impl = specfem::testing::cute_impl;
  const hl::ManagedView<float, impl::Tile4Mapping> view(
      "tile4", impl::Tile4Mapping(10, 5, 5, 5));
  // The note's literal type reverses the three GLL modes of the root.
  const auto reversed = hl::permute<hl::ModePath<>, 0, 3, 2, 1>(view);

  const auto [tensor, begin, end] = view.to_cute();
  const auto reversed_export = reversed.to_cute();
  using _1 = cute::Int<1>;
  using _4 = cute::Int<4>;
  using _5 = cute::Int<5>;
  using _20 = cute::Int<20>;
  using _100 = cute::Int<100>;
  using _500 = cute::Int<500>;
  using Shape = cute::tuple<cute::tuple<_4, int>, _5, _5, _5>;
  static_assert(
      std::is_same_v<std::remove_cvref_t<decltype(tensor.layout())>,
                     cute::Layout<Shape, cute::tuple<cute::tuple<_1, _500>, _4,
                                                     _20, _100>>>);
  static_assert(
      std::is_same_v<
          std::remove_cvref_t<decltype(reversed_export.tensor.layout())>,
          cute::Layout<Shape,
                       cute::tuple<cute::tuple<_1, _500>, _100, _20, _4>>>);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(begin)>,
                               cute::tuple<int, int, int, int>>);
  EXPECT_EQ((cute::get<0, 1>(tensor.shape())), 3);
  EXPECT_EQ(cute::raw_pointer_cast(tensor.data()), view.flat_storage().data());
  EXPECT_EQ(cute::get<0>(begin), 0);
  EXPECT_EQ(cute::get<0>(end), 10);
  EXPECT_EQ(cute::get<3>(end), 5);
  EXPECT_EQ(cute::get<0>(reversed_export.end), 10);

  impl::expect_offsets(view, 0);
  impl::expect_offsets(reversed, 0);
}

TEST(CUTE_SUITE, RootBounds) {
  namespace impl = specfem::testing::cute_impl;
  using Flat = specfem::datatype::DomainLayout<impl::Dim2Extents, 1>;
  using Padded = specfem::datatype::DomainLayout<impl::Dim2Extents, 4>;

  int flat_data[50]{};
  const auto flat = hl::make_view(flat_data, 50, Flat(10, 5));
  const auto flat_export = flat.to_cute();
  EXPECT_EQ(cute::raw_pointer_cast(flat_export.tensor.data()), flat_data);
  EXPECT_EQ(cute::get<0>(flat_export.end), 10);
  EXPECT_EQ(cute::get<1>(flat_export.end), 5);
  impl::expect_offsets(flat, 0);

  const hl::ManagedView<int, Padded> padded("padded", Padded(10, 5));
  const auto padded_export = padded.to_cute();
  // The envelope keeps the padding lanes; the box excludes them.
  EXPECT_EQ(cute::size<0>(padded_export.tensor), 12);
  EXPECT_EQ(cute::get<0>(padded_export.end), 10);
  EXPECT_EQ(cute::get<1>(padded_export.end), 5);
  impl::expect_offsets(padded, 0);

  const int *const_data = flat_data;
  const auto read_only = hl::make_view(const_data, 50, Flat(10, 5));
  const auto read_only_export = read_only.to_cute();
  static_assert(std::is_same_v<decltype(cute::raw_pointer_cast(
                                   read_only_export.tensor.data())),
                               const int *>);
  impl::expect_offsets(read_only, 0);

  const auto displaced_mapping =
      specfem::experimental::layout_impl::LayoutAccess::derive(
          hl::make_tuple(3, hl::c<4>), hl::make_tuple(hl::c<1>, 3), true,
          std::size_t{ 7 });
  int displaced_data[19]{};
  const auto displaced = hl::make_view(displaced_data, 19, displaced_mapping);
  const auto displaced_export = displaced.to_cute();
  EXPECT_EQ(cute::raw_pointer_cast(displaced_export.tensor.data()),
            displaced_data + 7);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(cute::get<1>(
                                   displaced_export.tensor.stride()))>,
                               std::int64_t>);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(cute::get<0>(
                                   displaced_export.tensor.shape()))>,
                               int>);
  impl::expect_offsets(displaced, 7);
}

TEST(CUTE_SUITE, Empty) {
  namespace impl = specfem::testing::cute_impl;
  constexpr auto modes = std::make_index_sequence<2>{};

  const auto disabled = hl::make_layout(hl::make_tuple(4, hl::c<5>),
                                        hl::make_tuple(1, hl::c<4>), false);
  const auto disabled_export =
      hl::make_view(static_cast<int *>(nullptr), 0, disabled).to_cute();
  impl::expect_empty_box(disabled_export, modes);
  EXPECT_EQ(cute::get<0>(disabled_export.tensor.shape()), 0);
  EXPECT_EQ(cute::get<0>(disabled_export.tensor.stride()), 0);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(cute::get<1>(
                                   disabled_export.tensor.shape()))>,
                               cute::Int<5>>);

  const auto zero_bound = hl::make_layout(
      hl::make_tuple(4, 5), hl::make_tuple(1, 4), hl::make_tuple(0, 5));
  int data[20]{};
  const auto zero_export = hl::make_view(data, 20, zero_bound).to_cute();
  impl::expect_empty_box(zero_export, modes);
  EXPECT_EQ(cute::get<0>(zero_export.tensor.shape()), 0);
  EXPECT_EQ(cute::get<1>(zero_export.tensor.shape()), 0);
  EXPECT_EQ(cute::get<1>(zero_export.tensor.stride()), 0);

  const auto fixed = hl::make_layout(hl::make_tuple(hl::c<4>, hl::c<5>),
                                     hl::make_tuple(hl::c<1>, hl::c<4>), false);
  const auto fixed_export =
      hl::make_view(static_cast<int *>(nullptr), 0, fixed).to_cute();
  impl::expect_empty_box(fixed_export, modes);
  static_assert(std::is_same_v<
                std::remove_cvref_t<decltype(fixed_export.tensor.layout())>,
                cute::Layout<cute::tuple<cute::Int<4>, cute::Int<5>>,
                             cute::tuple<cute::Int<1>, cute::Int<4>>>>);

  using ZeroExport = std::remove_cvref_t<decltype(zero_export)>;
  const ZeroExport value_initialized{};
  impl::expect_empty_box(value_initialized, modes);
  EXPECT_EQ(cute::get<0>(value_initialized.tensor.shape()), 0);
  EXPECT_EQ(cute::get<1>(value_initialized.tensor.stride()), 0);

  const hl::ManagedView<float, impl::Tile4Mapping> unallocated;
  const auto unallocated_export = unallocated.to_cute();
  impl::expect_empty_box(unallocated_export, std::make_index_sequence<4>{});
  EXPECT_EQ((cute::get<0, 1>(unallocated_export.tensor.shape())), 0);
}

// A stride past INT_MAX exports exactly. The backing span is claimed, not
// allocated, and no element is dereferenced.
TEST(CUTE_SUITE, WideStride) {
  constexpr auto wide =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  int value = 0;
  const auto view = hl::make_view(
      &value, wide + 1,
      hl::make_layout(hl::make_tuple(std::size_t{ 2 }), hl::make_tuple(wide)));
  const auto exported = view.to_cute();
  static_assert(
      std::is_same_v<
          std::remove_cvref_t<decltype(cute::get<0>(exported.tensor.stride()))>,
          std::int64_t>);
  EXPECT_EQ(exported.tensor.layout()(1), static_cast<std::int64_t>(wide));
  EXPECT_EQ(cute::get<0>(exported.end), 2);
}

// The extent check runs in release builds too.
TEST(CUTE_SUITE, LeafOverflow) {
  constexpr auto wide =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  int value = 0;
  const auto view = hl::make_view(
      &value, wide,
      hl::make_layout(hl::make_tuple(wide), hl::make_tuple(std::size_t{ 1 })));
  EXPECT_DEATH((void)view.to_cute(), "mode extent exceeds int range");
}

TEST(CUTE_SUITE, ModeExtentOverflow) {
  constexpr std::size_t side = std::size_t{ 1 } << 16;
  int value = 0;
  const auto view = hl::make_view(
      &value, side * side,
      hl::make_layout(hl::make_tuple(hl::make_tuple(side, side)),
                      hl::make_tuple(hl::make_tuple(std::size_t{ 1 }, side))));
  EXPECT_DEATH((void)view.to_cute(), "mode extent exceeds int range");
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  Kokkos::ScopeGuard guard(argc, argv);
  return RUN_ALL_TESTS();
}
