// Overrides NDEBUG for this file only. Keep each target single-source and
// NO_UNITY, because other files would see a different layout.hpp (ODR).
#if LAYOUT_COMPILE_DEBUG
#undef NDEBUG
#else
#ifndef NDEBUG
#define NDEBUG
#endif
#endif
#include "specfem/experimental/layout/physical.hpp"
#include "specfem/experimental/layout/tile.hpp"
#include <limits>
#include <utility>

namespace hl = specfem::experimental::layout;
constexpr auto maximum = std::numeric_limits<std::size_t>::max();

// Seven valid elements padded to one 32-lane tile, as a GPU domain layout.
constexpr auto padded() {
  return hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<32>, hl::c<1>)),
                         hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<32>)),
                         hl::make_tuple(hl::c<7>));
}

// The same tile with a second, runtime axis of extent two.
inline auto padded_2d() {
  return hl::make_layout(
      hl::make_tuple(hl::make_tuple(hl::c<32>, hl::c<1>), 2),
      hl::make_tuple(hl::make_tuple(hl::c<1>, std::size_t{ 64 }), hl::c<32>),
      hl::make_tuple(hl::c<7>, 2));
}

// Copy assignment keeps self pointing at the object, so it is not trivially
// copyable.
struct SelfReference {
  SelfReference *self = this;
  SelfReference() = default;
  SelfReference(const SelfReference &) : self(this) {}
  SelfReference &operator=(const SelfReference &) { return *this; }
};

void construct_layout() {
#if LAYOUT_COMPILE_CASE == 1
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::make_tuple(2, 3)), hl::make_tuple(1));
#elif LAYOUT_COMPILE_CASE == 2
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<-1>, 2), hl::make_tuple(1, 2));
#elif LAYOUT_COMPILE_CASE == 3
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(2, 2), hl::make_tuple(hl::c<-1>, 2));
#elif LAYOUT_COMPILE_CASE == 4
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<maximum>, hl::c<2>),
                      hl::make_tuple(hl::c<1>, hl::c<1>));
#elif LAYOUT_COMPILE_CASE == 5
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>));
#elif LAYOUT_COMPILE_CASE == 6
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<3>), hl::make_tuple(hl::c<maximum>));
#elif LAYOUT_COMPILE_CASE == 7
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<1>));
  [[maybe_unused]] const auto offset = mapping.offset(hl::make_tuple(hl::c<4>));
#elif LAYOUT_COMPILE_CASE == 8
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(4), hl::make_tuple(1));
  [[maybe_unused]] const auto offset = mapping.offset(hl::make_tuple(1, 2));
#elif LAYOUT_COMPILE_CASE == 9
  [[maybe_unused]] constexpr auto mapping =
      hl::make_layout(hl::make_tuple(2), hl::make_tuple(maximum));
#elif LAYOUT_COMPILE_CASE == 10
  [[maybe_unused]] constexpr auto mapping =
      hl::make_layout(hl::make_tuple(2), hl::make_tuple(1));
  [[maybe_unused]] constexpr auto view =
      hl::make_view(static_cast<int *>(nullptr), 2, mapping);
#elif LAYOUT_COMPILE_CASE == 11
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<2>, hl::c<2>), hl::make_tuple(hl::c<maximum>, 1));

#elif LAYOUT_COMPILE_CASE == 12
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<4>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto offset =
      mapping.offset(hl::make_tuple(hl::c<4>, 0));
#elif LAYOUT_COMPILE_CASE == 13
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(4), hl::make_tuple(1));
  [[maybe_unused]] const auto offset =
      mapping.offset(hl::make_tuple(hl::c<-1>));

#elif LAYOUT_COMPILE_CASE == 14
  [[maybe_unused]] constexpr auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>), true);
#elif LAYOUT_COMPILE_CASE == 15
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>), false);
#elif LAYOUT_COMPILE_CASE == 16
  bool enabled = true;
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>), enabled);

#elif LAYOUT_COMPILE_CASE == 17
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<3>, hl::c<2>), hl::make_tuple(hl::c<1>, hl::c<0>));
#elif LAYOUT_COMPILE_CASE == 18
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(hl::c<4>, hl::c<2>), hl::make_tuple(hl::c<1>, hl::c<2>));
#elif LAYOUT_COMPILE_CASE == 19
  [[maybe_unused]] const auto mapping = hl::make_layout(
      hl::make_tuple(
          hl::make_tuple(hl::c<4>, hl::make_tuple(hl::c<2>, hl::c<2>)),
          hl::c<3>),
      hl::make_tuple(
          hl::make_tuple(hl::c<1>, hl::make_tuple(hl::c<8>, hl::c<8>)),
          hl::c<32>));
#elif LAYOUT_COMPILE_CASE == 20
  [[maybe_unused]] constexpr auto mapping =
      hl::make_layout(hl::make_tuple(4, 2), hl::make_tuple(1, 2));
#elif LAYOUT_COMPILE_CASE == 21
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<2>, hl::c<2>),
                      hl::make_tuple(hl::c<1>, hl::c<1>), false);
#elif LAYOUT_COMPILE_CASE == 22
  bool enabled = true;
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<3>, hl::c<2>),
                      hl::make_tuple(hl::c<1>, hl::c<0>), enabled);

#elif LAYOUT_COMPILE_CASE == 23
  // Kokkos cannot allocate const elements, so convert a mutable view.
  const Kokkos::View<int *, Kokkos::HostSpace> storage("storage", 4);
  const Kokkos::View<const int *, Kokkos::HostSpace> native = storage;
  const auto view = hl::make_view(native);
  view(hl::make_tuple(0)) = 1;
#elif LAYOUT_COMPILE_CASE == 24
  const Kokkos::View<int *, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Atomic>>
      native("atomic", 4);
  [[maybe_unused]] const auto view = hl::make_view(native);
#elif LAYOUT_COMPILE_CASE == 25
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::permute<hl::ModePath<>, 0, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 26
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::permute<hl::ModePath<>, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 27
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::permute<hl::ModePath<>, 0, 2>(parent);

#elif LAYOUT_COMPILE_CASE == 28
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::permute<hl::ModePath<2>, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 29
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::permute<hl::ModePath<0>, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 30
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::group<hl::ModePath<>, 0, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 31
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::group<hl::ModePath<>, 1, maximum>(parent);

#elif LAYOUT_COMPILE_CASE == 32
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::group<hl::ModePath<>, maximum, 1>(parent);

#elif LAYOUT_COMPILE_CASE == 33
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::ungroup<hl::ModePath<>>(parent);

#elif LAYOUT_COMPILE_CASE == 34
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::ungroup<hl::ModePath<0>>(parent);

#elif LAYOUT_COMPILE_CASE == 35
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::permute<hl::ModePath<0, 0>, 0>(parent);

#elif LAYOUT_COMPILE_CASE == 36
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  const auto p = hl::permute<hl::ModePath<>, 1, 0>(parent);
  [[maybe_unused]] const auto offset = p.offset(hl::make_tuple(0, hl::c<2>));
#elif LAYOUT_COMPILE_CASE == 37
  // Kokkos cannot allocate const elements, so convert a mutable view.
  const Kokkos::View<int **, Kokkos::HostSpace> storage("storage", 2, 3);
  const Kokkos::View<const int **, Kokkos::HostSpace> native = storage;
  const auto g = hl::group<hl::ModePath<>, 0, 2>(hl::make_view(native));
  g(hl::make_tuple(5)) = 1;

#elif LAYOUT_COMPILE_CASE == 38
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::subview(parent, hl::all);

#elif LAYOUT_COMPILE_CASE == 39
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::make_tuple(hl::all), hl::all);

#elif LAYOUT_COMPILE_CASE == 40
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<4>, 3)),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, 8)));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::make_tuple(hl::all, hl::all, hl::all));

#elif LAYOUT_COMPILE_CASE == 41
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::c<2>, 3), hl::make_tuple(hl::c<1>, 4));
  [[maybe_unused]] const auto result = hl::subview(parent, 1.5, hl::all);

#elif LAYOUT_COMPILE_CASE == 42
  const auto parent = hl::make_layout(hl::make_tuple(hl::c<2>, hl::c<3>),
                                      hl::make_tuple(hl::c<1>, hl::c<2>));
  [[maybe_unused]] const auto result = hl::subview(parent, hl::c<2>, hl::all);

#elif LAYOUT_COMPILE_CASE == 43
  const auto parent = hl::make_layout(hl::make_tuple(hl::c<2>, hl::c<3>),
                                      hl::make_tuple(hl::c<1>, hl::c<2>));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::range(hl::c<0>, hl::c<3>), hl::all);

#elif LAYOUT_COMPILE_CASE == 44
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<4>, hl::c<3>)),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<4>)));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::range(hl::c<1>, hl::c<5>));

#elif LAYOUT_COMPILE_CASE == 45
  // Kokkos cannot allocate const elements, so convert a mutable view.
  const Kokkos::View<int **, Kokkos::HostSpace> storage("storage", 2, 3);
  const Kokkos::View<const int **, Kokkos::HostSpace> native = storage;
  const auto s = hl::subview(hl::make_view(native), hl::all, 1);
  s(hl::make_tuple(0)) = 1;

#elif LAYOUT_COMPILE_CASE == 46
  [[maybe_unused]] const auto selector = hl::range(true, 1);

#elif LAYOUT_COMPILE_CASE == 47
  const auto parent = hl::make_layout(hl::make_tuple(hl::c<2>, hl::c<3>),
                                      hl::make_tuple(hl::c<1>, hl::c<2>));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::range(hl::c<2>, hl::c<1>), hl::all);

#elif LAYOUT_COMPILE_CASE == 48
  // Static bounds are checked even when the selected extent is dynamic.
  const auto parent = hl::make_layout(hl::make_tuple(3), hl::make_tuple(1));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::range(hl::c<2>, hl::c<1>));

#elif LAYOUT_COMPILE_CASE == 49
  // A Range built without range() still needs integer bounds.
  const auto parent = hl::make_layout(hl::make_tuple(3), hl::make_tuple(1));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::Range<double, double>{ 0.0, 1.0 });

#elif LAYOUT_COMPILE_CASE == 50
  // A boolean constant is not an index, as a plain bool is not.
  const auto parent =
      hl::make_layout(hl::make_tuple(2, 3), hl::make_tuple(1, 2));
  [[maybe_unused]] const auto result =
      hl::subview(parent, std::true_type{}, hl::all);

#elif LAYOUT_COMPILE_CASE == 51
  const auto parent = hl::make_layout(hl::make_tuple(3), hl::make_tuple(1));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::Range{ hl::c<2>, hl::c<1> });

#elif LAYOUT_COMPILE_CASE == 52
  const auto parent = hl::make_layout(hl::make_tuple(3), hl::make_tuple(1));
  [[maybe_unused]] const auto result =
      hl::subview(parent, hl::Range{ hl::c<-1>, 2 });

#elif LAYOUT_COMPILE_CASE == 53
  const auto parent = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto result = hl::tile(parent, hl::c<0>);

#elif LAYOUT_COMPILE_CASE == 54
  const auto parent = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto result = hl::tile(parent);

#elif LAYOUT_COMPILE_CASE == 55
  const auto parent = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto result = hl::tile(parent, true);

#elif LAYOUT_COMPILE_CASE == 56
  const auto parent = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto result =
      hl::tile(parent, hl::make_tuple(hl::all));

#elif LAYOUT_COMPILE_CASE == 57
  const auto parent =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<4>, hl::c<3>)),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<4>)));
  [[maybe_unused]] const auto result = hl::tile(parent, hl::c<3>);

#elif LAYOUT_COMPILE_CASE == 58
  const auto parent = hl::make_layout(hl::make_tuple(hl::make_tuple()),
                                      hl::make_tuple(hl::make_tuple()));
  [[maybe_unused]] const auto result = hl::tile(parent, 2);

#elif LAYOUT_COMPILE_CASE == 59
  const auto parent = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto result = hl::tile(parent, hl::range(0, 2));

#elif LAYOUT_COMPILE_CASE == 60
  const int data[7]{};
  const auto m = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  const auto t = hl::tile(hl::make_view(data, 7, m), 4);
  t(hl::make_tuple(0)) = 1;
#elif LAYOUT_COMPILE_CASE == 61
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  const auto m = hl::make_layout(hl::make_tuple(hl::c<2>),
                                 hl::make_tuple(hl::c<maximum - 1>));
  [[maybe_unused]] const auto t = hl::tile(m, hl::c<2>);
#elif LAYOUT_COMPILE_CASE == 62
  const auto m = hl::make_layout(hl::make_tuple(hl::make_tuple(2, 3)),
                                 hl::make_tuple(hl::make_tuple(1, 2)));
  [[maybe_unused]] const auto t = hl::tile(m, hl::make_tuple(hl::all));
#elif LAYOUT_COMPILE_CASE == 63
  const auto m = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
  [[maybe_unused]] const auto t = hl::tile(m, std::true_type{});

#elif LAYOUT_COMPILE_CASE == 64
  const auto m = padded();
  [[maybe_unused]] const auto invalid = m.offset(hl::make_tuple(hl::c<7>));
#elif LAYOUT_COMPILE_CASE == 65
  // Lane seven is padding in every tile, whatever the runtime tile index.
  const auto m = padded();
  const std::size_t tile = 0;
  [[maybe_unused]] const auto invalid =
      m.offset(hl::make_tuple(hl::make_tuple(hl::c<7>, tile)));
#elif LAYOUT_COMPILE_CASE == 66
  const auto m = padded();
  int buffer[32]{};
  const auto v = hl::make_view(static_cast<const int *>(buffer), 32, m);
  v(0) = 1;
#elif LAYOUT_COMPILE_CASE == 67
  // Default construction certifies a static descriptor like every root
  // constructor: these strides overlap.
  using Shape = decltype(hl::make_tuple(hl::c<2>, hl::c<3>));
  using Strides = decltype(hl::make_tuple(hl::c<1>, hl::c<1>));
  [[maybe_unused]] const hl::Layout<Shape, Strides> overlapping{};
#elif LAYOUT_COMPILE_CASE == 68
  using Shape = decltype(hl::make_tuple(hl::c<4>));
  using Strides = decltype(hl::make_tuple(hl::c<1>));
  using Bounds = decltype(hl::make_tuple(hl::c<5>));
  [[maybe_unused]] const hl::Layout<Shape, Strides,
                                    std::integral_constant<std::size_t, 0>,
                                    Bounds> oversized{};
#elif LAYOUT_COMPILE_CASE == 69
  const auto m = padded();
  hl::ManagedView<int, decltype(m)> v("bad_coordinate", m);
  [[maybe_unused]] const auto invalid = v(1, 2);
#elif LAYOUT_COMPILE_CASE == 70
  using Shape = decltype(hl::make_tuple(hl::c<-1>));
  using Strides = decltype(hl::make_tuple(hl::c<1>));
  // The default descriptor still checks its leaves.
  [[maybe_unused]] hl::View<int, hl::Layout<Shape, Strides>> invalid_default;
#elif LAYOUT_COMPILE_CASE == 71
  const auto mapping = padded_2d();
  [[maybe_unused]] const auto invalid =
      mapping.offset(hl::make_tuple(hl::c<7>, hl::c<0>));
#elif LAYOUT_COMPILE_CASE == 72
  const auto mapping = padded_2d();
  [[maybe_unused]] const auto invalid = mapping.offset(
      hl::make_tuple(hl::make_tuple(hl::c<7>, hl::c<0>), hl::c<0>));
#elif LAYOUT_COMPILE_CASE == 73
  const auto mapping = padded_2d();
  [[maybe_unused]] const auto invalid =
      mapping.offset(hl::make_tuple(hl::c<7>, 0));
#elif LAYOUT_COMPILE_CASE == 74
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>),
                      hl::make_tuple(hl::c<0>));
#elif LAYOUT_COMPILE_CASE == 75
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<maximum>),
                      hl::make_tuple(0));
#elif LAYOUT_COMPILE_CASE == 76
  // A plain Layout has no extents constructor for View to forward to.
  const auto m = padded();
  hl::ManagedView<int, decltype(m)> v("plain_extents", 7);
#elif LAYOUT_COMPILE_CASE == 77
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<1>),
                      hl::make_tuple(hl::c<5>));
#elif LAYOUT_COMPILE_CASE == 78
  const auto m = padded_2d();
  [[maybe_unused]] const auto s = hl::subview(m, hl::c<9>, hl::all);
#elif LAYOUT_COMPILE_CASE == 79
  const auto m = padded_2d();
  [[maybe_unused]] const auto s =
      hl::subview(m, hl::range(hl::c<0>, hl::c<20>), hl::all);
#elif LAYOUT_COMPILE_CASE == 80
  // Only root layouts have a default state; a displaced descriptor has none.
  using Shape = decltype(hl::make_tuple(2));
  using Strides = decltype(hl::make_tuple(1));
  [[maybe_unused]] hl::Layout<Shape, Strides, std::size_t> displaced;
#elif LAYOUT_COMPILE_CASE == 81
  using M = decltype(padded_2d());
  using Root = hl::ManagedView<int, M>;
  using Slice = decltype(hl::subview(std::declval<Root>(), hl::all, 1));
  [[maybe_unused]] Slice pending;
#elif LAYOUT_COMPILE_CASE == 82
  using M = decltype(padded_2d());
  hl::ManagedView<int, M> v("other_mapping", padded());
#elif LAYOUT_COMPILE_CASE == 83
  const auto mapping = padded_2d();
  const std::size_t tile = 0;
  [[maybe_unused]] const auto invalid =
      mapping.offset(hl::make_tuple(hl::make_tuple(hl::c<7>, tile), 1));
#elif LAYOUT_COMPILE_CASE >= 84 && LAYOUT_COMPILE_CASE <= 103
  const auto mapping = padded_2d();
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  const V root("root", mapping);
  const auto identity = hl::permute<hl::ModePath<>, 0, 1>(root);
  const auto full = hl::subview(root, hl::all, hl::all);
  const hl::ManagedView<const int, decltype(mapping), Kokkos::HostSpace>
      readonly(root);
#if LAYOUT_COMPILE_CASE == 84
  hl::fill(readonly, 1);
#elif LAYOUT_COMPILE_CASE == 85
  hl::deep_copy(readonly, root);
#elif LAYOUT_COMPILE_CASE == 86
  hl::ManagedView<float, decltype(mapping), Kokkos::HostSpace> floats("floats",
                                                                      mapping);
  hl::deep_copy(root, floats);
#elif LAYOUT_COMPILE_CASE == 87
  (void)hl::create_mirror_view(identity);
#elif LAYOUT_COMPILE_CASE == 88
  hl::fill(identity, 1);
#elif LAYOUT_COMPILE_CASE == 89
  hl::deep_copy(root, identity);
#elif LAYOUT_COMPILE_CASE == 90
  hl::deep_copy(identity, root);
#elif LAYOUT_COMPILE_CASE == 91
  (void)hl::create_mirror_view(full);
#elif LAYOUT_COMPILE_CASE == 92
  hl::fill(full, 1);
#elif LAYOUT_COMPILE_CASE == 93
  hl::deep_copy(root, full);
#elif LAYOUT_COMPILE_CASE == 94
  hl::deep_copy(full, root);
#elif LAYOUT_COMPILE_CASE == 95
  const auto flat = hl::make_layout(hl::make_tuple(4), hl::make_tuple(1));
  const auto nested = hl::make_layout(hl::make_tuple(hl::make_tuple(2, 2)),
                                      hl::make_tuple(hl::make_tuple(1, 2)));
  hl::ManagedView<int, decltype(flat), Kokkos::HostSpace> a("a", flat);
  hl::ManagedView<int, decltype(nested), Kokkos::HostSpace> b("b", nested);
  hl::deep_copy(a, b);
#elif LAYOUT_COMPILE_CASE == 96
  const auto transformed_mapping = hl::permute<hl::ModePath<>, 0, 1>(mapping);
  const auto transformed =
      hl::make_view(root.flat_storage().native, transformed_mapping);
  (void)hl::create_mirror_view(transformed);
#elif LAYOUT_COMPILE_CASE == 101
  // Byte copies skip copy assignment, so non-trivially copyable elements fail.
  using N =
      hl::ManagedView<SelfReference, decltype(mapping), Kokkos::HostSpace>;
  N source("source", mapping);
  N destination("destination", mapping);
  hl::deep_copy(destination, source);
#elif LAYOUT_COMPILE_CASE == 102
  // Same padded shape, strides and span; the static logical extents differ.
  const auto seven = padded();
  const auto eight =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<32>, hl::c<1>)),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, hl::c<32>)),
                      hl::make_tuple(hl::c<8>));
  hl::ManagedView<int, decltype(seven), Kokkos::HostSpace> a("seven", seven);
  hl::ManagedView<int, decltype(eight), Kokkos::HostSpace> b("eight", eight);
  hl::deep_copy(b, a);
#elif LAYOUT_COMPILE_CASE == 103
  // Static strides differ.
  const auto unit =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<1>));
  const auto doubled =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<2>));
  hl::ManagedView<int, decltype(unit), Kokkos::HostSpace> a("unit", unit);
  hl::ManagedView<int, decltype(doubled), Kokkos::HostSpace> b("doubled",
                                                               doubled);
  hl::deep_copy(a, b);
#else
  // Raw pointers carry no memory space, so physical operations reject them.
  int *const pointer = root.flat_storage().data();
  const auto raw = hl::make_view(pointer, 64, mapping);
#if LAYOUT_COMPILE_CASE == 97
  (void)hl::create_mirror_view(raw);
#elif LAYOUT_COMPILE_CASE == 98
  hl::fill(raw, 1);
#elif LAYOUT_COMPILE_CASE == 99
  hl::deep_copy(raw, root);
#else
  hl::deep_copy(root, raw);
#endif
#endif
#else
  const auto physical_mapping = padded();
  const hl::ManagedView<int, decltype(physical_mapping), Kokkos::HostSpace>
      physical("control", physical_mapping);
  auto mirror = hl::create_mirror_view(physical);
  hl::fill(mirror, 1);
  hl::deep_copy(physical, mirror);
  [[maybe_unused]] const auto mapping =
      hl::make_layout(hl::make_tuple(hl::make_tuple(hl::c<2>, 3)),
                      hl::make_tuple(hl::make_tuple(hl::c<1>, 2)));
  [[maybe_unused]] const auto offset = mapping.offset(hl::make_tuple(5));
#endif
}
