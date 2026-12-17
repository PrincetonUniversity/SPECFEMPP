#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#define MANAGED_SUITE DomainLayoutDebug
#else
#define MANAGED_SUITE DomainLayout
#endif
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/tile.hpp"
#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <mdspan/mdspan.hpp>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

TEST(MANAGED_SUITE, DomainPaddingAndTiling) {
  const auto mapping = sd::make_domain_layout<32>(7, 2, 3);
  EXPECT_EQ(mapping.template extent<0>(), 7u);
  EXPECT_EQ(mapping.required_span_size(), 192u);
  EXPECT_TRUE(mapping.valid(hl::make_tuple(6, 1, 2)));
  EXPECT_FALSE(mapping.valid(hl::make_tuple(7, 1, 2)));
  EXPECT_EQ(mapping.offset(hl::make_tuple(6, 1, 2)), 166u);
  const auto tiled = hl::tile(mapping, hl::c<4>, hl::all, hl::all);
  EXPECT_TRUE(tiled.valid(hl::make_tuple(6, 1, 2)));
  EXPECT_FALSE(tiled.valid(hl::make_tuple(7, 1, 2)));
  EXPECT_EQ(tiled.offset(hl::make_tuple(6, 1, 2)), 166u);
}

TEST(MANAGED_SUITE, ManagedConstructionAndLifetime) {
  using M = decltype(sd::make_domain_layout<32>(7, 2, 3));
  using V = hl::ManagedView<int, M, Kokkos::HostSpace>;
  V field("field", 7, 2, 3);
  EXPECT_EQ(field.rank(), 3u);
  EXPECT_EQ(field.extent(0), 7u);
  EXPECT_EQ(field.storage_span_size(), 192u);
  EXPECT_EQ(field.required_span_size(), 192u);
  field(6, 1, 2) = 17;
  EXPECT_EQ(field(hl::make_tuple(6, 1, 2)), 17);
  V clone("clone", field.layout());
  EXPECT_EQ(clone.extent(0), 7u);
  EXPECT_EQ(clone.storage_span_size(), 192u);
  const auto retained = [&]() {
    V local("local", 7, 2, 3);
    local(6, 1, 2) = 23;
    return hl::subview(local, hl::all, 1, hl::all);
  }();
  EXPECT_EQ(retained(6, 2), 23);
  static_assert(V::is_physical_root);
  static_assert(!decltype(retained)::is_physical_root);
  const auto identity = hl::permute<hl::ModePath<>, 0, 1, 2>(field);
  static_assert(!decltype(identity)::is_physical_root);
  EXPECT_EQ(identity(6, 1, 2), 17);
  V assigned;
  assigned = field;
  assigned(6, 1, 2) = 29;
  EXPECT_EQ(field(6, 1, 2), 29);
}

TEST(MANAGED_SUITE, MutableViewsConvertToReadOnlyViews) {
  using Mapping = decltype(sd::make_domain_layout<32>(7));
  using Mutable = hl::ManagedView<int, Mapping, Kokkos::HostSpace>;
  using Readonly = hl::ManagedView<const int, Mapping, Kokkos::HostSpace>;
  static_assert(std::is_convertible_v<Mutable, Readonly>);
  static_assert(!std::is_convertible_v<Readonly, Mutable>);
  Mutable field("const_conversion", 7);
  field(6) = 23;
  const Readonly readonly = field;
  EXPECT_TRUE(readonly.valid(6));
  static_assert(
      std::is_same_v<decltype(readonly.flat_storage()(0)), const int &>);
  const auto slice = hl::subview(field, hl::all);
  using ConstStorage = specfem::experimental::layout_impl::KokkosStorage<
      Kokkos::View<const int *, Kokkos::HostSpace>>;
  using ConstSlice =
      hl::View<const int, typename decltype(slice)::mapping_type, ConstStorage>;
  const ConstSlice const_slice = slice;
  static_assert(!ConstSlice::is_physical_root);
  field = {};
  EXPECT_EQ(readonly(6), 23);
  EXPECT_EQ(const_slice(6), 23);
  Mutable empty;
  const Readonly const_empty = empty;
  EXPECT_FALSE(const_empty.valid(0));
  EXPECT_EQ(const_empty.required_span_size(), 0u);
  int data[7]{};
  const auto borrowed =
      hl::make_view(data, 7, sd::make_domain_layout<1>(7));
  using BorrowedMapping = typename decltype(borrowed)::mapping_type;
  const hl::View<const int, BorrowedMapping> const_borrowed = borrowed;
  static_assert(
      std::is_same_v<decltype(const_borrowed.flat_storage()(0)), const int &>);
  EXPECT_TRUE(const_borrowed.valid(6));
}

namespace specfem::testing::managed_impl {
template <std::size_t B> void check_domain_family();
void check_device_capture();
} // namespace specfem::testing::managed_impl

template <std::size_t B>
void specfem::testing::managed_impl::check_domain_family() {
  for (const std::size_t n :
       { std::size_t{ 0 }, std::size_t{ 1 }, B - 1, B, B + 1 }) {
    const auto m = sd::make_domain_layout<B>(n, 2, 3);
    std::size_t expected = 0;
    if constexpr (B == 1) {
      for (int ix = 0; ix < 3; ++ix) {
        for (int iz = 0; iz < 2; ++iz) {
          for (std::size_t element = 0; element < n; ++element, ++expected) {
            EXPECT_EQ(m.offset(hl::make_tuple(element, iz, ix)), expected);
          }
        }
      }
    } else {
      for (std::size_t block = 0; block < n; block += B) {
        for (int ix = 0; ix < 3; ++ix) {
          for (int iz = 0; iz < 2; ++iz) {
            for (std::size_t lane = 0; lane < B; ++lane, ++expected) {
              const auto coord = hl::make_tuple(block + lane, iz, ix);
              if (block + lane < n) {
                EXPECT_TRUE(m.valid(coord));
                EXPECT_EQ(m.offset(coord), expected);
              } else {
                EXPECT_FALSE(m.valid(coord));
              }
            }
          }
        }
      }
    }
    EXPECT_EQ(m.required_span_size(), expected);
  }
}

TEST(MANAGED_SUITE, DomainOffsetsAndBoundarySpans) {
  specfem::testing::managed_impl::check_domain_family<1>();
  specfem::testing::managed_impl::check_domain_family<32>();
  specfem::testing::managed_impl::check_domain_family<64>();
  const auto maximum = std::numeric_limits<std::size_t>::max();
  EXPECT_EQ(sd::make_domain_layout<32>(maximum - 31)
                .required_span_size(),
            maximum - 31);
  EXPECT_EQ(sd::make_domain_layout<64>(maximum - 63)
                .required_span_size(),
            maximum - 63);
}

TEST(MANAGED_SUITE, BoundedConstructionRequiresLogicalBounds) {
  const auto domain = sd::make_domain_layout<32>(7);
  // The base Layout of a padded domain layout carries logical bounds.
  const auto original =
      hl::make_layout(domain.shape(), domain.strides(), hl::make_tuple(std::size_t{ 7 }));
  using M = std::remove_cv_t<decltype(original)>;
  static_assert(std::is_base_of_v<M, std::remove_cv_t<decltype(domain)>>);
  using Shape = typename M::shape_type;
  using Strides = typename M::strides_type;
  static_assert(!std::is_constructible_v<M, Shape, Strides>);
  static_assert(!std::is_constructible_v<M, Shape, Strides, bool>);
  // A default root mapping is disabled: the empty state of a view.
  static_assert(std::is_default_constructible_v<M>);
  EXPECT_TRUE(M{}.empty());
  static_assert(std::is_default_constructible_v<
                hl::ManagedView<int, M, Kokkos::HostSpace>>);
  using Bounds = typename M::logical_bounds_type;
  using Displaced = hl::Layout<Shape, Strides,
                               std::integral_constant<std::size_t, 5>, Bounds>;
  static_assert(!std::is_constructible_v<Displaced, Shape, Strides, Bounds>);
  static_assert(!std::is_default_constructible_v<Displaced>);
  const M bounded(original.shape(), original.strides(), hl::make_tuple(std::size_t{ 7 }));
  EXPECT_FALSE(bounded.empty());
  EXPECT_EQ(bounded.extent(0), 7u);
  EXPECT_TRUE(bounded.valid(hl::make_tuple(6)));
  EXPECT_FALSE(bounded.valid(hl::make_tuple(7)));
  const M empty(original.shape(), original.strides(), hl::make_tuple(std::size_t{ 0 }));
  EXPECT_TRUE(empty.empty());
  EXPECT_EQ(empty.required_span_size(), 0u);
  const hl::ManagedView<int, M, Kokkos::HostSpace> default_view;
  EXPECT_TRUE(default_view.layout().empty());
  EXPECT_FALSE(default_view.valid(0));
  EXPECT_EQ(default_view.required_span_size(), 0u);
  hl::ManagedView<int, M, Kokkos::HostSpace> clone("bounded_clone", bounded);
  EXPECT_EQ(clone.extent(0), 7u);
  EXPECT_EQ(clone.storage_span_size(), 32u);
}

TEST(MANAGED_SUITE, FactoryAndAliasShareBackendDefault) {
  using E = Kokkos::dextents<std::size_t, 3>;
  const auto mapping = sd::make_domain_layout(E{ 7, 2, 3 });
  static_assert(
      std::is_same_v<std::remove_cv_t<decltype(mapping)>, sd::DomainLayout<E>>);
#if defined(KOKKOS_ENABLE_CUDA)
  constexpr std::size_t expected_span = 192;
#elif defined(KOKKOS_ENABLE_HIP)
  constexpr std::size_t expected_span = 384;
#else
  constexpr std::size_t expected_span = 42;
#endif
  EXPECT_EQ(mapping.required_span_size(), expected_span);
  hl::ManagedView<int, sd::DomainLayout<E>, Kokkos::HostSpace> field("default",
                                                                     mapping);
  EXPECT_EQ(field.storage_span_size(), expected_span);
  EXPECT_EQ(field.extent(0), 7u);
}

TEST(MANAGED_SUITE, CpuLabelledConstruction) {
  using M = decltype(sd::make_domain_layout<1>(7, 2, 3));
  hl::ManagedView<int, M, Kokkos::HostSpace> field("cpu", 7, 2, 3);
  field(6, 1, 2) = 19;
  EXPECT_EQ(field.offset(6, 1, 2), 41u);
  EXPECT_EQ(field.storage_span_size(), 42u);
  EXPECT_EQ(field.flat_storage()(41), 19);
}

TEST(MANAGED_SUITE, StaticMetadataAndNativeExtents) {
  using E = Kokkos::extents<std::size_t, Kokkos::dynamic_extent, 2, 3>;
  using M = sd::DomainLayout<E, 64>;
  using V = hl::ManagedView<int, M, Kokkos::HostSpace>;
  V field("static", 7, 2, 3);
  static_assert(decltype(field.template extent<1>())::value == 2);
  EXPECT_EQ(field.storage_span_size(), 384u);
  EXPECT_EQ(field.offset(6, 1, 2), 326u);
  V clone("clone", field.layout());
  EXPECT_EQ(clone.extent(0), 7u);
  const auto m =
      sd::make_domain_layout<32>(hl::c<7>, hl::c<2>, hl::c<3>);
  static_assert(decltype(m.template extent<0>())::value == 7);
  EXPECT_FALSE(m.valid(hl::make_tuple(hl::make_tuple(7, 0), 0, 0)));
  const auto mixed = sd::make_domain_layout<32>(hl::c<7>, 2);
  EXPECT_EQ(mixed.offset(hl::make_tuple(hl::c<6>, hl::c<1>)), 38u);
  EXPECT_EQ(mixed.offset(
                hl::make_tuple(hl::make_tuple(hl::c<6>, hl::c<0>), hl::c<1>)),
            38u);
}

TEST(MANAGED_SUITE, BorrowedSpansAndEscapedStorage) {
  const auto m = sd::make_domain_layout<32>(7);
  int buffer[64]{};
  const auto borrowed = hl::make_view(buffer, 64, m);
  EXPECT_EQ(borrowed.storage_span_size(), 64u);
  EXPECT_EQ(borrowed.required_span_size(), 32u);
  borrowed(6) = 9;
  EXPECT_EQ(buffer[6], 9);
  const auto flat = [&]() {
    hl::ManagedView<int, decltype(m), Kokkos::HostSpace> local("flat", m);
    local(6) = 37;
    return local.flat_storage();
  }();
  EXPECT_EQ(flat(6), 37);
  Kokkos::View<const int *, Kokkos::HostSpace,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      native(buffer, 64);
  const auto readonly = hl::make_view(native, m);
  static_assert(std::is_same_v<decltype(readonly(6)), const int &>);
  EXPECT_EQ(readonly(6), 9);
  const auto identity = hl::subview(borrowed, hl::all);
  const auto rewrapped = hl::make_view(buffer, 64, identity.layout());
  static_assert(!decltype(rewrapped)::is_physical_root);
}

TEST(MANAGED_SUITE, NativeFlatLifetimeAndTensorAxes) {
  const auto flat = [] {
    Kokkos::View<int ***, Kokkos::LayoutLeft, Kokkos::HostSpace> native(
        "native", 2, 3, 4);
    const auto adapted = hl::make_view(native);
    adapted(1, 2, 3) = 53;
    return adapted.flat_storage();
  }();
  EXPECT_EQ(flat(23), 53);
  const auto mapping =
      sd::make_domain_layout<64>(7, 2, 3, 2, 2, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  V tensor("tensor", mapping);
  tensor(6, 1, 2, 1, 1, 1) = 61;
  EXPECT_EQ(tensor.flat_storage()(3014), 61);
  EXPECT_EQ(tensor.storage_span_size(), 3072u);
}

void specfem::testing::managed_impl::check_device_capture() {
  const auto m = sd::make_domain_layout<32>(7, 2, 3);
  hl::ManagedView<int, decltype(m)> view("device", m);
  using Readonly = hl::ManagedView<const int, decltype(m)>;
  Kokkos::View<int *> output("result", 1);
  Kokkos::parallel_for(
      "managed_view_device", 1, KOKKOS_LAMBDA(int) {
        view(6, 1, 2) = 41;
        const Readonly readonly = view;
        const auto t = hl::tile(readonly, hl::c<4>, hl::all, hl::all);
        const auto s = hl::subview(t, hl::all, 1, 2);
        output(0) =
            s.valid(6) && !s.valid(7) &&
                    readonly.flat_storage()(readonly.offset(6, 1, 2)) == 41
                ? s(6)
                : -1;
      });
  auto host = Kokkos::create_mirror_view(output);
  Kokkos::deep_copy(host, output);
  EXPECT_EQ(host(0), 41);
}

TEST(MANAGED_SUITE, DeviceCaptureAndInheritedValidity) {
  specfem::testing::managed_impl::check_device_capture();
}

TEST(MANAGED_SUITE, DefaultEmptyAndRankZero) {
  using M = decltype(sd::make_domain_layout<32>(7));
  hl::ManagedView<int, M, Kokkos::HostSpace> empty;
  EXPECT_FALSE(empty.valid(0));
  EXPECT_EQ(empty.storage_span_size(), 0u);
  for (const auto axes :
       { std::array<int, 3>{ 0, 2, 3 }, std::array<int, 3>{ 7, 0, 3 },
         std::array<int, 3>{ 7, 2, 0 } }) {
    const auto m =
        sd::make_domain_layout<64>(axes[0], axes[1], axes[2]);
    EXPECT_TRUE(m.empty());
    EXPECT_EQ(m.required_span_size(), 0u);
  }
  const auto huge_empty = sd::make_domain_layout<64>(std::size_t{ 0 }, std::numeric_limits<std::size_t>::max(),
                     std::size_t{ 2 });
  EXPECT_EQ(huge_empty.required_span_size(), 0u);
  const auto scalar = hl::make_layout(hl::make_tuple(), hl::make_tuple());
  hl::ManagedView<int, decltype(scalar), Kokkos::HostSpace> v("scalar", scalar);
  v() = 5;
  EXPECT_EQ(v(), 5);
}

TEST(MANAGED_SUITE, ExtentsForwardToTheMappingConstructor) {
  const auto m = sd::make_domain_layout<32>(7);
  using ConstMapping = decltype(m);
  using Mapping = std::remove_cv_t<ConstMapping>;
  // The mapping builds itself from extents, const-qualified or not.
  EXPECT_EQ(Mapping(7).required_span_size(), 32u);
  EXPECT_EQ(ConstMapping(7).required_span_size(), 32u);
  hl::ManagedView<int, ConstMapping, Kokkos::HostSpace> view("const", 7);
  EXPECT_EQ(view.extent(0), 7u);
  EXPECT_EQ(view.storage_span_size(), 32u);

  // View forwards to that constructor and adds no constraint of its own.
  using Other = decltype(sd::make_domain_layout<1>(7, 2));
  using V = hl::ManagedView<int, Mapping, Kokkos::HostSpace>;
  static_assert(std::is_constructible_v<V, std::string, int>);
  static_assert(!std::is_constructible_v<V, std::string, int, int>);
  static_assert(!std::is_constructible_v<V, std::string, Other>);
  static_assert(!std::is_constructible_v<V, std::string, std::string>);
  static_assert(!std::is_constructible_v<V, std::string>);
  static_assert(!std::is_constructible_v<Mapping, Other>);

  // A plain Layout has no extents constructor, so View rejects extents.
  using Padded =
      decltype(hl::make_layout(hl::make_tuple(7, 2), hl::make_tuple(1, 8)));
  static_assert(!std::is_constructible_v<Padded, int, int>);
  static_assert(
      !std::is_constructible_v<hl::ManagedView<int, Padded, Kokkos::HostSpace>,
                               std::string, int, int>);
}

namespace specfem::testing::managed_impl {
// The same 7 x 2 x 3 field on every backend tile size. Derived views must
// report logical extents, so loops bounded by extent() agree across backends.
template <std::size_t B> void check_derived_logical_extents() {
  using M = decltype(sd::make_domain_layout<B>(7, 2, 3));
  hl::ManagedView<int, M, Kokkos::HostSpace> field("derived_extents", 7, 2, 3);
  EXPECT_EQ(field.extent(0), 7u);

  const auto plane = hl::subview(field, hl::all, 1, hl::all);
  EXPECT_EQ(plane.extent(0), 7u);
  EXPECT_EQ(plane.extent(1), 3u);
  // A padded mode only accepts ranges starting on a storage tile boundary.
  const auto front = hl::subview(field, hl::range(0, 5), hl::all, hl::all);
  EXPECT_EQ(front.extent(0), 5u);
  EXPECT_TRUE(front.valid(4, 1, 2));
  EXPECT_FALSE(front.valid(5, 1, 2));
  const auto nested = hl::subview(plane, hl::range(0, 4), 2);
  EXPECT_EQ(nested.extent(0), 4u);

  // Tiling splits leaves in place and keeps every mode's logical extent.
  const auto tiled = hl::tile(field, hl::all, hl::all, hl::all);
  EXPECT_EQ(tiled.extent(0), 7u);

  // A root permutation moves the logical extents with their modes.
  const auto swapped = hl::permute<hl::ModePath<>, 2, 0, 1>(field);
  EXPECT_EQ(swapped.extent(0), 3u);
  EXPECT_EQ(swapped.extent(1), 7u);
  EXPECT_EQ(swapped.extent(2), 2u);

  // Grouping across modes changes the scalar order of the grouped mode, so it
  // reports its envelope. Ungrouped modes keep their logical extents.
  const auto grouped = hl::group<hl::ModePath<>, 1, 2>(field);
  EXPECT_EQ(grouped.extent(0), 7u);
  EXPECT_EQ(grouped.extent(1), 6u);

  // Wrapping mode 0 in one level and removing it again restores the field,
  // including its logical extent.
  const auto restored = hl::ungroup<hl::ModePath<0>>(
      hl::group<hl::ModePath<>, 0, 1>(field));
  EXPECT_EQ(restored.extent(0), 7u);

  std::size_t trips = 0;
  for (std::size_t e = 0; e < plane.extent(0); ++e) {
    trips += plane.valid(e, 0) ? 1 : 0;
  }
  EXPECT_EQ(trips, 7u);
}
} // namespace specfem::testing::managed_impl

TEST(MANAGED_SUITE, DerivedViewsReportLogicalExtents) {
  specfem::testing::managed_impl::check_derived_logical_extents<1>();
  specfem::testing::managed_impl::check_derived_logical_extents<32>();
  specfem::testing::managed_impl::check_derived_logical_extents<64>();

  // Below the padded mode the envelope is backend-specific and reported as is.
  const auto m = sd::make_domain_layout<32>(7, 2);
  const auto reordered = hl::permute<hl::ModePath<0>, 1, 0>(m);
  EXPECT_EQ(reordered.extent(0), 32u);
  const auto regrouped = hl::group<hl::ModePath<0>, 0, 2>(m);
  EXPECT_EQ(regrouped.extent(0), 7u);

  // Grouping a single root mode only adds a level.
  const auto wrapped = hl::group<hl::ModePath<>, 0, 1>(m);
  EXPECT_EQ(wrapped.extent(0), 7u);
  EXPECT_EQ(wrapped.extent(1), 2u);

  // Ungrouping a padded root mode exposes its envelope leaves; the modes
  // after it keep their logical extents.
  const auto field = sd::make_domain_layout<32>(7, 2, 3);
  const auto flat = hl::ungroup<hl::ModePath<0>>(field);
  static_assert(decltype(flat)::rank() == 4);
  EXPECT_EQ(flat.extent(0), 32u);
  EXPECT_EQ(flat.extent(1), 1u);
  EXPECT_EQ(flat.extent(2), 2u);
  EXPECT_EQ(flat.extent(3), 3u);

  // Ungrouping below a top-level mode keeps its leaf order.
  const auto deep = hl::group<hl::ModePath<0>, 0, 1>(m);
  const auto restored = hl::ungroup<hl::ModePath<0, 0>>(deep);
  EXPECT_EQ(restored.extent(0), 7u);
}

TEST(MANAGED_SUITE, DomainLayoutIsANamedMapping) {
  using E = Kokkos::dextents<std::size_t, 3>;
  using M = sd::DomainLayout<E, 32>;
  // The factory, the alias and the view factory all name the same type.
  static_assert(
      std::is_same_v<std::remove_cv_t<decltype(sd::make_domain_layout<32>(
                         7, 2, 3))>,
                     M>);
  const auto made = sd::make_domain_view<double, 32, Kokkos::HostSpace>(
      "made", 7, 2, 3);
  using V = hl::ManagedView<double, M, Kokkos::HostSpace>;
  static_assert(std::is_same_v<std::remove_cv_t<decltype(made)>, V>);
  // M adds only constructors to the Layout it derives from.
  using Base = hl::Layout<typename M::shape_type, typename M::strides_type,
                          std::integral_constant<std::size_t, 0>,
                          typename M::logical_bounds_type>;
  static_assert(std::is_base_of_v<Base, M>);
  static_assert(sizeof(M) == sizeof(Base));
  EXPECT_EQ(made.extent(0), 7u);
  EXPECT_EQ(made.storage_span_size(), 192u);

  // The construction forms production code uses: label and extents, label
  // and an existing layout, and default construction then assignment.
  V field("field", 7, 2, 3);
  V clone("clone", field.layout());
  V pending;
  EXPECT_FALSE(pending.valid(0, 0, 0));
  pending = field;
  // A scalar element index addresses the tiled element mode.
  field(6, 1, 2) = 3.5;
  EXPECT_EQ(pending(6, 1, 2), 3.5);
  EXPECT_EQ(field(hl::make_tuple(hl::make_tuple(6, 0), 1, 2)), 3.5);
  EXPECT_EQ(clone.extent(0), 7u);
  // A view type over another memory space builds from extents too.
  using Mirror = hl::ManagedView<double, M, Kokkos::HostSpace>;
  static_assert(std::is_constructible_v<Mirror, std::string, int, int, int>);
  // Int arguments convert to the size_t index type, as with Kokkos::View.
  static_assert(std::is_constructible_v<M, int, int, int>);
  static_assert(!std::is_constructible_v<M, int, int>);
  static_assert(!std::is_constructible_v<M, bool, int, int>);
}

TEST(MANAGED_SUITE, DomainTileSizeFollowsTheBackend) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  static_assert(sd::domain_tile_size ==
                static_cast<std::size_t>(
                    specfem::parallel_configuration::storage_chunk_size));
#else
  static_assert(sd::domain_tile_size == 1);
#endif
  static_assert(sd::DomainLayout<Kokkos::dextents<std::size_t, 2>>::tile_size ==
                sd::domain_tile_size);
}

namespace specfem::testing::managed_impl {
// Logical extents report std::size_t or a std::size_t constant, whatever the
// leaf type of the extents.
template <std::size_t B> void check_extent_types() {
  constexpr auto dynamic =
      sd::make_domain_layout<B>(Kokkos::dextents<int, 2>(7, 2));
  constexpr auto fixed =
      sd::make_domain_layout<B>(Kokkos::extents<int, 7, 2>());
  static_assert(
      std::is_same_v<decltype(dynamic.template extent<0>()), std::size_t>);
  static_assert(std::is_same_v<decltype(fixed.template extent<0>()),
                               std::integral_constant<std::size_t, 7>>);
  static_assert(std::is_same_v<decltype(hl::subview(dynamic, hl::all, 1)
                                            .template extent<0>()),
                               std::size_t>);
  static_assert(dynamic.extent(0) == 7 && fixed.extent(0) == 7);
}
} // namespace specfem::testing::managed_impl

TEST(MANAGED_SUITE, ExtentTypesAreIndependentOfLeafTypes) {
  specfem::testing::managed_impl::check_extent_types<1>();
  specfem::testing::managed_impl::check_extent_types<32>();
  specfem::testing::managed_impl::check_extent_types<64>();
}

TEST(MANAGED_SUITE, ExtentsObjectsKeepTheirIndexType) {
  const auto narrow = sd::make_domain_layout<32>(Kokkos::dextents<int, 3>(7, 2, 3));
  const auto wide =
      sd::make_domain_layout<32>(Kokkos::dextents<std::size_t, 3>(7, 2, 3));
  using Narrow = std::remove_cv_t<decltype(narrow)>;
  static_assert(std::is_same_v<typename Narrow::logical_bounds_type,
                               decltype(hl::make_tuple(0, 0, 0))>);
  static_assert(sizeof(narrow) < sizeof(wide));
  EXPECT_EQ(narrow.required_span_size(), wide.required_span_size());
  EXPECT_EQ(narrow.offset(hl::make_tuple(6, 1, 2)),
            wide.offset(hl::make_tuple(6, 1, 2)));
}

TEST(MANAGED_SUITE, DerivedAllocationUsesRequiredSpan) {
  const auto root = sd::make_domain_layout<32>(7, 2, 3);
  const auto slice = hl::subview(root, 3, 1, hl::all);
  EXPECT_EQ(root.required_span_size(), 192u);
  EXPECT_EQ(slice.required_span_size(), 164u);
  using D = std::remove_cv_t<decltype(slice)>;
  hl::ManagedView<double, D, Kokkos::HostSpace> d("derived_allocation", slice);
  EXPECT_EQ(d.storage_span_size(), 164u);
  EXPECT_EQ(d.required_span_size(), 164u);
}

TEST(MANAGED_SUITE, OnlyRootViewsHaveAnEmptyState) {
  using M = decltype(sd::make_domain_layout<32>(7, 2));
  using Root = hl::ManagedView<double, M, Kokkos::HostSpace>;
  using Slice = decltype(hl::subview(std::declval<Root>(), hl::all, 1));
  static_assert(std::is_default_constructible_v<Root>);
  static_assert(!std::is_default_constructible_v<Slice>);
  // The domain mapping itself has the disabled empty state.
  static_assert(std::is_default_constructible_v<M>);
  EXPECT_TRUE(M{}.empty());
  EXPECT_EQ(M{}.required_span_size(), 0u);
}

TEST(MANAGED_SUITE, StaticViewOffsetsStayConstants) {
  const auto m = hl::make_layout(hl::make_tuple(hl::c<4>, hl::c<3>),
                                 hl::make_tuple(hl::c<1>, hl::c<4>));
  double buffer[12]{};
  const auto v = hl::make_view(buffer, 12, m);
  using Offset = decltype(v.offset(hl::c<1>, hl::c<2>));
  static_assert(!std::is_same_v<Offset, std::size_t>);
  static_assert(Offset::value == 9);
  static_assert(std::is_same_v<decltype(v.offset(1, 2)), std::size_t>);
  EXPECT_EQ(v.offset(1, 2), 9u);
}

#ifndef NDEBUG
TEST(MANAGED_SUITE, RuntimeDiagnostics) {
  EXPECT_DEATH((sd::make_domain_layout<32>(-1)), "nonnegative");
  EXPECT_DEATH((sd::make_domain_layout<32>(std::numeric_limits<std::size_t>::max())),
               "overflow");
  const auto m = sd::make_domain_layout<32>(7);
  int buffer[32]{};
  const auto v = hl::make_view(buffer, 32, m);
  EXPECT_DEATH(v(7), "out of bounds");
  EXPECT_DEATH((void)hl::tile(m, 3), "divide the fastest leaf");
  EXPECT_DEATH((void)hl::make_view(buffer, 6, m), "backing capacity");
  using V = hl::ManagedView<int, decltype(m), Kokkos::HostSpace>;
  V empty;
  // Selectors are checked against logical extents on every backend.
  using Field =
      hl::ManagedView<int,
                      std::remove_cv_t<decltype(sd::make_domain_layout<32>(7, 2, 3))>,
                      Kokkos::HostSpace>;
  Field field("selector_checks", 7, 2, 3);
  EXPECT_DEATH((void)hl::subview(field, 9, hl::all, hl::all),
               "subview index out of range");
  EXPECT_DEATH((void)hl::subview(field, hl::range(0, 20), hl::all, hl::all),
               "range out of order or out of range");
  // An empty view's mapping is disabled, so every coordinate is invalid.
  EXPECT_DEATH(empty(0), "out of bounds");
  // The wrap and unwrap round trip rejects the same selectors as the field.
  const auto restored = hl::ungroup<hl::ModePath<0>>(
      hl::group<hl::ModePath<>, 0, 1>(field));
  EXPECT_DEATH((void)hl::subview(restored, 9, hl::all, hl::all),
               "subview index out of range");
  // Extents follow Kokkos preconditions, checked here.
  using Partly = sd::DomainLayout<
      Kokkos::extents<std::size_t, std::dynamic_extent, 2>, 32>;
  EXPECT_DEATH((Partly(7, 3)), "static extent mismatch");
  EXPECT_DEATH((sd::DomainLayout<Kokkos::dextents<int, 1>, 32>(
                   std::size_t{ 1 } << 40)),
               "exceeds the extents index type");
#if defined(__SIZEOF_INT128__) && !defined(KOKKOS_ENABLE_CUDA)
  using Wide = unsigned __int128;
  EXPECT_DEATH((sd::make_domain_layout<32>(
                   Kokkos::dextents<Wide, 1>((Wide{ 1 } << 64) + 7))),
               "exceeds index range");
#endif
}
#endif

namespace specfem::testing::managed_view_impl {
class ManagedEnvironment : public ::testing::Environment {
public:
  void SetUp() override { Kokkos::initialize(); }
  void TearDown() override { Kokkos::finalize(); }
};
} // namespace specfem::testing::managed_view_impl

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new specfem::testing::managed_view_impl::ManagedEnvironment);
  return RUN_ALL_TESTS();
}
