#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#define PHYSICAL_SUITE PhysicalDebug
#else
#define PHYSICAL_SUITE Physical
#endif
#include "restricted_mapping.hpp"
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include "specfem/experimental/layout/tile.hpp"
#include <array>
#include <gtest/gtest.h>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

namespace specfem::testing::physical_impl {
template <typename T>
using Unmanaged = Kokkos::View<T *, Kokkos::HostSpace,
                               Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Incompatible copies throw in every build type and name the mismatched field.
template <typename Dst, typename Src>
void expect_mismatch(const Dst &destination, const Src &source,
                     const std::string &field);
} // namespace specfem::testing::physical_impl

template <typename Dst, typename Src>
void specfem::testing::physical_impl::expect_mismatch(
    const Dst &destination, const Src &source, const std::string &field) {
  try {
    hl::deep_copy(destination, source);
    ADD_FAILURE() << "copy accepted a " << field << " mismatch";
  } catch (const std::runtime_error &error) {
    EXPECT_EQ(std::string(error.what()),
              "layout physical descriptor mismatch: " + field);
  }
}

TEST(PHYSICAL_SUITE, MirrorSharing) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  const auto retained = [&]() {
    const V source("source", mapping);
    auto mirror = hl::create_mirror_view(source);
    static_assert(std::is_same_v<decltype(mirror), V>);
    EXPECT_EQ(mirror.flat_storage().data(), source.flat_storage().data());
    mirror(6, 1) = 17;
    EXPECT_EQ(source(6, 1), 17);
    return mirror;
  }();
  EXPECT_EQ(retained(6, 1), 17);
}

TEST(PHYSICAL_SUITE, SeparateMutableMirrorHost) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  V original("original", mapping);
  original(6, 1) = 23;
  const hl::ManagedView<const int, decltype(mapping), Kokkos::HostSpace> source(
      original);
  auto mirror = hl::create_mirror_view(source);
  static_assert(std::is_same_v<decltype(mirror), V>);
  EXPECT_NE(mirror.flat_storage().data(), source.flat_storage().data());
  EXPECT_EQ(mirror.required_span_size(), 64u);
  mirror(6, 1) = 41;
  EXPECT_EQ(original(6, 1), 23);
  using Borrowed = specfem::testing::physical_impl::Unmanaged<const int>;
  const auto borrowed =
      hl::make_view(Borrowed(original.flat_storage().data(), 64), mapping);
  auto borrowed_mirror = hl::create_mirror_view(borrowed);
  EXPECT_NE(borrowed_mirror.flat_storage().data(),
            borrowed.flat_storage().data());
  borrowed_mirror(6, 1) = 57;
  EXPECT_EQ(original(6, 1), 23);
}

TEST(PHYSICAL_SUITE, PhysicalPaddingRoundTrip) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping)>;
  const V source("source", mapping);
  const V saved("saved", mapping);
  auto host = hl::create_mirror_view(source);
  hl::fill(host, -19);
  for (int e = 0; e < 7; ++e) {
    host(e, 1) = 100 + e;
  }
  hl::deep_copy(source, host);
  hl::deep_copy(saved, source);
  hl::fill(source, 0);
  hl::deep_copy(source, saved);
  hl::deep_copy(host, source);
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(host.flat_storage()(i), i >= 32 && i < 39 ? 100 + i - 32 : -19);
  }
}

TEST(PHYSICAL_SUITE, CompatibleDifferentTreesCopy) {
  using Space = Kokkos::DefaultExecutionSpace::memory_space;
  const auto src = sd::make_domain_view<int, 32, Space>("src", 32, 5);
  const auto dst = sd::make_domain_view<int, 1, Space>("dst", 32, 5);
  const auto input = hl::create_mirror_view(src);
  for (int component = 0; component < 5; ++component) {
    for (int element = 0; element < 32; ++element) {
      input(element, component) = element + 32 * component;
    }
  }
  if constexpr (!std::is_same_v<Space, Kokkos::HostSpace>) {
    hl::deep_copy(src, input);
  }
  hl::deep_copy(dst, src);
  const auto result = hl::create_mirror_view(dst);
  if constexpr (!std::is_same_v<Space, Kokkos::HostSpace>) {
    hl::deep_copy(result, dst);
  }
  for (int component = 0; component < 5; ++component) {
    for (int element = 0; element < 32; ++element) {
      EXPECT_EQ(result(element, component), element + 32 * component);
    }
  }
}

TEST(PHYSICAL_SUITE, DescriptorMismatchThrows) {
  namespace pi = specfem::testing::physical_impl;
  const auto a = sd::make_domain_layout<32>(7, 2);
  const auto b = sd::make_domain_layout<32>(8, 2);
  hl::ManagedView<int, decltype(a), Kokkos::HostSpace> dst("dst", a);
  hl::ManagedView<int, decltype(b), Kokkos::HostSpace> src("src", b);
  pi::expect_mismatch(dst, src, "logical extents");
}

TEST(PHYSICAL_SUITE, DisabledCopyMismatchThrows) {
  namespace pi = specfem::testing::physical_impl;
  auto empty = sd::make_domain_view<int, 1, Kokkos::HostSpace>("empty", 0);
  const decltype(empty) disabled;
  pi::expect_mismatch(empty, disabled, "disabled flag");
}

// Static strides are left to the runtime check, which also covers trees that
// differ and still address the same elements.
TEST(PHYSICAL_SUITE, StaticStrideMismatchThrows) {
  namespace pi = specfem::testing::physical_impl;
  const auto a =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<1>));
  const auto b =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<2>));
  const hl::ManagedView<int, decltype(a), Kokkos::HostSpace> dst("dst", a);
  const hl::ManagedView<int, decltype(b), Kokkos::HostSpace> src("src", b);
  pi::expect_mismatch(dst, src, "span");
}

TEST(PHYSICAL_SUITE, NonContiguousNativeSubviewsThrow) {
  using Parent = Kokkos::View<int **, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  Parent parent("parent", 4, 3);
  Kokkos::deep_copy(parent, 7);
  const auto expect_parent_untouched = [&] {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(parent(i, j), 7);
      }
    }
  };

  // Rank-1 LayoutStride row: extent 3, stride 4, span 9.
  const auto row = hl::make_view(Kokkos::subview(parent, 1, Kokkos::ALL));
  EXPECT_THROW(hl::fill(row, 0), std::runtime_error);
  EXPECT_THROW((void)hl::create_mirror_view(row), std::runtime_error);
  const auto row_shape = hl::make_layout(hl::make_tuple(std::size_t{ 3 }),
                                         hl::make_tuple(std::size_t{ 4 }));
  hl::ManagedView<int, decltype(row_shape), Kokkos::HostSpace> dense("dense",
                                                                     row_shape);
  ASSERT_EQ(dense.required_span_size(), row.required_span_size());
  EXPECT_THROW(hl::deep_copy(row, dense), std::runtime_error);
  EXPECT_THROW(hl::deep_copy(dense, row), std::runtime_error);
  expect_parent_untouched();

  // Rank-2 LayoutLeft slice that keeps its layout type: span 10, size 6.
  const auto rows = hl::make_view(
      Kokkos::subview(parent, Kokkos::make_pair(0, 2), Kokkos::ALL));
  EXPECT_THROW(hl::fill(rows, 0), std::runtime_error);
  EXPECT_THROW((void)hl::create_mirror_view(rows), std::runtime_error);
  expect_parent_untouched();

  // Contiguous native views remain eligible at any rank.
  const auto whole = hl::make_view(parent);
  hl::fill(whole, 5);
  EXPECT_EQ(parent(3, 2), 5);
  const auto column = hl::make_view(Kokkos::subview(parent, Kokkos::ALL, 1));
  hl::fill(column, 9);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(parent(i, 0), 5);
    EXPECT_EQ(parent(i, 1), 9);
    EXPECT_EQ(parent(i, 2), 5);
  }

  // An empty strided view has nothing to write and stays eligible.
  Kokkos::View<int *, Kokkos::LayoutStride, Kokkos::HostSpace> empty(
      parent.data(), Kokkos::LayoutStride(0, 4));
  hl::fill(hl::make_view(empty), 0);
}

namespace specfem::testing::physical_impl {
template <std::size_t B, std::size_t... I>
void check_padding(std::index_sequence<I...>);
template <std::size_t B> void check_ranks();
} // namespace specfem::testing::physical_impl

template <std::size_t B, std::size_t... I>
void specfem::testing::physical_impl::check_padding(std::index_sequence<I...>) {
  for (const std::size_t n :
       { std::size_t{ 0 }, std::size_t{ 1 }, B - 1, B, B + 1 }) {
    const auto mapping =
        sd::make_domain_layout<B>(n, (static_cast<void>(I), 2)...);
    using V = hl::ManagedView<int, decltype(mapping)>;
    V source("source", mapping), copy("copy", mapping);
    auto host = hl::create_mirror_view(source);
    hl::fill(host, -19);
    for (std::size_t e = 0; e < n; ++e) {
      host(e, (static_cast<void>(I), 1)...) = static_cast<int>(100 + e);
    }
    hl::deep_copy(source, host);
    hl::deep_copy(copy, source);
    hl::fill(source, 0);
    hl::deep_copy(host, copy);
    constexpr std::size_t p = std::size_t{ 1 } << sizeof...(I);
    EXPECT_EQ(host.storage_span_size(), (n / B + (n % B != 0)) * B * p);
    for (std::size_t slot = 0; slot < host.storage_span_size(); ++slot) {
      int expected = -19;
      for (std::size_t e = 0; e < n; ++e) {
        const auto offset =
            B == 1 ? e + n * (p - 1) : (e / B) * B * p + e % B + B * (p - 1);
        if (slot == offset) {
          expected = static_cast<int>(100 + e);
        }
      }
      EXPECT_EQ(host.flat_storage()(slot), expected);
    }
  }
}

template <std::size_t B> void specfem::testing::physical_impl::check_ranks() {
  check_padding<B>(std::make_index_sequence<2>{});
  check_padding<B>(std::make_index_sequence<3>{});
  check_padding<B>(std::make_index_sequence<4>{});
  check_padding<B>(std::make_index_sequence<5>{});
}

TEST(PHYSICAL_SUITE, PaddingAcrossDomainFamilies) {
  specfem::testing::physical_impl::check_ranks<1>();
  specfem::testing::physical_impl::check_ranks<32>();
  specfem::testing::physical_impl::check_ranks<64>();
}

TEST(PHYSICAL_SUITE, DescriptorCompatibility) {
  const auto fixed = sd::make_domain_layout<32>(hl::c<7>, hl::c<2>);
  const auto dynamic = sd::make_domain_layout<32>(7, 2);
  hl::ManagedView<int, decltype(fixed), Kokkos::HostSpace> source("fixed",
                                                                  fixed);
  const hl::ManagedView<int, decltype(dynamic), Kokkos::HostSpace> destination(
      "dynamic", dynamic);
  hl::fill(source, 73);
  using Borrowed = specfem::testing::physical_impl::Unmanaged<const int>;
  const auto readonly =
      hl::make_view(Borrowed(source.flat_storage().data(), 64), fixed);
  hl::deep_copy(destination, readonly);
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(destination.flat_storage()(i), 73);
  }
}

TEST(PHYSICAL_SUITE, BorrowedRegion) {
  std::array<int, 68> allocation;
  allocation.fill(-7);
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using Native = specfem::testing::physical_impl::Unmanaged<int>;
  const auto root = hl::make_view(Native(allocation.data() + 2, 64), mapping);
  auto mirror = hl::create_mirror_view(root);
  EXPECT_EQ(mirror.flat_storage().data(), allocation.data() + 2);
  hl::fill(mirror, 31);
  for (int i = 0; i < 68; ++i) {
    EXPECT_EQ(allocation[i], i >= 2 && i < 66 ? 31 : -7);
  }
  std::array<int, 68> target;
  target.fill(-9);
  const auto copy = hl::make_view(Native(target.data() + 2, 64), mapping);
  hl::deep_copy(copy, root);
  for (int i = 0; i < 68; ++i) {
    EXPECT_EQ(target[i], i >= 2 && i < 66 ? 31 : -9);
  }
}

namespace specfem::testing::physical_impl {
template <typename V> void initialize_device(const V &root);
} // namespace specfem::testing::physical_impl

template <typename V>
void specfem::testing::physical_impl::initialize_device(const V &root) {
  Kokkos::parallel_for(
      "initialize_physical", 128,
      KOKKOS_LAMBDA(int i) { root.flat_storage()(i) = 200 + i; });
  Kokkos::fence();
}

TEST(PHYSICAL_SUITE, DeviceMirrorsAndBorrowing) {
  const auto mapping = sd::make_domain_layout<64>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping)>;
  using Space = typename Kokkos::DefaultExecutionSpace::memory_space;
  const V root("device", mapping);
  specfem::testing::physical_impl::initialize_device(root);
  const hl::ManagedView<const int, decltype(mapping)> readonly(root);
  auto host = hl::create_mirror_view(readonly);
  EXPECT_NE(host.flat_storage().data(), root.flat_storage().data());
  hl::deep_copy(host, readonly);
  EXPECT_EQ(host.flat_storage()(127), 327);
  hl::fill(host, -1);
  auto check = hl::create_mirror_view(root);
  hl::deep_copy(check, root);
  EXPECT_EQ(check(6, 1), 270);
  if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
    EXPECT_EQ(check.flat_storage().data(), root.flat_storage().data());
  } else {
    EXPECT_NE(check.flat_storage().data(), root.flat_storage().data());
  }
  using Native =
      Kokkos::View<int *, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const auto borrowed =
      hl::make_view(Native(root.flat_storage().data(), 128), mapping);
  hl::fill(borrowed, 39);
  hl::deep_copy(host, borrowed);
  EXPECT_EQ(host.flat_storage()(127), 39);
}

#ifdef KOKKOS_ENABLE_CUDA
TEST(PHYSICAL_SUITE, HostAccessibleDeviceMemoryMirrors) {
  const auto mapping = sd::make_domain_layout<32>(7);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::CudaUVMSpace>;
  V root("uvm", mapping);
  auto shared = hl::create_mirror_view(root);
  using NativeMirror =
      typename Kokkos::View<int *, Kokkos::CudaUVMSpace>::host_mirror_type;
  static_assert(std::is_same_v<
                typename decltype(shared.flat_storage().native)::memory_space,
                typename NativeMirror::memory_space>);
  EXPECT_EQ(shared.flat_storage().data(), root.flat_storage().data());
  root(6) = 81;
  const hl::ManagedView<const int, decltype(mapping), Kokkos::CudaUVMSpace>
      readonly(root);
  auto separate = hl::create_mirror_view(readonly);
  EXPECT_NE(separate.flat_storage().data(), root.flat_storage().data());
  separate(6) = 42;
  EXPECT_EQ(root(6), 81);
  hl::deep_copy(separate, readonly);
  EXPECT_EQ(separate(6), 81);
  using P =
      hl::ManagedView<int, decltype(mapping), Kokkos::CudaHostPinnedSpace>;
  P pinned("pinned", mapping);
  auto pinned_mirror = hl::create_mirror_view(pinned);
  EXPECT_EQ(pinned_mirror.flat_storage().data(), pinned.flat_storage().data());
}
#endif

TEST(PHYSICAL_SUITE, EmptyScalarAndStridedRoots) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping)>;
  const V empty;
  auto mirror = hl::create_mirror_view(empty);
  hl::fill(empty, 3);
  hl::deep_copy(mirror, empty);
  EXPECT_EQ(mirror.required_span_size(), 0u);
  const hl::ManagedView<const int, decltype(mapping)> readonly_empty(empty);
  auto allocated_empty = hl::create_mirror_view(readonly_empty);
  hl::deep_copy(allocated_empty, readonly_empty);
  EXPECT_EQ(allocated_empty.storage_span_size(), 0u);
  const auto fixed = sd::make_domain_layout<32>(hl::c<7>, hl::c<2>);
  const hl::ManagedView<const int, decltype(fixed)> fixed_empty;
  auto fixed_mirror = hl::create_mirror_view(fixed_empty);
  EXPECT_EQ(fixed_mirror.storage_span_size(), 0u);
  EXPECT_EQ(fixed_mirror.required_span_size(), 0u);
  hl::deep_copy(fixed_mirror, fixed_empty);
  const auto zero = sd::make_domain_layout<64>(7, 0);
  using Native = specfem::testing::physical_impl::Unmanaged<int>;
  const auto borrowed = hl::make_view(Native(nullptr, 0), zero);
  hl::fill(borrowed, 3);
  auto zero_mirror = hl::create_mirror_view(borrowed);
  hl::deep_copy(zero_mirror, borrowed);
  const auto scalar = hl::make_layout(hl::make_tuple(), hl::make_tuple());
  hl::ManagedView<int, decltype(scalar), Kokkos::HostSpace> one("scalar",
                                                                scalar);
  hl::fill(one, 91);
  EXPECT_EQ(one(hl::make_tuple()), 91);
  const auto strided =
      hl::make_layout(hl::make_tuple(2, 2), hl::make_tuple(1, 4));
  hl::ManagedView<int, decltype(strided), Kokkos::HostSpace> holes("holes",
                                                                   strided);
  hl::fill(holes, 53);
  EXPECT_EQ(holes.required_span_size(), 6u);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(holes.flat_storage()(i), 53);
  }
}

namespace specfem::testing::physical_impl {
template <typename V>
concept CanMirror = requires(const V &v) { hl::create_mirror_view(v); };
template <typename V>
concept CanFill = requires(const V &v) { hl::fill(v, 0); };
template <typename D, typename S>
concept CanCopy = requires(const D &d, const S &s) { hl::deep_copy(d, s); };

// Copy assignment keeps self pointing at the object, so a byte copy would
// break the invariant.
struct SelfReference {
  SelfReference *self = this;
  SelfReference() = default;
  SelfReference(const SelfReference &) : self(this) {}
  SelfReference &operator=(const SelfReference &) { return *this; }
};

} // namespace specfem::testing::physical_impl

TEST(PHYSICAL_SUITE, PhysicalOperationConstraints) {
  namespace pi = specfem::testing::physical_impl;
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  using C = hl::ManagedView<const int, decltype(mapping), Kokkos::HostSpace>;
  using F = hl::ManagedView<float, decltype(mapping), Kokkos::HostSpace>;
  V root("root", mapping);
  const auto identity = hl::permute<hl::ModePath<>, 0, 1>(root);
  const auto full = hl::subview(root, hl::all, hl::all);
  using I = decltype(identity);
  using S = decltype(full);
  static_assert(pi::CanMirror<V> && pi::CanMirror<C> && pi::CanFill<V> &&
                !pi::CanFill<C>);
  static_assert(pi::CanCopy<V, C> && !pi::CanCopy<C, V> && !pi::CanCopy<V, F>);
  static_assert(!pi::CanMirror<I> && !pi::CanMirror<S> && !pi::CanFill<I> &&
                !pi::CanFill<S>);
  static_assert(!pi::CanCopy<V, I> && !pi::CanCopy<I, V> &&
                !pi::CanCopy<V, S> && !pi::CanCopy<S, V>);
  const auto flat = hl::make_layout(hl::make_tuple(4), hl::make_tuple(1));
  const auto nested = hl::make_layout(hl::make_tuple(hl::make_tuple(2, 2)),
                                      hl::make_tuple(hl::make_tuple(1, 2)));
  using A = hl::ManagedView<int, decltype(flat)>;
  using B = hl::ManagedView<int, decltype(nested)>;
  static_assert(pi::CanCopy<A, B> && !pi::CanCopy<A, V>);
  // Raw pointers carry no memory space.
  using R = decltype(hl::make_view(root.flat_storage().data(), 64, mapping));
  static_assert(!pi::CanMirror<R> && !pi::CanFill<R> && !pi::CanCopy<R, V> &&
                !pi::CanCopy<V, R>);
  // Copies are byte-wise, so elements must be trivially copyable.
  using N =
      hl::ManagedView<pi::SelfReference, decltype(mapping), Kokkos::HostSpace>;
  static_assert(!std::is_trivially_copyable_v<pi::SelfReference>);
  static_assert(pi::CanMirror<N> && !pi::CanCopy<N, N>);
  // Constant logical extents that differ reject the copy. A runtime extent on
  // either side, and every stride, is left to the runtime check.
  const auto seven = sd::make_domain_layout<32>(hl::c<7>, hl::c<2>);
  const auto eight = sd::make_domain_layout<32>(hl::c<8>, hl::c<2>);
  using V7 = hl::ManagedView<int, decltype(seven), Kokkos::HostSpace>;
  using V8 = hl::ManagedView<int, decltype(eight), Kokkos::HostSpace>;
  static_assert(!pi::CanCopy<V7, V8> && !pi::CanCopy<V8, V7>);
  static_assert(pi::CanCopy<V7, V> && pi::CanCopy<V, V7> &&
                pi::CanCopy<V7, V7>);
  const auto unit =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<1>));
  const auto doubled =
      hl::make_layout(hl::make_tuple(hl::c<4>), hl::make_tuple(hl::c<2>));
  const auto runtime = hl::make_layout(hl::make_tuple(hl::c<4>),
                                       hl::make_tuple(std::size_t{ 1 }));
  using U = hl::ManagedView<int, decltype(unit), Kokkos::HostSpace>;
  using D = hl::ManagedView<int, decltype(doubled), Kokkos::HostSpace>;
  using Rt = hl::ManagedView<int, decltype(runtime), Kokkos::HostSpace>;
  static_assert(pi::CanCopy<U, D> && pi::CanCopy<U, Rt> && pi::CanCopy<Rt, U>);
}

TEST(PHYSICAL_SUITE, CustomValiditySupportsFillAndMirrors) {
  namespace pi = specfem::testing::physical_impl;
  namespace lt = specfem::testing::layout_transform_impl;
  using Restricted =
      hl::ManagedView<int, lt::RestrictedMapping, Kokkos::HostSpace>;
  using Rectangular =
      hl::ManagedView<int, lt::restricted_base, Kokkos::HostSpace>;
  static_assert(pi::CanCopy<Rectangular, Rectangular>);
  static_assert(!pi::CanCopy<Restricted, Rectangular> &&
                !pi::CanCopy<Rectangular, Restricted> &&
                !pi::CanCopy<Restricted, Restricted>);

  const Restricted root("restricted", lt::RestrictedMapping{});
  hl::fill(root, 7);
  const auto mirror = hl::create_mirror_view(root);
  EXPECT_FALSE(mirror.valid(1, 0));
  EXPECT_EQ(mirror.flat_storage().native(1), 7);
}

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
TEST(PHYSICAL_SUITE, BorrowedSpanMismatchDebug) {
  std::array<int, 65> allocation{};
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using Native = specfem::testing::physical_impl::Unmanaged<int>;
  const auto root = hl::make_view(Native(allocation.data(), 64), mapping);
  const auto oversized = hl::make_view(Native(allocation.data(), 65), mapping);
  EXPECT_DEATH((void)hl::create_mirror_view(oversized), "exact storage span");
  EXPECT_DEATH(hl::fill(oversized, 1), "exact storage span");
  EXPECT_DEATH(hl::deep_copy(root, oversized), "exact storage span");
  EXPECT_DEATH(hl::deep_copy(oversized, root), "exact storage span");
}
#endif

TEST(PHYSICAL_SUITE, ShapeStrideAndSpanMismatchThrows) {
  namespace pi = specfem::testing::physical_impl;
  const auto a = hl::make_layout(hl::make_tuple(2, 2), hl::make_tuple(1, 3));
  const auto b = hl::make_layout(hl::make_tuple(2, 2), hl::make_tuple(3, 1));
  const auto c = hl::make_layout(hl::make_tuple(1, 5), hl::make_tuple(1, 1));
  const auto d = hl::make_layout(hl::make_tuple(2, 2), hl::make_tuple(1, 4));
  hl::ManagedView<int, decltype(a), Kokkos::HostSpace> dst("dst", a);
  hl::ManagedView<int, decltype(b), Kokkos::HostSpace> stride("stride", b);
  hl::ManagedView<int, decltype(c), Kokkos::HostSpace> shape("shape", c);
  hl::ManagedView<int, decltype(d), Kokkos::HostSpace> span("span", d);
  pi::expect_mismatch(dst, stride, "mode offsets");
  pi::expect_mismatch(dst, shape, "logical extents");
  pi::expect_mismatch(dst, span, "span");
}

TEST(PHYSICAL_SUITE, LogicalExtentMismatchThrows) {
  namespace pi = specfem::testing::physical_impl;
  // Same padded shape, strides and span; only the logical extent differs, so
  // only the logical-extent part of the descriptor catches it.
  const auto seven = sd::make_domain_layout<32>(hl::c<7>, hl::c<2>);
  const auto eight = sd::make_domain_layout<32>(8, 2);
  hl::ManagedView<int, decltype(seven), Kokkos::HostSpace> src("seven", seven);
  hl::ManagedView<int, decltype(eight), Kokkos::HostSpace> dst("eight", eight);
  ASSERT_EQ(src.required_span_size(), dst.required_span_size());
  pi::expect_mismatch(dst, src, "logical extents");
  pi::expect_mismatch(src, dst, "logical extents");
}

namespace specfem::testing::physical_impl {
template <typename View>
concept HasLabel = requires(const View &view) { view.label(); };
} // namespace specfem::testing::physical_impl

TEST(PHYSICAL_SUITE, ManagedViewsReportTheirLabel) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  const V field("field_label", mapping);
  EXPECT_EQ(field.label(), "field_label");
  const hl::ManagedView<const int, decltype(mapping), Kokkos::HostSpace>
      read_only(field);
  EXPECT_EQ(read_only.label(), "field_label");
  const V copy = field;
  EXPECT_EQ(copy.label(), "field_label");
  // Borrowed storage carries no allocation label.
  using Borrowed = decltype(hl::make_view(std::declval<int *>(), 64, mapping));
  static_assert(!specfem::testing::physical_impl::HasLabel<Borrowed>);
  static_assert(specfem::testing::physical_impl::HasLabel<V>);
}

namespace specfem::testing::physical_impl {
template <typename View>
concept HasAtOffset =
    requires(const View &view) { view.at_offset(std::size_t{ 0 }); };
} // namespace specfem::testing::physical_impl

TEST(PHYSICAL_SUITE, AtOffsetReusesOneOffsetAcrossEqualLayouts) {
  // B = 32 over (7, 2): lane e of row z sits at e + 32 * z.
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using V = hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace>;
  const V first("first", mapping);
  const V second("second", mapping);
  const std::size_t offset = first.offset(6, 1);
  EXPECT_EQ(offset, 38u);
  static_assert(std::is_same_v<decltype(first.at_offset(offset)), int &>);
  first.at_offset(offset) = 5;
  second.at_offset(offset) = 7;
  EXPECT_EQ(first(6, 1), 5);
  EXPECT_EQ(second(6, 1), 7);
  // The address of the first lane gives contiguous lanes, as SIMD loads use.
  int *const lanes = &first.at_offset(first.offset(0, 1));
  lanes[3] = 9;
  EXPECT_EQ(first(3, 1), 9);
  const hl::ManagedView<const int, decltype(mapping), Kokkos::HostSpace>
      read_only(first);
  static_assert(
      std::is_same_v<decltype(read_only.at_offset(offset)), const int &>);
  EXPECT_EQ(&read_only.at_offset(offset), &first.at_offset(offset));
  // The last physical element, a padding lane, is reachable.
  first.at_offset(63) = 11;
  EXPECT_EQ(first.at_offset(63), 11);
  // Raw offsets apply only to roots.
  using Slice = decltype(hl::subview(first, hl::all, 1));
  static_assert(!specfem::testing::physical_impl::HasAtOffset<Slice>);
  static_assert(specfem::testing::physical_impl::HasAtOffset<V>);
}

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
TEST(PHYSICAL_SUITE, AtOffsetBoundsDebug) {
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  const hl::ManagedView<int, decltype(mapping), Kokkos::HostSpace> field(
      "field", mapping);
  EXPECT_DEATH((void)field.at_offset(field.required_span_size()),
               "layout raw offset out of bounds");
}
#endif

namespace specfem::testing::physical_impl {
template <typename View>
concept HasHostMirror = requires { typename View::host_mirror_type; };

template <typename View>
using MirrorOf = decltype(hl::create_mirror_view(std::declval<const View &>()));
} // namespace specfem::testing::physical_impl

TEST(PHYSICAL_SUITE, HostMirrorTypeMatchesCreateMirrorView) {
  namespace impl = specfem::testing::physical_impl;
  using M = std::remove_cv_t<decltype(sd::make_domain_layout<32>(7, 2))>;
  using Host = hl::ManagedView<int, M, Kokkos::HostSpace>;
  using ConstHost = hl::ManagedView<const int, M, Kokkos::HostSpace>;
  using Device = hl::ManagedView<int, M>;
  using ConstDevice = hl::ManagedView<const int, M>;
  // A mutable host root is its own mirror; a const root mirrors to a
  // separate mutable host view.
  static_assert(std::is_same_v<Host::host_mirror_type, Host>);
  static_assert(std::is_same_v<ConstHost::host_mirror_type, Host>);
  static_assert(std::is_same_v<Host::host_mirror_type, impl::MirrorOf<Host>>);
  static_assert(
      std::is_same_v<ConstHost::host_mirror_type, impl::MirrorOf<ConstHost>>);
  static_assert(
      std::is_same_v<Device::host_mirror_type, impl::MirrorOf<Device>>);
  static_assert(std::is_same_v<ConstDevice::host_mirror_type,
                               impl::MirrorOf<ConstDevice>>);
  static_assert(std::is_same_v<typename Device::host_mirror_type::mapping_type,
                               typename Device::mapping_type>);
  // Borrowed and transformed views have no host mirror type.
  using Borrowed = decltype(hl::make_view(std::declval<int *>(), 64, M{}));
  using Slice = decltype(hl::subview(std::declval<const Host &>(), hl::all, 1));
  static_assert(!impl::HasHostMirror<Borrowed>);
  static_assert(!impl::HasHostMirror<Slice>);
}

namespace specfem::testing::physical_impl {
template <typename A, typename B>
concept SameLayoutCheckable =
    requires(const A &a, const B &b) { hl::require_same_layout(a, b); };

template <typename Mapping, typename... Views>
concept LayoutCheckable =
    requires(const Mapping &mapping, const Views &...views) {
      hl::require_layout(mapping, views...);
    };

// Checks device views inside a kernel before writing through a raw offset.
template <typename View>
void require_same_layout_on_device(const View &first, const View &second) {
  Kokkos::parallel_for(
      "require_same_layout_device", 1, KOKKOS_LAMBDA(int) {
        hl::require_layout(first.layout(), second, first);
        const std::size_t offset = first.offset(6, 1);
        second.at_offset(offset) = first.at_offset(offset) + 1;
      });
  Kokkos::fence();
}
} // namespace specfem::testing::physical_impl

TEST(PHYSICAL_SUITE, RequireSameLayoutAcceptsEqualLayouts) {
  namespace impl = specfem::testing::physical_impl;
  const auto mapping = sd::make_domain_layout<32>(7, 2);
  using M = std::remove_cv_t<decltype(mapping)>;
  using Device = hl::ManagedView<int, M>;
  const Device first("first", mapping);
  const Device second("second", first.layout());
  auto host = hl::create_mirror_view(first);
  // A device root and its host mirror differ in storage type, not mapping.
  hl::require_same_layout(first, host);
  hl::require_same_layout(host, second);
  const hl::ManagedView<const int, M> read_only(first);
  hl::require_same_layout(read_only, first);
  hl::require_layout(mapping, host, second, read_only);
  hl::fill(host, 0);
  host(6, 1) = 41;
  hl::deep_copy(first, host);
  impl::require_same_layout_on_device(first, second);
  hl::deep_copy(host, second);
  EXPECT_EQ(host(6, 1), 42);
  // Views over different mapping types cannot share raw offsets.
  using Other = hl::ManagedView<
      int, std::remove_cv_t<decltype(sd::make_domain_layout<64>(7, 2))>>;
  static_assert(!impl::SameLayoutCheckable<Device, Other>);
  static_assert(impl::SameLayoutCheckable<Device, decltype(host)>);
  static_assert(impl::LayoutCheckable<M, Device, decltype(host)>);
  static_assert(!impl::LayoutCheckable<M, Device, Other>);
  static_assert(!impl::LayoutCheckable<M>);
}

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
TEST(PHYSICAL_SUITE, RequireSameLayoutDebug) {
  using M = std::remove_cv_t<decltype(sd::make_domain_layout<32>(7, 2))>;
  using V = hl::ManagedView<int, M, Kokkos::HostSpace>;
  const V seven("seven", 7, 2);
  // Same tile count, strides and span; only the logical element count differs.
  const V six("six", 6, 2);
  const V wider("wider", 7, 3);
  const V two_tiles("two_tiles", 33, 2);
  const V empty;
  hl::require_same_layout(seven, V("copy", seven.layout()));
  EXPECT_DEATH(hl::require_same_layout(seven, six), "layout mismatch");
  EXPECT_DEATH(hl::require_layout(seven.layout(), seven, six),
               "layout mismatch");
  EXPECT_DEATH(hl::require_same_layout(seven, wider), "layout mismatch");
  EXPECT_DEATH(hl::require_same_layout(two_tiles, seven), "layout mismatch");
  EXPECT_DEATH(hl::require_same_layout(empty, seven), "layout mismatch");
}
#endif

namespace specfem::testing::physical_impl {
class PhysicalEnvironment : public ::testing::Environment {
public:
  void SetUp() override { Kokkos::initialize(); }
  void TearDown() override { Kokkos::finalize(); }
};
} // namespace specfem::testing::physical_impl

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new specfem::testing::physical_impl::PhysicalEnvironment);
  return RUN_ALL_TESTS();
}
