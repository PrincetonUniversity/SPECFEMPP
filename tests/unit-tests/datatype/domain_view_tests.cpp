#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#define DOMAIN_VIEW_SUITE DomainViewDebug
#define DOMAIN_FAMILY_SUITE DomainViewFamilyDebug
#else
#define DOMAIN_VIEW_SUITE DomainView
#define DOMAIN_FAMILY_SUITE DomainViewFamily
#endif
#include "../collapse_failures.hpp"
#include "specfem/data_access/container.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/datatype/simd.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include "specfem/experimental/layout/subview.hpp"
#include "specfem/experimental/layout/tile.hpp"
#include "specfem/experimental/layout/transform.hpp"
#include <Kokkos_Core.hpp>
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

namespace specfem::testing::domain_view_impl {

class DomainViewEnvironment : public ::testing::Environment {
public:
  void SetUp() override { Kokkos::initialize(); }
  void TearDown() override { Kokkos::finalize(); }
};

using DeviceSpace = Kokkos::DefaultExecutionSpace::memory_space;

// The alias with an explicit storage tile, so B = 32 and 64 run on every
// backend. With B = domain_tile_size it is the production alias.
template <typename T, std::size_t Rank, std::size_t B, typename Space>
using TiledView =
    hl::ManagedView<T, sd::DomainLayout<Kokkos::dextents<std::size_t, Rank>, B>,
                    Space>;

template <std::size_t Rank, std::size_t B> struct Family {
  static constexpr std::size_t rank = Rank;
  static constexpr std::size_t tile = B;
};

template <std::size_t Rank> using Index = std::array<std::size_t, Rank>;

// Independent offset oracle. B = 1 is LayoutLeft with strides
// (1, N, N * E1, ...). B > 1 places lane e % B of tile e / B before the other
// axes: (e / B) * B * P + e % B + B * (i1 + E1 * (i2 + E2 * (...))).
template <std::size_t B, std::size_t Rank>
std::size_t oracle_offset(const Index<Rank> &extents,
                          const Index<Rank> &index) {
  std::size_t inner = 0;
  for (std::size_t r = Rank - 1; r > 0; --r) {
    inner = index[r] + extents[r] * inner;
  }
  if constexpr (B == 1) {
    return index[0] + extents[0] * inner;
  } else {
    std::size_t trailing = 1;
    for (std::size_t r = 1; r < Rank; ++r) {
      trailing *= extents[r];
    }
    return (index[0] / B) * B * trailing + index[0] % B + B * inner;
  }
}

// Physical span: zero for any empty axis, the extent product for B = 1, and
// whole tiles over the element axis for B > 1.
template <std::size_t B, std::size_t Rank>
std::size_t oracle_span(const Index<Rank> &extents) {
  std::size_t span = 1;
  for (std::size_t r = 1; r < Rank; ++r) {
    span *= extents[r];
  }
  const std::size_t n = extents[0];
  return span * (B == 1 ? n : (n / B + (n % B != 0)) * B);
}

template <typename View, std::size_t Rank>
View allocate(const std::string &label, const Index<Rank> &extents) {
  return std::apply(
      [&](auto... e) { return View(label, static_cast<int>(e)...); }, extents);
}

// Calls f(index) for every index below the given bounds.
template <std::size_t Rank, typename F>
void for_each_index(const Index<Rank> &bounds, F &&f) {
  std::size_t count = 1;
  for (const auto bound : bounds) {
    count *= bound;
  }
  for (std::size_t linear = 0; linear < count; ++linear) {
    Index<Rank> index{};
    std::size_t remaining = linear;
    for (std::size_t r = 0; r < Rank; ++r) {
      index[r] = remaining % bounds[r];
      remaining /= bounds[r];
    }
    f(index);
  }
}

// Element counts around tile boundaries, and trailing extents for one rank,
// including an empty trailing axis.
template <std::size_t Rank, std::size_t B>
std::vector<Index<Rank>> family_extents() {
  constexpr std::size_t trailing[] = { 3, 2, 2, 3, 2 };
  std::vector<Index<Rank>> result;
  for (const std::size_t n :
       { std::size_t{ 0 }, std::size_t{ 1 }, B - 1, B, B + 1, 2 * B + 1 }) {
    Index<Rank> extents{ n };
    for (std::size_t r = 1; r < Rank; ++r) {
      extents[r] = trailing[r - 1];
    }
    result.push_back(extents);
  }
  Index<Rank> empty_trailing{ 2 * B + 1 };
  for (std::size_t r = 1; r < Rank; ++r) {
    empty_trailing[r] = r == Rank - 1 ? 0 : trailing[r - 1];
  }
  result.push_back(empty_trailing);
  return result;
}

template <specfem::element::dimension_tag DimensionTag>
void check_unaligned_simd_access();

template <typename View> void write_on_device(const View &field);

template <std::size_t B> void transform_on_device(std::size_t nelements);

template <std::size_t B> void check_physical_padding_round_trip();

} // namespace specfem::testing::domain_view_impl

namespace impl = specfem::testing::domain_view_impl;

template <specfem::element::dimension_tag DimensionTag>
void specfem::testing::domain_view_impl::check_unaligned_simd_access() {
  using simd = specfem::datatype::simd<float, true>;
  using mask_type = typename simd::mask_type;
  using tag_type = typename simd::tag_type;
  constexpr int width = simd::size();
  constexpr std::size_t rank =
      DimensionTag == specfem::element::dimension_tag::dim2 ? 3 : 4;
  using view_type = sd::DomainView<float, rank, DeviceSpace>;
  const int nelements = 2 * width;
  auto view = [&]() {
    if constexpr (rank == 3) {
      return view_type("unaligned", nelements, 3, 2);
    } else {
      return view_type("unaligned", nelements, 3, 2, 2);
    }
  }();
  auto host = hl::create_mirror_view(view);
  auto value = [&](int e, int z) -> float & {
    if constexpr (rank == 3) {
      return host(e, z, 0);
    } else {
      return host(e, z, 0, 0);
    }
  };
  for (int e = 0; e < nelements; ++e) {
    for (int z = 0; z < 3; ++z) {
      value(e, z) = 100 * z + e;
    }
  }

  // Start inside a former storage tile, then exercise a partial final vector.
  for (int first = 1; first < nelements; first += width) {
    const mask_type mask(
        [&](std::size_t lane) { return first + lane < nelements; });
    auto lanes = Kokkos::Experimental::simd_partial_load(&value(first, 1), mask,
                                                         tag_type());
    for (int lane = 0; lane < width && first + lane < nelements; ++lane) {
      EXPECT_NEAR(lanes[lane], 100 + first + lane, 1.e-6);
    }
    lanes += typename simd::datatype(1000);
    Kokkos::Experimental::simd_partial_store(lanes, &value(first, 1), mask,
                                             tag_type());
  }

  hl::deep_copy(view, host);
  view_type clone("snapshot", view.layout());
  hl::deep_copy(clone, view);
  auto result = hl::create_mirror_view(clone);
  hl::deep_copy(result, clone);
  for (int e = 0; e < nelements; ++e) {
    for (int z = 0; z < 3; ++z) {
      const std::size_t offset = [&]() {
        if constexpr (rank == 3) {
          return result.offset(e, z, 0);
        } else {
          return result.offset(e, z, 0, 0);
        }
      }();
      const float expected = 100 * z + e + (z == 1 && e > 0 ? 1000 : 0);
      EXPECT_NEAR(result.at_offset(offset), expected, 1.e-6);
    }
  }
}

template <typename View>
void specfem::testing::domain_view_impl::write_on_device(const View &field) {
  Kokkos::parallel_for(
      "domain_view_write", field.extent(0), KOKKOS_LAMBDA(const int e) {
        for (std::size_t z = 0; z < field.extent(1); ++z) {
          for (std::size_t x = 0; x < field.extent(2); ++x) {
            field(e, z, x) = static_cast<int>(100 * e + 10 * z + x);
          }
        }
      });
  Kokkos::fence();
}

template <std::size_t B>
void specfem::testing::domain_view_impl::transform_on_device(
    const std::size_t nelements) {
  using View = TiledView<int, 3, B, DeviceSpace>;
  const View field("device_transforms", nelements, 3, 2);
  hl::fill(field, -1);
  Kokkos::View<int *, DeviceSpace> invalid("invalid_lanes", 1);
  Kokkos::parallel_for(
      "domain_view_transforms", 1, KOKKOS_LAMBDA(int) {
        // Mappings are built inside the kernel without allocation.
        const typename View::mapping_type mapping(nelements, 3, 2);
        const auto row = hl::subview(field, hl::all, 1, hl::all);
        const auto lanes = hl::tile(field, hl::c<2>, hl::all, hl::all);
        for (std::size_t e = 0; e < nelements; ++e) {
          row(e, 0) = static_cast<int>(mapping.offset(hl::make_tuple(e, 1, 0)));
          lanes(e, 2, 1) = static_cast<int>(e);
        }
        // Padding lanes of the last tile are outside the logical domain.
        for (std::size_t e = nelements; e < (nelements / B + 1) * B; ++e) {
          invalid(0) += field.valid(e, 0, 0) ? 0 : 1;
        }
      });
  Kokkos::fence();
  auto host = hl::create_mirror_view(field);
  hl::deep_copy(host, field);
  const auto host_invalid =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, invalid);
  EXPECT_EQ(static_cast<std::size_t>(host_invalid(0)),
            (nelements / B + 1) * B - nelements);
  for (std::size_t e = 0; e < nelements; ++e) {
    EXPECT_EQ(host(e, 1, 0), static_cast<int>(host.offset(e, 1, 0)));
    EXPECT_EQ(host(e, 2, 1), static_cast<int>(e));
    EXPECT_EQ(host(e, 0, 0), -1);
  }
}

template <typename Family>
class DOMAIN_FAMILY_SUITE : public ::testing::Test {};

// dim2 scalar/vector/tensor are ranks 3/4/5 and dim3 are 4/5/6.
using DomainFamilies = ::testing::Types<
    impl::Family<3, 1>, impl::Family<4, 1>, impl::Family<5, 1>,
    impl::Family<6, 1>, impl::Family<3, 32>, impl::Family<4, 32>,
    impl::Family<5, 32>, impl::Family<6, 32>, impl::Family<3, 64>,
    impl::Family<4, 64>, impl::Family<5, 64>, impl::Family<6, 64>>;
TYPED_TEST_SUITE(DOMAIN_FAMILY_SUITE, DomainFamilies);

TYPED_TEST(DOMAIN_FAMILY_SUITE, OffsetAndSpanOracle) {
  constexpr std::size_t Rank = TypeParam::rank;
  constexpr std::size_t B = TypeParam::tile;
  using View = impl::TiledView<int, Rank, B, Kokkos::HostSpace>;
  for (const auto &extents : impl::family_extents<Rank, B>()) {
    COLLAPSE_FAILURES(::testing::Message()
                      << "rank " << Rank << " B " << B << " N " << extents[0]
                      << " last " << extents[Rank - 1]);
    const auto field = impl::allocate<View>("oracle", extents);
    for (std::size_t r = 0; r < Rank; ++r) {
      EXPECT_EQ(field.extent(r), extents[r]);
    }
    const std::size_t span = impl::oracle_span<B>(extents);
    EXPECT_EQ(field.required_span_size(), span);
    EXPECT_EQ(field.storage_span_size(), span);
    std::set<std::size_t> offsets;
    impl::for_each_index<Rank>(extents, [&](const impl::Index<Rank> &index) {
      const std::size_t offset = std::apply(
          [&](auto... i) -> std::size_t { return field.offset(i...); }, index);
      EXPECT_EQ(offset, impl::oracle_offset<B>(extents, index));
      EXPECT_LT(offset, span);
      EXPECT_TRUE(offsets.insert(offset).second);
      EXPECT_TRUE(
          std::apply([&](auto... i) { return field.valid(i...); }, index));
    });
  }
}

TYPED_TEST(DOMAIN_FAMILY_SUITE, PaddingValidity) {
  constexpr std::size_t Rank = TypeParam::rank;
  constexpr std::size_t B = TypeParam::tile;
  using View = impl::TiledView<int, Rank, B, Kokkos::HostSpace>;
  for (const auto &extents : impl::family_extents<Rank, B>()) {
    COLLAPSE_FAILURES(::testing::Message()
                      << "rank " << Rank << " B " << B << " N " << extents[0]
                      << " last " << extents[Rank - 1]);
    const auto field = impl::allocate<View>("padding", extents);
    // Every lane of the element envelope, padding included.
    auto envelope = extents;
    envelope[0] = B == 1 ? extents[0] : (extents[0] / B + 1) * B;
    std::size_t padding = 0;
    impl::for_each_index<Rank>(envelope, [&](const impl::Index<Rank> &index) {
      const bool valid =
          std::apply([&](auto... i) { return field.valid(i...); }, index);
      EXPECT_EQ(valid, index[0] < extents[0]);
      padding += valid ? 0 : 1;
    });
    if constexpr (B == 1) {
      EXPECT_EQ(padding, 0u);
    }
  }
}

TEST(DOMAIN_VIEW_SUITE, AliasIdentity) {
  using Space = impl::DeviceSpace;
  using V = sd::DomainView<float, 4, Space>;
  static_assert(
      std::is_same_v<
          V, hl::ManagedView<float,
                             sd::DomainLayout<Kokkos::dextents<std::size_t, 4>>,
                             Space>>);
  static_assert(
      std::is_same_v<V,
                     impl::TiledView<float, 4, sd::domain_tile_size, Space>>);
  static_assert(V::mapping_type::tile_size == sd::domain_tile_size);
  static_assert(!Kokkos::is_view_v<V>);
  static_assert(V::rank() == 4);
  // Equal rank gives one type, whatever the dimension: the dim2 vector and
  // the dim3 scalar containers share it.
  using dim2 = specfem::data_access::impl::ContainerValueType<
      specfem::data_access::ContainerType::domain,
      specfem::element::dimension_tag::dim2>;
  using dim3 = specfem::data_access::impl::ContainerValueType<
      specfem::data_access::ContainerType::domain,
      specfem::element::dimension_tag::dim3>;
  static_assert(std::is_same_v<dim2::vector_type<float, Space>, V>);
  static_assert(std::is_same_v<dim3::scalar_type<float, Space>, V>);
  static_assert(std::is_same_v<dim2::scalar_type<float, Space>,
                               sd::DomainView<float, 3, Space>>);
  static_assert(std::is_same_v<dim2::tensor_type<float, Space>,
                               sd::DomainView<float, 5, Space>>);
  static_assert(std::is_same_v<dim3::vector_type<float, Space>,
                               sd::DomainView<float, 5, Space>>);
  static_assert(std::is_same_v<dim3::tensor_type<float, Space>,
                               sd::DomainView<float, 6, Space>>);
  // Fresh configurations and their copies are roots.
  static_assert(V::is_physical_root);
  const V field("identity", 7, 3, 2, 2);
  const V copy = field;
  static_assert(decltype(copy)::is_physical_root);
  static_assert(
      std::is_same_v<typename V::host_mirror_type,
                     decltype(hl::create_mirror_view(std::declval<V>()))>);
  // Every transformation, including identity, is a derived view.
  static_assert(!decltype(hl::permute<hl::ModePath<>, 0, 1, 2, 3>(
      field))::is_physical_root);
  static_assert(!decltype(hl::subview(field, hl::all, hl::all, hl::all,
                                      hl::all))::is_physical_root);
}

TEST(DOMAIN_VIEW_SUITE, ConstructionForms) {
  using V = sd::DomainView<int, 3, Kokkos::HostSpace>;
  const V empty;
  EXPECT_EQ(empty.required_span_size(), 0u);
  EXPECT_EQ(empty.storage_span_size(), 0u);
  // Production containers pass int extents.
  const int nspec = 7;
  const int ngllz = 3;
  const int ngllx = 2;
  const V field("field", nspec, ngllz, ngllx);
  EXPECT_EQ(field.label(), "field");
  EXPECT_EQ(field.extent(0), 7u);
  EXPECT_EQ(field.extent(1), 3u);
  EXPECT_EQ(field.extent(2), 2u);
  field(6, 2, 1) = 13;
  EXPECT_EQ(field(hl::make_tuple(6, 2, 1)), 13);
  const V from_layout("from_layout", field.layout());
  EXPECT_EQ(from_layout.label(), "from_layout");
  EXPECT_EQ(from_layout.required_span_size(), field.required_span_size());
  EXPECT_NE(from_layout.flat_storage().data(), field.flat_storage().data());
  const V copy = field;
  EXPECT_EQ(copy.flat_storage().data(), field.flat_storage().data());
  V assigned;
  assigned = field;
  assigned(0, 0, 0) = 17;
  EXPECT_EQ(field(0, 0, 0), 17);
  EXPECT_EQ(copy(6, 2, 1), 13);
}

TEST(DOMAIN_VIEW_SUITE, ManagedLifetime) {
  using V = sd::DomainView<int, 3, Kokkos::HostSpace>;
  const auto [copy, slice] = []() {
    const V local("local", 7, 3, 2);
    local(6, 1, 0) = 23;
    local(5, 1, 1) = 29;
    return std::make_pair(V(local), hl::subview(local, hl::all, 1, hl::all));
  }();
  EXPECT_EQ(copy.label(), "local");
  EXPECT_EQ(copy(6, 1, 0), 23);
  EXPECT_EQ(slice(5, 1), 29);
  slice(6, 0) = 31;
  EXPECT_EQ(copy(6, 1, 0), 31);
}

TEST(DOMAIN_VIEW_SUITE, RawOffsetReuse) {
  using V = sd::DomainView<int, 4, Kokkos::HostSpace>;
  const V xix("xix", 9, 3, 3, 3);
  const V jacobian("jacobian", xix.layout());
  hl::require_same_layout(xix, jacobian);
  for (std::size_t e = 0; e < 9; ++e) {
    // One offset per point, applied to every field.
    const std::size_t offset = xix.offset(e, 2, 1, 0);
    xix.at_offset(offset) = static_cast<int>(e);
    jacobian.at_offset(offset) = static_cast<int>(10 * e);
  }
  for (std::size_t e = 0; e < 9; ++e) {
    EXPECT_EQ(xix(e, 2, 1, 0), static_cast<int>(e));
    EXPECT_EQ(jacobian(e, 2, 1, 0), static_cast<int>(10 * e));
  }
  // The offset addresses storage, so a write through an alias is visible.
  const V alias = jacobian;
  alias.at_offset(jacobian.offset(8, 0, 0, 0)) = -5;
  EXPECT_EQ(jacobian(8, 0, 0, 0), -5);
}

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
TEST(DOMAIN_VIEW_SUITE, RawOffsetMismatchAborts) {
  using V = sd::DomainView<int, 4, Kokkos::HostSpace>;
  const V first("first", 9, 3, 3, 3);
  const V fewer_elements("fewer_elements", 8, 3, 3, 3);
  const V other_points("other_points", 9, 3, 3, 2);
  EXPECT_DEATH(hl::require_same_layout(first, fewer_elements),
               "layout mismatch");
  EXPECT_DEATH(hl::require_same_layout(other_points, first), "layout mismatch");
  EXPECT_DEATH((void)first.at_offset(first.required_span_size()),
               "raw offset out of bounds");
}
#endif

TEST(DOMAIN_VIEW_SUITE, MirrorsAndSnapshots) {
  using V = sd::DomainView<int, 3, impl::DeviceSpace>;
  const V field("field", 7, 3, 2);
  impl::write_on_device(field);
  auto host = hl::create_mirror_view(field);
  static_assert(std::is_same_v<decltype(host), typename V::host_mirror_type>);
  hl::deep_copy(host, field);
  EXPECT_EQ(host(6, 2, 1), 621);

  // Snapshot clone named after the live view, then save, reset and restore.
  const V snapshot(std::string(field.label()) + "_snapshot", field.layout());
  EXPECT_EQ(snapshot.label(), "field_snapshot");
  hl::deep_copy(snapshot, field);
  hl::fill(field, 0);
  hl::deep_copy(host, field);
  EXPECT_EQ(host(6, 2, 1), 0);
  hl::deep_copy(field, snapshot);
  hl::deep_copy(host, field);
  EXPECT_EQ(host(6, 2, 1), 621);

  // A mutable host root is its own mirror; a const one gets a writable copy.
  using H = sd::DomainView<int, 3, Kokkos::HostSpace>;
  const H mutable_host("mutable_host", 7, 3, 2);
  auto shared = hl::create_mirror_view(mutable_host);
  static_assert(std::is_same_v<typename H::host_mirror_type, H>);
  EXPECT_EQ(shared.flat_storage().data(), mutable_host.flat_storage().data());
  mutable_host(1, 1, 1) = 4;
  const hl::ManagedView<const int, typename H::mapping_type, Kokkos::HostSpace>
      read_only(mutable_host);
  auto separate = hl::create_mirror_view(read_only);
  static_assert(std::is_same_v<decltype(separate), H>);
  EXPECT_NE(separate.flat_storage().data(), mutable_host.flat_storage().data());
  hl::deep_copy(separate, read_only);
  separate(1, 1, 1) = 8;
  EXPECT_EQ(mutable_host(1, 1, 1), 4);
}

template <std::size_t B>
void specfem::testing::domain_view_impl::check_physical_padding_round_trip() {
  using V = TiledView<int, 4, B, DeviceSpace>;
  const V field("field", 2 * B + 1, 2, 2, 2);
  auto host = hl::create_mirror_view(field);
  hl::fill(host, -7);
  for (std::size_t e = 0; e < field.extent(0); ++e) {
    host(e, 1, 0, 1) = static_cast<int>(e);
  }
  hl::deep_copy(field, host);
  const V saved("saved", field.layout());
  hl::deep_copy(saved, field);
  hl::fill(field, 0);
  hl::deep_copy(field, saved);
  // A separate allocation, since a CPU mirror shares the field's storage.
  const typename V::host_mirror_type check("check", field.layout());
  hl::deep_copy(check, field);
  // Copies and fills cover the whole physical span, padding lanes included.
  std::size_t marked = 0;
  for (std::size_t offset = 0; offset < check.required_span_size(); ++offset) {
    const int value = check.at_offset(offset);
    if (value != -7) {
      ++marked;
    }
  }
  EXPECT_EQ(marked, field.extent(0));
  for (std::size_t e = 0; e < field.extent(0); ++e) {
    EXPECT_EQ(check(e, 1, 0, 1), static_cast<int>(e));
  }
}

TEST(DOMAIN_VIEW_SUITE, PhysicalPaddingRoundTrip) {
  impl::check_physical_padding_round_trip<1>();
  impl::check_physical_padding_round_trip<32>();
  impl::check_physical_padding_round_trip<64>();
  // Empty allocations copy and fill nothing.
  using V = sd::DomainView<int, 3, Kokkos::HostSpace>;
  const V empty("empty", 0, 3, 2);
  EXPECT_EQ(empty.required_span_size(), 0u);
  hl::fill(empty, 1);
  const V other("other", empty.layout());
  hl::deep_copy(other, empty);
}

TEST(DOMAIN_VIEW_SUITE, BorrowedRegion) {
  using V = impl::TiledView<int, 3, 32, Kokkos::HostSpace>;
  const V owner("owner", 7, 3, 2);
  hl::fill(owner, 3);
  using Native = Kokkos::View<int *, Kokkos::HostSpace,
                              Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  // An exact-span borrowed root keeps physical operations.
  const auto borrowed = hl::make_view(
      Native(owner.flat_storage().data(), owner.required_span_size()),
      owner.layout());
  static_assert(decltype(borrowed)::is_physical_root);
  hl::fill(borrowed, 5);
  EXPECT_EQ(owner(6, 2, 1), 5);
  auto mirror = hl::create_mirror_view(borrowed);
  EXPECT_EQ(mirror.flat_storage().data(), owner.flat_storage().data());
#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
  Kokkos::View<int *, Kokkos::HostSpace> larger("larger",
                                                owner.required_span_size() + 1);
  const auto oversized =
      hl::make_view(Native(larger.data(), larger.extent(0)), owner.layout());
  EXPECT_DEATH(hl::fill(oversized, 1), "exact storage span");
  EXPECT_DEATH(hl::deep_copy(owner, oversized), "exact storage span");
#endif
}

TEST(DOMAIN_VIEW_SUITE, DeviceDomainAccessAndTransforms) {
  impl::transform_on_device<32>(33);
  impl::transform_on_device<64>(7);
}

TEST(DOMAIN_VIEW_SUITE, DomainCheckedArithmetic) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  using M32 =
      typename impl::TiledView<int, 1, 32, Kokkos::HostSpace>::mapping_type;
  using M64 =
      typename impl::TiledView<int, 1, 64, Kokkos::HostSpace>::mapping_type;
  using P32 =
      typename impl::TiledView<int, 2, 32, Kokkos::HostSpace>::mapping_type;
  using P64 =
      typename impl::TiledView<int, 2, 64, Kokkos::HostSpace>::mapping_type;
  // The largest element count whose tile envelope is representable, P = 1.
  EXPECT_EQ(M32(maximum - 31).required_span_size(), maximum - 31);
  EXPECT_EQ(M64(maximum - 63).required_span_size(), maximum - 63);
  // With P = 2, the largest aligned element count and the largest stride.
  const std::size_t half32 = (maximum / 2) / 32 * 32;
  const std::size_t half64 = (maximum / 2) / 64 * 64;
  EXPECT_EQ(P32(half32, 2).required_span_size(), 2 * half32);
  EXPECT_EQ(P64(half64, 2).required_span_size(), 2 * half64);
  EXPECT_EQ(P32(1, maximum / 32).required_span_size(), maximum / 32 * 32);
  EXPECT_EQ(P64(1, maximum / 64).required_span_size(), maximum / 64 * 64);
  // An empty axis needs no arithmetic, whatever the other extents.
  EXPECT_EQ(P64(0, maximum).required_span_size(), 0u);
}

#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
TEST(DOMAIN_VIEW_SUITE, DomainDebugOverflow) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  using M32 =
      typename impl::TiledView<int, 1, 32, Kokkos::HostSpace>::mapping_type;
  using M64 =
      typename impl::TiledView<int, 1, 64, Kokkos::HostSpace>::mapping_type;
  using P32 =
      typename impl::TiledView<int, 2, 32, Kokkos::HostSpace>::mapping_type;
  using P64 =
      typename impl::TiledView<int, 2, 64, Kokkos::HostSpace>::mapping_type;
  // The tile count of max(size_t) fits; whole tiles of it do not.
  EXPECT_DEATH((void)M32(maximum), "overflow");
  EXPECT_DEATH((void)M64(maximum), "overflow");
  EXPECT_DEATH((void)M32(maximum - 30), "overflow");
  EXPECT_DEATH((void)M64(maximum - 62), "overflow");
  // One element beyond the largest aligned count with P = 2.
  EXPECT_DEATH((void)P32((maximum / 2) / 32 * 32 + 1, 2), "overflow");
  EXPECT_DEATH((void)P64((maximum / 2) / 64 * 64 + 1, 2), "overflow");
  // A tile stride B * P beyond the representable range.
  EXPECT_DEATH((void)P32(1, maximum / 32 + 1), "overflow");
  EXPECT_DEATH((void)P64(1, maximum / 64 + 1), "overflow");
}
#endif

// The CPU element axis has stride 1, a layout property that a later CPU
// layout change must revisit.
#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP)
TEST(DOMAIN_VIEW_SUITE, UnalignedSimdAccess2d) {
  impl::check_unaligned_simd_access<specfem::element::dimension_tag::dim2>();
}

TEST(DOMAIN_VIEW_SUITE, UnalignedSimdAccess3d) {
  impl::check_unaligned_simd_access<specfem::element::dimension_tag::dim3>();
}
#endif

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  // Death tests fork after Kokkos may have started host threads.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ::testing::AddGlobalTestEnvironment(new impl::DomainViewEnvironment);
  return RUN_ALL_TESTS();
}
