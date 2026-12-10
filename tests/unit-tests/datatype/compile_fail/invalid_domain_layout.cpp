// Overrides NDEBUG for this file only. Keep each target single-source and
// NO_UNITY, because other files would see a different layout.hpp (ODR).
#if DOMAIN_COMPILE_DEBUG
#undef NDEBUG
#else
#ifndef NDEBUG
#define NDEBUG
#endif
#endif
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include "specfem/experimental/layout/subview.hpp"
#include "specfem/experimental/layout/transform.hpp"
#include "specfem/io/impl/layout_view.hpp"
#include <limits>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

namespace domain_layout_compile_impl {
struct Dataset {
  void write() {}
  void read() {}
};

struct Group {
  template <typename ViewType>
  Dataset createDataset(const std::string &, const ViewType &) {
    return {};
  }

  template <typename ViewType>
  Dataset openDataset(const std::string &, const ViewType &) {
    return {};
  }
};
} // namespace domain_layout_compile_impl

void construct_domain_layout() {
#if DOMAIN_COMPILE_CASE == 1
  // One extent for a rank-two layout.
  using M = sd::DomainLayout<Kokkos::dextents<std::size_t, 2>, 32>;
  hl::ManagedView<int, M> v("bad_rank", 7);
#elif DOMAIN_COMPILE_CASE == 2
  using M = sd::DomainLayout<Kokkos::extents<std::size_t, 7>, 32>;
  [[maybe_unused]] const M m(hl::c<8>);
#elif DOMAIN_COMPILE_CASE == 3
  using M = sd::DomainLayout<Kokkos::dextents<std::size_t, 1>, 32>;
  hl::ManagedView<int, M> v("boolean_extent", true);
#elif DOMAIN_COMPILE_CASE == 4
  [[maybe_unused]] const auto m = sd::make_domain_layout<32>(
      hl::c<std::numeric_limits<std::size_t>::max()>);
#elif DOMAIN_COMPILE_CASE == 5
  [[maybe_unused]] const auto m = sd::make_domain_layout<32>(hl::c<-1>);
#elif DOMAIN_COMPILE_CASE == 6
  [[maybe_unused]] const auto m = sd::make_domain_layout<0>(7);
#elif DOMAIN_COMPILE_CASE == 7
  [[maybe_unused]] const auto m =
      sd::make_domain_layout<32>(Kokkos::extents<std::size_t>{});
#elif DOMAIN_COMPILE_CASE >= 8
  using V = sd::DomainView<int, 2, Kokkos::HostSpace>;
  const V v("domain", 7, 2);
#if DOMAIN_COMPILE_CASE == 8
  // An identity transformation is no longer a root.
  hl::fill(hl::permute<hl::ModePath<>, 0, 1>(v), 1);
#elif DOMAIN_COMPILE_CASE == 9
  // Neither is a full-range subview.
  hl::deep_copy(hl::subview(v, hl::all, hl::all), v);
#elif DOMAIN_COMPILE_CASE == 10
  // Borrowed raw-pointer views have no host mirror type.
  int buffer[14]{};
  using Borrowed = decltype(hl::make_view(buffer, 14, v.layout()));
  [[maybe_unused]] typename Borrowed::host_mirror_type mirror;
#elif DOMAIN_COMPILE_CASE == 11
  // Transformed views have no host mirror type.
  using Slice = decltype(hl::subview(v, hl::all, 1));
  [[maybe_unused]] typename Slice::host_mirror_type mirror;
#elif DOMAIN_COMPILE_CASE == 12
  // A domain view is never built from a transformed layout.
  const V w("transformed", hl::permute<hl::ModePath<>, 1, 0>(v.layout()));
#elif DOMAIN_COMPILE_CASE == 13
  // Const destinations.
  const hl::ManagedView<const int, typename V::mapping_type, Kokkos::HostSpace>
      read_only(v);
  hl::deep_copy(read_only, v);
#elif DOMAIN_COMPILE_CASE == 14
  // Wrong number of extents.
  const sd::DomainView<int, 3, Kokkos::HostSpace> w("wrong_rank", 7, 2);
#elif DOMAIN_COMPILE_CASE == 15
  // Element conversion.
  const sd::DomainView<double, 2, Kokkos::HostSpace> w("double", 7, 2);
  hl::deep_copy(w, v);
#elif DOMAIN_COMPILE_CASE == 16
  // Raw offsets are never shared between different mapping types.
  const hl::ManagedView<int,
                        sd::DomainLayout<Kokkos::dextents<std::size_t, 2>,
                                         sd::domain_tile_size + 1>,
                        Kokkos::HostSpace>
      w("other_tile", 7, 2);
  hl::require_same_layout(v, w);
#elif DOMAIN_COMPILE_CASE == 17
  // Raw offsets apply only to roots.
  [[maybe_unused]] const int x = hl::subview(v, hl::all, 1).at_offset(0);
#elif DOMAIN_COMPILE_CASE == 18
  domain_layout_compile_impl::Group file;
  specfem::io::impl::write_layout_view(file, "state",
                                       hl::subview(v, hl::all, hl::all));
#elif DOMAIN_COMPILE_CASE == 19
  int buffer[14]{};
  domain_layout_compile_impl::Group file;
  specfem::io::impl::write_layout_view(file, "state",
                                       hl::make_view(buffer, 14, v.layout()));
#elif DOMAIN_COMPILE_CASE == 20
  const Kokkos::View<const int *, Kokkos::HostSpace> native =
      v.flat_storage().native;
  const auto readonly = hl::make_view(native, v.layout());
  domain_layout_compile_impl::Group file;
  specfem::io::impl::read_layout_view(file, "state", readonly);
#elif DOMAIN_COMPILE_CASE == 21
  const sd::DomainView<int, 2, Kokkos::DefaultExecutionSpace::memory_space>
      device("device", 7, 2);
  domain_layout_compile_impl::Group file;
  specfem::io::impl::write_layout_view(file, "state", device);
#endif
#else
  using M = sd::DomainLayout<Kokkos::dextents<std::size_t, 2>, 32>;
  hl::ManagedView<int, M> v("control", 7, 2);
  [[maybe_unused]] const auto made =
      sd::make_domain_view<int, 32>("made", 7, hl::c<2>);
  // Each setup line of the physical-view cases compiles on a valid input.
  using V = sd::DomainView<int, 2, Kokkos::HostSpace>;
  const V field("domain", 7, 2);
  const V clone("clone", field.layout());
  auto mirror = hl::create_mirror_view(field);
  [[maybe_unused]] typename V::host_mirror_type declared = mirror;
  hl::fill(field, 1);
  hl::deep_copy(clone, field);
  hl::require_same_layout(field, mirror);
  [[maybe_unused]] const int x = field.at_offset(field.offset(6, 1));
  domain_layout_compile_impl::Group file;
  specfem::io::impl::write_layout_view(file, "state", field);
  specfem::io::impl::read_layout_view(file, "state", field);
  int buffer[14]{};
  [[maybe_unused]] const auto borrowed =
      hl::make_view(buffer, 14, field.layout());
  [[maybe_unused]] const auto slice = hl::subview(field, hl::all, 1);
  [[maybe_unused]] const auto permuted =
      hl::permute<hl::ModePath<>, 1, 0>(field.layout());
#endif
}
