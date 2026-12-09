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
#include "specfem/experimental/layout/kokkos.hpp"
#include <limits>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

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
#else
  using M = sd::DomainLayout<Kokkos::dextents<std::size_t, 2>, 32>;
  hl::ManagedView<int, M> v("control", 7, 2);
  [[maybe_unused]] const auto made =
      sd::make_domain_view<int, 32>("made", 7, hl::c<2>);
#endif
}
