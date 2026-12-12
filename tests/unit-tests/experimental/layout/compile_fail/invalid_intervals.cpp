#include "../restricted_mapping.hpp"
#include "specfem/experimental/layout/tile.hpp"

namespace hl = specfem::experimental::layout;
namespace hli = specfem::experimental::layout_impl;

namespace specfem::testing::invalid_intervals_impl {
struct IdentityStep {
  template <typename Shape, typename Coordinate>
  KOKKOS_INLINE_FUNCTION constexpr auto
  back(const Shape &shape, const Coordinate &coord, bool &) const {
    return hli::make_level(shape, coord);
  }
};
} // namespace specfem::testing::invalid_intervals_impl

int main() {
  const auto shape = hl::make_tuple(hl::make_tuple(2, 3), 2);
  const auto strides = hl::make_tuple(hl::make_tuple(1, 2), 6);
  const auto root = hl::make_layout(shape, strides);
  const auto bounded = hl::make_layout(shape, strides, hl::make_tuple(5, 2));

#if INTERVAL_COMPILE_CASE == 1
  (void)hl::valid_intervals(hl::group<hl::ModePath<>, 0, 2>(bounded));
#elif INTERVAL_COMPILE_CASE == 2
  (void)hl::valid_intervals(hl::ungroup<hl::ModePath<0>>(bounded));
#elif INTERVAL_COMPILE_CASE == 3
  (void)hl::valid_intervals(hl::permute<hl::ModePath<0>, 1, 0>(bounded));
#elif INTERVAL_COMPILE_CASE == 4
  const specfem::testing::layout_transform_impl::RestrictedMapping mapping;
  (void)hl::valid_intervals(mapping);
#elif INTERVAL_COMPILE_CASE == 5
  const specfem::testing::layout_transform_impl::RestrictedMapping mapping;
  int data[12]{};
  const auto view = hl::make_view(data, 12, mapping);
  (void)hl::valid_intervals(hl::permute<hl::ModePath<>, 1, 0>(view));
#elif INTERVAL_COMPILE_CASE == 6
  (void)hl::valid_intervals(hl::subview(root, hl::all, hl::all));
#elif INTERVAL_COMPILE_CASE == 7
  (void)hl::valid_intervals(hl::tile(root, hl::all, 2));
#elif INTERVAL_COMPILE_CASE == 8
  const auto scalar = hl::make_layout(hl::make_tuple(), hl::make_tuple());
  (void)hl::valid_intervals(scalar);
#elif INTERVAL_COMPILE_CASE == 9
  const auto mapping = hli::derive_mapping<hli::ReorganizationKind>(
      root, root, specfem::testing::invalid_intervals_impl::IdentityStep{});
  (void)hl::valid_intervals(mapping);
#else
  (void)hl::valid_intervals(root);
  (void)hl::valid_intervals(bounded);
#endif
}
