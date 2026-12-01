// Runs one out-of-bounds transformed access in a kernel. Debug checks must
// abort it, so check_device_failure.cmake expects a nonzero exit and the
// diagnostic. Kept apart from the gtest binary so the abort cannot reach the
// test runner or test discovery.
#undef NDEBUG
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/transform.hpp"

namespace hl = specfem::experimental::layout;

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  {
    Kokkos::View<std::size_t *> result("invalid_result", 1);
    Kokkos::parallel_for(
        "invalid_transform", 1, KOKKOS_LAMBDA(int i) {
          const auto parent =
              hl::make_layout(hl::make_tuple(2, 3), hl::make_tuple(1, 2));
          const auto g = hl::group<hl::ModePath<>, 0, 2>(parent);
          result(i) = g.offset(hl::make_tuple(i + 6));
        });
    Kokkos::fence();
  }
  Kokkos::finalize();
  return 0;
}
