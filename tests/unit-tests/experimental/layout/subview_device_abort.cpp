// Runs one out-of-bounds subview access in a kernel. Debug checks must abort
// it, so check_device_failure.cmake expects a nonzero exit and the diagnostic.
// Kept apart from the gtest binary so the abort cannot reach the test runner
// or test discovery.
#undef NDEBUG
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/subview.hpp"

namespace hl = specfem::experimental::layout;

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  {
    Kokkos::View<std::size_t *> result("invalid_result", 1);
    Kokkos::parallel_for(
        "invalid_subview", 1, KOKKOS_LAMBDA(int i) {
          const auto parent =
              hl::make_layout(hl::make_tuple(hl::make_tuple(4, 3), 2),
                              hl::make_tuple(hl::make_tuple(1, 10), 5));
          // Scalar 6 lies in the rounded envelope (8) but not in [0, 6).
          const auto s = hl::subview(parent, hl::range(4, 10), hl::all);
          result(i) = s.offset(hl::make_tuple(i + 6, 0));
        });
    Kokkos::fence();
  }
  Kokkos::finalize();
  return 0;
}
