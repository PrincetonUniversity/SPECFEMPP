// Runs one out-of-bounds tile access in a kernel. Debug checks must abort it,
// so check_device_failure.cmake expects a nonzero exit and the diagnostic.
// Kept apart from the gtest binary so the abort cannot reach the test runner
// or test discovery.
#undef NDEBUG
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/tile.hpp"

namespace hl = specfem::experimental::layout;

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  {
    Kokkos::View<std::size_t *> result("invalid_tile", 1);
    Kokkos::parallel_for(
        "invalid_tile", 1, KOKKOS_LAMBDA(int i) {
          const auto m = hl::make_layout(hl::make_tuple(7), hl::make_tuple(1));
          result(i) = hl::tile(m, 4).offset(hl::make_tuple(7));
        });
    Kokkos::fence();
  }
  Kokkos::finalize();
  return 0;
}
