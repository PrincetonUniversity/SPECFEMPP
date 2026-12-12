// Exports a view whose nested mode extent does not fit CuTe's int coordinates,
// although each leaf does, inside a kernel. Debug checks must abort it, so
// check_device_failure.cmake expects a nonzero exit and the diagnostic. Kept
// apart from the gtest binary so the abort cannot reach the test runner or test
// discovery.
#undef NDEBUG
#include "specfem/experimental/layout/cute.hpp"

#include <cstddef>

namespace hl = specfem::experimental::layout;

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  {
    Kokkos::View<int *> result("invalid_cute", 1);
    Kokkos::parallel_for(
        "invalid_cute", 1, KOKKOS_LAMBDA(int i) {
          constexpr std::size_t side = std::size_t{ 1 } << 16;
          const auto mapping = hl::make_layout(
              hl::make_tuple(hl::make_tuple(side, side)),
              hl::make_tuple(hl::make_tuple(std::size_t{ 1 }, side)));
          const auto view = hl::make_view(result.data(), side * side, mapping);
          result(i) = cute::size(view.to_cute().tensor);
        });
    Kokkos::fence();
  }
  Kokkos::finalize();
  return 0;
}
