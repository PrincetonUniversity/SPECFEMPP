// Runs one out-of-bounds managed view access in a kernel. Debug checks must
// abort it, so check_device_failure.cmake expects a nonzero exit and the
// diagnostic. Kept apart from the gtest binary so the abort cannot reach the
// test runner or test discovery.
#undef NDEBUG
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/kokkos.hpp"

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  {
    const auto m = sd::make_domain_layout<32>(7);
    hl::ManagedView<int, decltype(m)> view("invalid_device_index", m);
    Kokkos::parallel_for(
        "invalid_managed_index", 1, KOKKOS_LAMBDA(int) { view(7) = 1; });
    Kokkos::fence();
  }
  Kokkos::finalize();
  return 0;
}
