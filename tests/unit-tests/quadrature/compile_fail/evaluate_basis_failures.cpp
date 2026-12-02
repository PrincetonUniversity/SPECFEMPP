// Compile-failure cases for specfem::quadrature::evaluate_basis. Each case is
// compiled by tests/unit-tests/quadrature/compile_fail/evaluate_basis.cmake.
// VALID must compile; every other case must fail with its static_assert.

#include "specfem/quadrature/basis.hpp"
#include <Kokkos_Core.hpp>

#if defined(CASE_DEVICE_ONLY)
// A memory space the host cannot access. It exists in every Kokkos build, so
// the check runs without a GPU backend.
struct MockDeviceSpace {
  using memory_space = MockDeviceSpace;
  using execution_space = Kokkos::DefaultHostExecutionSpace;
  using device_type = Kokkos::Device<execution_space, memory_space>;
  using size_type = std::size_t;
  static constexpr const char *name() { return "MockDeviceSpace"; }
};
#endif

void evaluate_basis_compile_case() {
#if defined(CASE_VALID)
  const Kokkos::View<const double *, Kokkos::HostSpace> nodes;
  (void)specfem::quadrature::evaluate_basis(nodes, 0.0);
#elif defined(CASE_DEVICE_ONLY)
  const Kokkos::View<const double *, MockDeviceSpace> nodes;
  (void)specfem::quadrature::evaluate_basis(nodes, 0.0);
#elif defined(CASE_INT_VALUE)
  const Kokkos::View<const int *, Kokkos::HostSpace> nodes;
  (void)specfem::quadrature::evaluate_basis(nodes, 0);
#else
#error "Define one CASE_* macro"
#endif
}
