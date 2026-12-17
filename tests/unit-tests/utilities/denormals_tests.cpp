#include "../SPECFEM_Environment.hpp"
#include "specfem/utilities.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>
#include <limits>

// The SPECFEMEnvironment builds a specfem::program::Context, which is what
// flushes denormals; none of the tests below call flush_denormals() before
// checking the state.

TEST(UtilitiesDenormals, MainThreadState) {
  EXPECT_EQ(specfem::utilities::denormals_flushed(),
            specfem::utilities::denormal_flush_enabled);
}

TEST(UtilitiesDenormals, HostThreadsState) {
  using HostSpace = Kokkos::DefaultHostExecutionSpace;
  // Many more iterations than threads, so that every thread takes part.
  const int n = 1024 * HostSpace().concurrency();
  int flushed = 0;
  Kokkos::parallel_reduce(
      "specfem::tests::denormals_flushed", Kokkos::RangePolicy<HostSpace>(0, n),
      [](const int, int &count) {
        count += specfem::utilities::denormals_flushed() ? 1 : 0;
      },
      flushed);
  EXPECT_EQ(flushed, specfem::utilities::denormal_flush_enabled ? n : 0);
}

TEST(UtilitiesDenormals, Arithmetic) {
  // volatile keeps the compiler from folding the division at compile time.
  volatile float smallest_normal = std::numeric_limits<float>::min();
  volatile float half = smallest_normal / 2.0f;
  if (specfem::utilities::denormal_flush_enabled) {
    EXPECT_EQ(half, 0.0f);
  } else {
    EXPECT_GT(half, 0.0f);
  }
}

TEST(UtilitiesDenormals, FlushReturnValue) {
  EXPECT_EQ(specfem::utilities::flush_denormals(),
            specfem::utilities::denormal_flush_enabled);
  EXPECT_EQ(specfem::utilities::denormals_flushed(),
            specfem::utilities::denormal_flush_enabled);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
