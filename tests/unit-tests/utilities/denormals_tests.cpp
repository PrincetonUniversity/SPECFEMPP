#include "../SPECFEM_Environment.hpp"
#include "specfem/utilities.hpp"
#include <Kokkos_Core.hpp>
#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

#if defined(SPECFEM_ENABLE_DENORMAL_FLUSH) &&                                  \
    (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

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

// The guard tests change the denormal handling of the test thread; the fixture
// puts back what the Context had set so that the other tests are unaffected.
class UtilitiesDenormalGuard : public ::testing::Test {
protected:
  void SetUp() override {
    if (!specfem::utilities::denormal_flush_enabled) {
      GTEST_SKIP() << "Denormal flushing is not enabled in this build";
    }
    initial_ = specfem::utilities::get_denormal_mode();
  }

  void TearDown() override { specfem::utilities::set_denormal_mode(initial_); }

  /// FTZ/DAZ combinations: both off, the two mixed ones, both on
  static constexpr std::array<specfem::utilities::DenormalMode, 4> modes{
    { { false, false }, { true, false }, { false, true }, { true, true } }
  };

  specfem::utilities::DenormalMode initial_{};
};

namespace specfem::tests::denormals_impl {

// Holds a guard as a member and fails to construct, as Context would if its
// initialization threw after the flags were set.
struct ThrowingOwner {
  specfem::utilities::DenormalFlushGuard guard;

  ThrowingOwner() {
    EXPECT_TRUE(specfem::utilities::denormals_flushed());
    throw std::runtime_error("construction failed");
  }
};

} // namespace specfem::tests::denormals_impl

TEST_F(UtilitiesDenormalGuard, RestoresOnScopeExit) {
  for (const auto &mode : modes) {
    specfem::utilities::set_denormal_mode(mode);
    ASSERT_EQ(specfem::utilities::get_denormal_mode(), mode);
    {
      const specfem::utilities::DenormalFlushGuard guard;
      EXPECT_TRUE(specfem::utilities::denormals_flushed());
    }
    EXPECT_EQ(specfem::utilities::get_denormal_mode(), mode);
  }
}

TEST_F(UtilitiesDenormalGuard, RestoresOnExceptionUnwinding) {
  for (const auto &mode : modes) {
    specfem::utilities::set_denormal_mode(mode);
    try {
      const specfem::utilities::DenormalFlushGuard guard;
      EXPECT_TRUE(specfem::utilities::denormals_flushed());
      throw std::runtime_error("unwinding");
    } catch (const std::runtime_error &) {
    }
    EXPECT_EQ(specfem::utilities::get_denormal_mode(), mode);
  }
}

TEST_F(UtilitiesDenormalGuard, RestoresOnConstructorUnwinding) {
  for (const auto &mode : modes) {
    specfem::utilities::set_denormal_mode(mode);
    EXPECT_THROW(specfem::tests::denormals_impl::ThrowingOwner(),
                 std::runtime_error);
    EXPECT_EQ(specfem::utilities::get_denormal_mode(), mode);
  }
}

TEST_F(UtilitiesDenormalGuard, OtherThreadDoesNotRestore) {
  const specfem::utilities::DenormalMode main_mode{ true, false };
  const specfem::utilities::DenormalMode other_mode{ false, true };
  specfem::utilities::set_denormal_mode(main_mode);

  auto guard = std::make_unique<specfem::utilities::DenormalFlushGuard>();
  specfem::utilities::DenormalMode seen_on_other_thread{};
  std::thread other([&]() {
    specfem::utilities::set_denormal_mode(other_mode);
    guard.reset(); // destroyed away from the thread that created it
    seen_on_other_thread = specfem::utilities::get_denormal_mode();
  });
  other.join();

  // The destroying thread keeps its own setting, and the creating thread was
  // not restored because nothing ran on it.
  EXPECT_EQ(seen_on_other_thread, other_mode);
  EXPECT_TRUE(specfem::utilities::denormals_flushed());
}

#if defined(SPECFEM_ENABLE_DENORMAL_FLUSH) &&                                  \
    (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
TEST_F(UtilitiesDenormalGuard, TouchesOnlyDenormalBits) {
  // Everything in MXCSR except FTZ, DAZ and the sticky status flags.
  const unsigned int others =
      ~(_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK | _MM_EXCEPT_MASK);
  const unsigned int before = _mm_getcsr();
  // A non-default rounding mode, so that a reset to defaults would show.
  _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
  const unsigned int expected = _mm_getcsr() & others;
  {
    const specfem::utilities::DenormalFlushGuard guard;
    EXPECT_EQ(_mm_getcsr() & others, expected);
  }
  EXPECT_EQ(_mm_getcsr() & others, expected);
  _mm_setcsr(before);
}
#endif

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
