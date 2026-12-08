#include "collapse_failures.hpp"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <string>

TEST(CollapseFailures, ManyFailuresReportOnce) {
  EXPECT_NONFATAL_FAILURE(
      {
        COLLAPSE_FAILURES("scope");
        for (int i = 0; i < 5; ++i)
          EXPECT_EQ(i, -1) << "i=" << i;
      },
      "5 failure(s)");
}

TEST(CollapseFailures, KeepsTheFirstFailure) {
  EXPECT_NONFATAL_FAILURE(
      {
        COLLAPSE_FAILURES("scope");
        for (int i = 0; i < 5; ++i)
          EXPECT_NEAR(i + 0.5, i, 1e-3) << "i=" << i;
      },
      "i=0");
}

TEST(CollapseFailures, PassingScopeReportsNothing) {
  COLLAPSE_FAILURES("scope");
  for (int i = 0; i < 100; ++i)
    EXPECT_NEAR(i * 0.5, i / 2.0, 1e-12);
}

TEST(CollapseFailures, FatalFailureStaysFatal) {
  static bool continued_after_assert = false;
  EXPECT_FATAL_FAILURE(
      {
        COLLAPSE_FAILURES("scope");
        for (int i = 0; i < 3; ++i)
          ASSERT_LT(i, 1) << "i=" << i;
        continued_after_assert = true;
      },
      "1 failure(s)");
  EXPECT_FALSE(continued_after_assert);
}

TEST(CollapseFailures, NestedScopeCollapsesIntoOuter) {
  EXPECT_NONFATAL_FAILURE(
      {
        COLLAPSE_FAILURES("outer");
        for (int j = 0; j < 2; ++j) {
          COLLAPSE_FAILURES("inner");
          for (int i = 0; i < 3; ++i)
            EXPECT_EQ(i, -1);
        }
      },
      "2 failure(s)");
}

TEST(CollapseFailures, TraceAppearsOnce) {
  ::testing::TestPartResultArray results;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &results);
    COLLAPSE_FAILURES("unique-trace-label");
    for (int i = 0; i < 3; ++i)
      EXPECT_EQ(i, -1);
  }
  ASSERT_EQ(results.size(), 1);
  const std::string message = results.GetTestPartResult(0).message();
  const auto first = message.find("unique-trace-label");
  ASSERT_NE(first, std::string::npos);
  EXPECT_EQ(message.find("unique-trace-label", first + 1), std::string::npos)
      << message;
}

TEST(CollapseFailures, SkipPassesThrough) {
  ::testing::TestPartResultArray results;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &results);
    [] {
      COLLAPSE_FAILURES("scope");
      GTEST_SKIP() << "skipped inside the scope";
    }();
  }
  ASSERT_EQ(results.size(), 1);
  EXPECT_TRUE(results.GetTestPartResult(0).skipped());
}

TEST(CollapseFailures, AnyAssertionKind) {
  EXPECT_NONFATAL_FAILURE(
      {
        COLLAPSE_FAILURES("scope");
        for (int i = 0; i < 2; ++i) {
          EXPECT_TRUE(i < 0);
          EXPECT_STREQ("a", "b");
          ADD_FAILURE() << "manual";
        }
      },
      "6 failure(s)");
}
