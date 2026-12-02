#pragma once

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace specfem_test {

/**
 * @brief Collapses every gtest failure raised in the enclosing scope into one.
 *
 * Use through COLLAPSE_FAILURES(message), which behaves like
 * SCOPED_TRACE(message). Assertions inside the scope are ordinary EXPECT_* /
 * ASSERT_* calls; on scope exit the first failure is re-reported (same file,
 * line and type) with the total count. Results that are not failures, such as
 * GTEST_SKIP(), are passed through unchanged.
 */
class CollapseFailures {
public:
  template <typename Message>
  CollapseFailures(const char *file, const int line, const Message &message)
      : file_(file), line_(line),
        interceptor_(std::make_unique<Interceptor>(*this)) {
    trace_.emplace(file, line, message);
  }

  ~CollapseFailures() {
    // Pop the trace (already inside the kept message) and restore the
    // previous reporter before reporting the summary.
    trace_.reset();
    interceptor_.reset();
    for (const auto &result : passed_through_) {
      GTEST_MESSAGE_AT_(result.file_name(), result.line_number(),
                        result.message(), result.type());
    }
    if (!first_) {
      return;
    }
    const std::string message =
        std::to_string(number_of_failures_) +
        " failure(s) collapsed by COLLAPSE_FAILURES at " + file_ + ":" +
        std::to_string(line_) + "; first:\n" + first_->message();
    GTEST_MESSAGE_AT_(first_->file_name(), first_->line_number(),
                      message.c_str(), first_->type());
  }

  CollapseFailures(const CollapseFailures &) = delete;
  CollapseFailures &operator=(const CollapseFailures &) = delete;

private:
  class Interceptor : public ::testing::ScopedFakeTestPartResultReporter {
  public:
    explicit Interceptor(CollapseFailures &owner)
        : ::testing::ScopedFakeTestPartResultReporter(
              INTERCEPT_ONLY_CURRENT_THREAD, nullptr),
          owner_(owner) {}

    void
    ReportTestPartResult(const ::testing::TestPartResult &result) override {
      if (!result.failed()) {
        owner_.passed_through_.push_back(result);
        return;
      }
      if (owner_.number_of_failures_++ == 0) {
        owner_.first_.emplace(result);
      }
    }

  private:
    CollapseFailures &owner_;
  };

  const char *file_;
  int line_;
  std::size_t number_of_failures_ = 0;
  std::optional<::testing::TestPartResult> first_;
  std::vector<::testing::TestPartResult> passed_through_;
  std::unique_ptr<Interceptor> interceptor_;
  std::optional<::testing::ScopedTrace> trace_;
};

} // namespace specfem_test

#define COLLAPSE_FAILURES(message)                                             \
  const ::specfem_test::CollapseFailures GTEST_CONCAT_TOKEN_(                  \
      specfem_collapse_failures_, __LINE__)(__FILE__, __LINE__, (message))
