#pragma once

#include <exception>
#include <source_location>
#include <string>
#include <utility>

namespace specfem::program {

// TODO (LUCAS : CPP20 updated) : use source_location when moving to C++20

/**
 * @brief Terminate program with proper MPI cleanup
 *
 * Calls MPI_Abort if MPI is active, otherwise std::exit. Logs error using
 * Logger if context exists, otherwise prints to std::cerr.
 *
 * @param message Error message to display
 * @param error_code Exit code (default: 30)
 * @param line Source line number (default: -1)
 * @param file Source file name (default: "")
 */
[[noreturn]]
void abort(const std::string &message = "", int error_code = 30,
           const int line = -1, const char *file = "");

/**
 * @brief Call `f`, or end the run on every rank if it throws.
 *
 * Use this where an exception would leave other MPI ranks waiting in a
 * collective call, such as source and receiver setup.
 * specfem::program::execute catches exceptions and returns false, so a throw
 * on one rank never reaches the others.
 *
 * @tparam F Callable with no arguments
 * @param context Start of the abort message, followed by ": " and the
 * exception's `what()`
 * @param f Callable to run
 * @param location Call site reported with the abort message
 * @return Whatever `f` returns
 */
template <typename F>
decltype(auto) abort_on_exception(
    const std::string &context, F &&f,
    const std::source_location location = std::source_location::current()) {
  try {
    return std::forward<F>(f)();
  } catch (const std::exception &e) {
    specfem::program::abort(context + ": " + e.what(), 30,
                            static_cast<int>(location.line()),
                            location.file_name());
  }
}

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)
#define specfem_abort(msg, code)                                               \
  specfem::program::abort(msg, code, __LINE__, __FILE__)
} // namespace specfem::program
