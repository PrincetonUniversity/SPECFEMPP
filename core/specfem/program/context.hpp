#pragma once

#include "specfem/enums.hpp"
#include "specfem/periodic_tasks/periodic_task.hpp"
#include <Kokkos_Core.hpp>
#include <memory>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace specfem::program::context_impl {

/**
 * @brief Flushes denormal floats to zero on the constructing thread
 *
 * Calls specfem::utilities::flush_denormals() on construction. Context holds
 * one as its first member so that the flush happens before Kokkos creates its
 * host threads, which then inherit the setting where the platform passes the
 * floating-point environment on to new threads.
 */
struct DenormalFlush {
  DenormalFlush();
};

/**
 * @brief Flush denormal floats to zero on every Kokkos host thread
 *
 * Covers platforms where the threads Kokkos created did not inherit the
 * setting from the thread that initialized it. Requires Kokkos to be
 * initialized.
 */
void flush_denormals_on_host_threads();

} // namespace specfem::program::context_impl

namespace specfem::program {

/**
 * @brief RAII-based context managing Kokkos and MPI lifecycle
 *
 * This class provides RAII-based management of Kokkos and MPI initialization
 * and proper resource cleanup. On x86 hosts it also flushes denormal floats to
 * zero on all host threads, unless SPECFEM++ was configured with
 * `SPECFEM_ENABLE_DENORMAL_FLUSH=OFF`.
 *
 * Usage:
 * @code
 * int main(int argc, char* argv[]) {
 *     specfem::program::Context context(argc, argv);
 *     // Kokkos & MPI automatically initialized
 *     // ... use context ...
 *     // Automatic cleanup on scope exit
 * }
 * @endcode
 *
 */
class Context {
public:
  /**
   * @brief Initialize context from command line arguments
   * @param argc Argument count
   * @param argv Argument vector
   */
  Context(int argc, char *argv[]);

  /**
   * @brief Initialize context with subset of MPI processes
   * @param argc Argument count
   * @param argv Argument vector
   * @param nprocs Number of processes to use (creates subset communicator)
   */
  Context(int argc, char *argv[], int nprocs);

  /**
   * @brief Initialize context from argument vector
   * @param args Vector of arguments
   */
  explicit Context(const std::vector<std::string> &args);

  /**
   * @brief Finalize Kokkos and MPI
   */
  ~Context();

  /**
   * @name Deleted copy/move constructors and assignment operators
   *
   * Context manages global resources (Kokkos and MPI) with RAII semantics.
   * Copying or moving would violate single-ownership and could lead to
   * double-finalization or resource corruption.
   *
   * @{
   */
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;
  Context(Context &&) = delete;
  Context &operator=(Context &&) = delete;
  /** @} */

private:
  /**
   * @brief Convert string vector to argc/argv format
   * @param args Vector of string arguments
   * @param argc Output argument count
   * @param argv Output argument vector (dynamically allocated)
   */
  static void setup_argc_argv(const std::vector<std::string> &args, int &argc,
                              char **&argv);

  /**
   * @brief Clean up dynamically allocated argc/argv
   * @param argc Argument count
   * @param argv Argument vector to deallocate
   */
  static void cleanup_argc_argv(int argc, char **argv);

  /// Flushes denormals before Kokkos starts; must stay ahead of kokkos_guard_
  specfem::program::context_impl::DenormalFlush denormal_flush_;
  std::unique_ptr<Kokkos::ScopeGuard> kokkos_guard_; ///< Scope Guard for Kokkos
                                                     ///< lifecycle management
};

} // namespace specfem::program
