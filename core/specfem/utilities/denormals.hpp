#pragma once

#include <thread>

namespace specfem {
namespace utilities {

/**
 * @brief Whether this build flushes denormal floats to zero.
 *
 * True when SPECFEM++ was configured with `SPECFEM_ENABLE_DENORMAL_FLUSH=ON`
 * (the default) and the host is x86 with SSE2. False otherwise, in which case
 * flush_denormals() does nothing.
 */
#if defined(SPECFEM_ENABLE_DENORMAL_FLUSH) &&                                  \
    (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
inline constexpr bool denormal_flush_enabled = true;
#else
inline constexpr bool denormal_flush_enabled = false;
#endif

/**
 * @brief Flush denormal floats to zero on the calling thread.
 *
 * Sets flush-to-zero (FTZ: denormal results become zero) and
 * denormals-are-zero (DAZ: denormal operands are read as zero) in the MXCSR
 * register. Operations on denormals are handled in microcode on x86 and cost
 * 100+ cycles each, which slows the time loop wherever the wavefield is still
 * close to zero.
 *
 * MXCSR is per-thread state: the setting applies to the calling thread and to
 * threads it creates afterwards on platforms where new threads inherit the
 * floating-point environment (Linux).
 *
 * @return true if FTZ and DAZ were set, false if denormal flushing is not
 * enabled in this build (see denormal_flush_enabled)
 */
bool flush_denormals();

/**
 * @brief Check whether the calling thread flushes denormal floats to zero.
 *
 * @return true if both FTZ and DAZ are set on the calling thread, false if
 * either is unset or denormal flushing is not enabled in this build
 */
bool denormals_flushed();

/**
 * @brief Denormal handling of a thread: the FTZ and DAZ bits of MXCSR.
 */
struct DenormalMode {
  bool flush_to_zero = false;      ///< FTZ: denormal results become zero
  bool denormals_are_zero = false; ///< DAZ: denormal operands read as zero

  bool operator==(const DenormalMode &) const = default;
};

/**
 * @brief Read the denormal handling of the calling thread.
 *
 * @return the FTZ and DAZ settings of the calling thread; both false if
 * denormal flushing is not enabled in this build (see denormal_flush_enabled)
 */
DenormalMode get_denormal_mode();

/**
 * @brief Set the denormal handling of the calling thread.
 *
 * Changes only the FTZ and DAZ bits of MXCSR; rounding mode, exception masks
 * and status flags are left as they are. Does nothing if denormal flushing is
 * not enabled in this build (see denormal_flush_enabled).
 *
 * @param mode FTZ and DAZ settings to apply
 */
void set_denormal_mode(const DenormalMode &mode);

/**
 * @brief Flushes denormals on the constructing thread for its lifetime.
 *
 * The constructor saves the FTZ and DAZ settings of the calling thread and
 * then calls flush_denormals(). The destructor puts the saved settings back,
 * and only those two bits, so code that runs on the thread afterwards sees
 * the denormal handling it had before. As with any RAII guard this also
 * happens during stack unwinding, and when the guard is a member of an object
 * whose constructor throws.
 *
 * MXCSR is per-thread state, so the settings can only be restored from the
 * thread that constructed the guard. A guard destroyed on another thread
 * restores nothing. Threads created while the guard is alive keep the
 * settings they inherited.
 */
class DenormalFlushGuard {
public:
  DenormalFlushGuard();
  ~DenormalFlushGuard();

  DenormalFlushGuard(const DenormalFlushGuard &) = delete;
  DenormalFlushGuard &operator=(const DenormalFlushGuard &) = delete;
  DenormalFlushGuard(DenormalFlushGuard &&) = delete;
  DenormalFlushGuard &operator=(DenormalFlushGuard &&) = delete;

private:
  DenormalMode saved_{};     ///< Settings found on construction
  std::thread::id thread_{}; ///< Thread the settings belong to
};

} // namespace utilities
} // namespace specfem
