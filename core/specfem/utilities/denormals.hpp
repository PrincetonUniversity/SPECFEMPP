#pragma once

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

} // namespace utilities
} // namespace specfem
