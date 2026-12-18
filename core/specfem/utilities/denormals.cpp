#include "specfem/utilities/denormals.hpp"
#include <thread>

#if defined(SPECFEM_ENABLE_DENORMAL_FLUSH) &&                                  \
    (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
#include <pmmintrin.h>
#include <xmmintrin.h>

specfem::utilities::DenormalMode specfem::utilities::get_denormal_mode() {
  specfem::utilities::DenormalMode mode;
  mode.flush_to_zero = _MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_ON;
  mode.denormals_are_zero =
      _MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_ON;
  return mode;
}

void specfem::utilities::set_denormal_mode(
    const specfem::utilities::DenormalMode &mode) {
  // Each macro rewrites only its own bit of MXCSR.
  _MM_SET_FLUSH_ZERO_MODE(mode.flush_to_zero ? _MM_FLUSH_ZERO_ON
                                             : _MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(mode.denormals_are_zero ? _MM_DENORMALS_ZERO_ON
                                                      : _MM_DENORMALS_ZERO_OFF);
}

#else

specfem::utilities::DenormalMode specfem::utilities::get_denormal_mode() {
  return {};
}

void specfem::utilities::set_denormal_mode(
    const specfem::utilities::DenormalMode &) {}

#endif

bool specfem::utilities::flush_denormals() {
  if (!specfem::utilities::denormal_flush_enabled) {
    return false;
  }
  specfem::utilities::set_denormal_mode({ true, true });
  return true;
}

bool specfem::utilities::denormals_flushed() {
  const specfem::utilities::DenormalMode mode =
      specfem::utilities::get_denormal_mode();
  return mode.flush_to_zero && mode.denormals_are_zero;
}

specfem::utilities::DenormalFlushGuard::DenormalFlushGuard()
    : saved_(specfem::utilities::get_denormal_mode()),
      thread_(std::this_thread::get_id()) {
  specfem::utilities::flush_denormals();
}

specfem::utilities::DenormalFlushGuard::~DenormalFlushGuard() {
  // MXCSR is per thread: from any other thread the saved bits cannot reach
  // the thread they were read on, and must not be written to this one.
  if (std::this_thread::get_id() == thread_) {
    specfem::utilities::set_denormal_mode(saved_);
  }
}
