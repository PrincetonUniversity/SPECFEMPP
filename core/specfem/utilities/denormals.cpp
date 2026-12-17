#include "specfem/utilities/denormals.hpp"

#if defined(SPECFEM_ENABLE_DENORMAL_FLUSH) &&                                  \
    (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
#include <pmmintrin.h>
#include <xmmintrin.h>

bool specfem::utilities::flush_denormals() {
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  return true;
}

bool specfem::utilities::denormals_flushed() {
  return _MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_ON &&
         _MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_ON;
}

#else

bool specfem::utilities::flush_denormals() { return false; }

bool specfem::utilities::denormals_flushed() { return false; }

#endif
