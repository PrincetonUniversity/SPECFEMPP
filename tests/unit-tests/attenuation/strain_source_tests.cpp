#include "specfem/attenuation/strain_source.hpp"
#include <gtest/gtest.h>

#if defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_STORED)
static_assert(specfem::attenuation::strain_source ==
              specfem::attenuation::StrainSource::stored);
#elif defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_VELOCITY_GRADIENT)
static_assert(specfem::attenuation::strain_source ==
              specfem::attenuation::StrainSource::velocity_gradient);
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) ||             \
    defined(KOKKOS_ENABLE_SYCL)
static_assert(specfem::attenuation::strain_source ==
              specfem::attenuation::StrainSource::velocity_gradient);
#else
static_assert(specfem::attenuation::strain_source ==
              specfem::attenuation::StrainSource::stored);
#endif

TEST(Attenuation_StrainSource, SelectedAtCompileTime) {
  EXPECT_TRUE(specfem::attenuation::strain_source ==
                  specfem::attenuation::StrainSource::stored ||
              specfem::attenuation::strain_source ==
                  specfem::attenuation::StrainSource::velocity_gradient);
}
