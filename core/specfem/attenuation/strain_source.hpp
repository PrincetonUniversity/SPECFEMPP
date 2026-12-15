#pragma once

#include <Kokkos_Macros.hpp>

namespace specfem {
namespace attenuation {

/**
 * @brief Source of the previous-step strain \f$ S_{k-1} \f$ used to advance the
 * memory variables of the standard linear solid (SLS) model.
 */
enum class StrainSource {
  /// Read \f$ S_{k-1} \f$ from per-GLL-point strain views stored in the
  /// attenuation container. One gradient evaluation per step, more memory.
  stored,
  /// Reconstruct \f$ S_{k-1} = S_k - \Delta t \, \epsilon(v_{k-1/2}) \f$ from a
  /// second gradient evaluation of the velocity. No strain storage.
  velocity_gradient
};

/**
 * @brief Strain source selected at compile time.
 *
 * Defaults to StrainSource::velocity_gradient on GPU backends (CUDA, HIP,
 * SYCL; the same test that disables SIMD in the stiffness kernels) and to
 * StrainSource::stored otherwise. Defining
 * `SPECFEM_ATTENUATION_STRAIN_SOURCE_STORED` or
 * `SPECFEM_ATTENUATION_STRAIN_SOURCE_VELOCITY_GRADIENT` (CMake option
 * `SPECFEM_ATTENUATION_STRAIN_SOURCE`) overrides the default; the override
 * exists for testing one backend's code path on the other.
 */
#if defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_STORED) &&                       \
    defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_VELOCITY_GRADIENT)
#error "Define at most one SPECFEM_ATTENUATION_STRAIN_SOURCE_* macro"
#elif defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_STORED)
inline constexpr StrainSource strain_source = StrainSource::stored;
#elif defined(SPECFEM_ATTENUATION_STRAIN_SOURCE_VELOCITY_GRADIENT)
inline constexpr StrainSource strain_source = StrainSource::velocity_gradient;
#elif defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) ||             \
    defined(KOKKOS_ENABLE_SYCL)
inline constexpr StrainSource strain_source = StrainSource::velocity_gradient;
#else
inline constexpr StrainSource strain_source = StrainSource::stored;
#endif

/**
 * @brief True when the attenuation containers allocate, sync and snapshot the
 * per-GLL-point strain views.
 *
 * This is the single switch for strain storage; with
 * StrainSource::velocity_gradient the strain views stay unallocated.
 */
inline constexpr bool stores_strain = (strain_source == StrainSource::stored);

} // namespace attenuation
} // namespace specfem
