#pragma once

#include "specfem/assembly/attenuation/load_on_device.hpp"
#include "specfem/assembly/attenuation/store_on_device.hpp"
#include "specfem/constants.hpp"
#include "specfem/element.hpp"
#include "specfem/point/attenuation.hpp"
#include "specfem/point/field_derivatives.hpp"
#include "specfem/point/stress.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem {
namespace medium_physics {

// ---------------------------------------------------------------------------
// SFINAE helper shared by all three impl functions
// ---------------------------------------------------------------------------

template <typename Tags>
using enable_if_dim2_psv_att = std::enable_if_t<
    Tags::dimension_tag == specfem::element::dimension_tag::dim2 &&
        Tags::medium_tag == specfem::element::medium_tag::elastic_psv &&
        Tags::attenuation_tag ==
            specfem::element::attenuation_tag::constant_isotropic,
    int>;

// ---------------------------------------------------------------------------
// impl_add_relaxation_to_stress
// ---------------------------------------------------------------------------

/**
 * @brief Add SLS memory variable contributions to the elastic stress tensor
 *        for 2D elastic P-SV isotropic media with constant-Q attenuation.
 *
 * Follows SPECFEM3D convention (subtraction from stress):
 *   sigma_xx -= sum_j(R_xx[j]) + sum_j(R_kappa[j])
 *   sigma_zz += sum_j(R_xx[j]) - sum_j(R_kappa[j])   (Rzz = -Rxx, traceless)
 *   sigma_xz -= sum_j(R_xz[j])
 *
 * @tparam Tags Element tags (dim2, elastic_psv, isotropic, constant_isotropic)
 * @param point_attenuation Per-point attenuation state (memory variables)
 * @param point_stress      Stress tensor to be modified in-place
 */
template <typename Tags, enable_if_dim2_psv_att<Tags> = 0>
KOKKOS_INLINE_FUNCTION void impl_add_relaxation_to_stress(
    const specfem::point::attenuation<
        specfem::element::dimension_tag::dim2,
        specfem::element::medium_tag::elastic_psv,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    specfem::point::stress<Tags> &point_stress) {

  using datatype =
      typename specfem::datatype::simd<type_real, Tags::using_simd>::datatype;

  constexpr int N = specfem::constants::N_SLS;

  datatype R_xx_sum{ 0 };
  datatype R_xz_sum{ 0 };
  datatype R_kappa_sum{ 0 };

  for (int j = 0; j < N; ++j) {
    R_xx_sum += point_attenuation.Rxx(j);
    R_xz_sum += point_attenuation.Rxz(j);
    R_kappa_sum += point_attenuation.Rkappa(j);
  }

  // T layout: T(0,0)=sigma_xx, T(0,1)=sigma_xz, T(1,0)=sigma_xz,
  // T(1,1)=sigma_zz sigma_xx -= R_xx + R_kappa
  point_stress.T(0, 0) -= R_xx_sum + R_kappa_sum;
  // sigma_zz += R_xx - R_kappa   (Rzz = -Rxx for traceless deviatoric)
  point_stress.T(1, 1) += R_xx_sum - R_kappa_sum;
  // sigma_xz -= R_xz
  point_stress.T(0, 1) -= R_xz_sum;
  point_stress.T(1, 0) -= R_xz_sum;
}

// ---------------------------------------------------------------------------
// impl_assign_strain
// ---------------------------------------------------------------------------

/**
 * @brief Store the symmetrised strain of a displacement gradient in the
 *        strain slots of the point attenuation state.
 *
 * Stores \f$ \epsilon_{xx}, \epsilon_{zz} \f$ and
 * \f$ \epsilon_{xz} = \tfrac{1}{2}(\partial_z u_x + \partial_x u_z) \f$.
 *
 * @tparam Tags Element tags (dim2, elastic_psv, isotropic, constant_isotropic)
 * @param point_attenuation Attenuation state; only epsilon_* is written
 * @param displacement_gradient Gradient whose strain is stored
 */
template <typename Tags, enable_if_dim2_psv_att<Tags> = 0>
KOKKOS_INLINE_FUNCTION void impl_assign_strain(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim2,
        specfem::element::medium_tag::elastic_psv,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    const specfem::point::field_derivatives<Tags> &displacement_gradient) {
  point_attenuation.epsilon_xx = displacement_gradient.du(0, 0);
  point_attenuation.epsilon_zz = displacement_gradient.du(1, 1);
  point_attenuation.epsilon_xz =
      static_cast<type_real>(0.5) *
      (displacement_gradient.du(0, 1) + displacement_gradient.du(1, 0));
}

// ---------------------------------------------------------------------------
// impl_integrate_memory_variables
// ---------------------------------------------------------------------------

/**
 * @brief Advance the SLS memory variables to the current step for 2D elastic
 *        P-SV isotropic media.
 *
 * Implements Savage et al. (2010) BSSA eqs. 8-11:
 * \f[ R_k[j] = \alpha[j] R_{k-1}[j]
 *     + \mathrm{rate}[j] (\beta[j] S_{k-1} + \gamma[j] S_k) \f]
 * with \f$ S_k = \epsilon(u_k) \f$ the strain of the displacement gradient.
 * The previous strain \f$ S_{k-1} \f$ comes from the gradient pack type:
 * - without a velocity gradient it is read from point_attenuation.epsilon_*;
 * - with a velocity gradient it is
 *   \f$ \epsilon(u_k - \Delta t\, v) = S_k - \Delta t\, \epsilon(v) \f$,
 *   where \f$ v \f$ satisfies \f$ u_k = u_{k-1} + \Delta t\, v \f$, and the
 *   stored strain is not read.
 *
 * In both cases \f$ S_k \f$ is written to point_attenuation.epsilon_*.
 *
 * @tparam Tags Element tags (dim2, elastic_psv, isotropic, constant_isotropic)
 * @tparam GradientPackType specfem::point::GradientPack; `has_dv` selects the
 *         previous-strain source
 * @param point_attenuation Attenuation state; R and epsilon updated in-place
 * @param gradient_pack Displacement gradient and, if present, the velocity
 *        gradient
 * @param deltat Time step size
 */
template <typename Tags, typename GradientPackType,
          enable_if_dim2_psv_att<Tags> = 0>
KOKKOS_INLINE_FUNCTION void impl_integrate_memory_variables(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim2,
        specfem::element::medium_tag::elastic_psv,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    const GradientPackType &gradient_pack, const type_real deltat) {

  using datatype =
      typename specfem::datatype::simd<type_real, Tags::using_simd>::datatype;

  constexpr int N = specfem::constants::N_SLS;
  constexpr type_real one_third =
      static_cast<type_real>(1) / static_cast<type_real>(3);

  const auto displacement_gradient = gradient_pack.template get_du<Tags>();

  // The strain slots hold S_{k-1}: as stored, or rebuilt as eps(u_k - dt v)
  if constexpr (GradientPackType::has_dv) {
    impl_assign_strain<Tags>(point_attenuation,
                             displacement_gradient +
                                 (-deltat) *
                                     gradient_pack.template get_dv<Tags>());
  }
  const datatype epsilon_xx_previous = point_attenuation.epsilon_xx;
  const datatype epsilon_zz_previous = point_attenuation.epsilon_zz;
  const datatype epsilon_xz_previous = point_attenuation.epsilon_xz;

  impl_assign_strain<Tags>(point_attenuation, displacement_gradient);
  const datatype epsilon_xx_current = point_attenuation.epsilon_xx;
  const datatype epsilon_zz_current = point_attenuation.epsilon_zz;
  const datatype epsilon_xz_current = point_attenuation.epsilon_xz;

  const datatype trace_previous = epsilon_xx_previous + epsilon_zz_previous;
  const datatype trace_current = epsilon_xx_current + epsilon_zz_current;

  // Plane strain: the deviator subtracts trace/3, as in 3D
  const datatype epsilondev_xx_previous =
      epsilon_xx_previous - one_third * trace_previous;
  const datatype epsilondev_xx_current =
      epsilon_xx_current - one_third * trace_current;

  for (int j = 0; j < N; ++j) {
    const datatype alpha = point_attenuation.alpha_rk(j);
    const datatype beta = point_attenuation.beta_rk(j);
    const datatype gamma = point_attenuation.gamma_rk(j);
    const datatype mu_rate = point_attenuation.mu_relaxation_rate(j);
    const datatype kappa_rate = point_attenuation.kappa_relaxation_rate(j);

    point_attenuation.Rxx(j) = alpha * point_attenuation.Rxx(j) +
                               mu_rate * (beta * epsilondev_xx_previous +
                                          gamma * epsilondev_xx_current);

    point_attenuation.Rxz(j) =
        alpha * point_attenuation.Rxz(j) +
        mu_rate * (beta * epsilon_xz_previous + gamma * epsilon_xz_current);

    point_attenuation.Rkappa(j) =
        alpha * point_attenuation.Rkappa(j) +
        kappa_rate * (beta * trace_previous + gamma * trace_current);
  }
}

// ---------------------------------------------------------------------------
// impl_apply_attenuation
// ---------------------------------------------------------------------------

/**
 * @brief Advance the memory variables of one GLL point, then subtract the
 *        updated memory variables from its elastic stress.
 *
 * \f$ \sigma_k = \sigma^{\mathrm{elastic}}(S_k) - \sum_j R_k[j] \f$
 *
 * @tparam Tags Element tags (dim2, elastic_psv, isotropic, constant_isotropic)
 * @tparam GradientPackType specfem::point::GradientPack; `has_dv` selects the
 *         previous-strain source
 * @param point_attenuation Attenuation state; R and epsilon updated in-place
 * @param point_stress Elastic stress at the current step (modified in-place)
 * @param gradient_pack Displacement gradient and, if present, the velocity
 *        gradient
 * @param deltat Time step size
 */
template <typename Tags, typename GradientPackType,
          enable_if_dim2_psv_att<Tags> = 0>
KOKKOS_INLINE_FUNCTION void impl_apply_attenuation(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim2,
        specfem::element::medium_tag::elastic_psv,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    specfem::point::stress<Tags> &point_stress,
    const GradientPackType &gradient_pack, const type_real deltat) {
  impl_integrate_memory_variables<Tags>(point_attenuation, gradient_pack,
                                        deltat);
  impl_add_relaxation_to_stress<Tags>(point_attenuation, point_stress);
}

// ---------------------------------------------------------------------------
// impl_compute_attenuation
// ---------------------------------------------------------------------------

/**
 * @brief Full attenuation update for a single GLL point: load state, advance
 *        the memory variables, subtract them from the stress, and write back.
 *
 * The stress uses the memory variables of the current step:
 * \f$ \sigma_k = \sigma^{\mathrm{elastic}}(S_k) - \sum_j R_k[j] \f$.
 *
 * @tparam Tags          Element tags (dim2, elastic_psv, isotropic,
 *                       constant_isotropic)
 * @tparam IndexType     Point index type
 * @tparam GradientPackType  stiffness_gradient_pack type; `has_dv` selects
 *                           the previous-strain source
 * @tparam AttenuationContainer        Assembly attenuation container
 *
 * @param index                  GLL point index
 * @param point_stress           Elastic stress (modified in-place)
 * @param grad_pack              Gradient pack (du, and dv if present)
 * @param attenuation            Assembly attenuation container
 */
template <typename Tags, typename IndexType, typename GradientPackType,
          typename AttenuationContainer, enable_if_dim2_psv_att<Tags> = 0>
KOKKOS_INLINE_FUNCTION void
impl_compute_attenuation(const IndexType &index,
                         specfem::point::stress<Tags> &point_stress,
                         const GradientPackType &grad_pack,
                         const AttenuationContainer &attenuation) {

  using PointAttenuationType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>;

  PointAttenuationType point_attenuation;
  specfem::assembly::load_on_device(index, attenuation, point_attenuation);

  impl_apply_attenuation<Tags>(point_attenuation, point_stress, grad_pack,
                               attenuation.deltat);

  specfem::assembly::store_on_device(index, attenuation, point_attenuation);
}

} // namespace medium_physics
} // namespace specfem
