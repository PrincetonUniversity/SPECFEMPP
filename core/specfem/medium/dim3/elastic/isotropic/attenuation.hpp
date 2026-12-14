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
// impl_add_relaxation_to_stress
// ---------------------------------------------------------------------------

/**
 * @brief Add SLS memory variable contributions to the elastic stress tensor
 *        for 3D elastic media with constant-Q attenuation.
 *
 * Follows SPECFEM3D convention (subtraction from stress).
 * Rzz = -(Rxx + Ryy) is not stored; its contribution is absorbed into T(2,2):
 *   sigma_xx -= sum_j(R_xx[j]) + sum_j(R_kappa[j])
 *   sigma_yy -= sum_j(R_yy[j]) + sum_j(R_kappa[j])
 *   sigma_zz += sum_j(R_xx[j] + R_yy[j]) - sum_j(R_kappa[j])
 *   sigma_xy -= sum_j(R_xy[j])
 *   sigma_xz -= sum_j(R_xz[j])
 *   sigma_yz -= sum_j(R_yz[j])
 *
 * @tparam Tags Element tags (dim3, elastic, isotropic/anisotropic,
 * constant_isotropic)
 * @param point_attenuation Per-point attenuation state (memory variables)
 * @param point_stress      Stress tensor to be modified in-place
 */
template <
    typename Tags,
    std::enable_if_t<
        Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
            Tags::medium_tag == specfem::element::medium_tag::elastic &&
            (Tags::property_tag == specfem::element::property_tag::isotropic ||
             Tags::property_tag ==
                 specfem::element::property_tag::anisotropic) &&
            Tags::attenuation_tag ==
                specfem::element::attenuation_tag::constant_isotropic,
        int> = 0>
KOKKOS_INLINE_FUNCTION void impl_add_relaxation_to_stress(
    const specfem::point::attenuation<
        specfem::element::dimension_tag::dim3,
        specfem::element::medium_tag::elastic,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    specfem::point::stress<Tags> &point_stress) {

  using datatype =
      typename specfem::datatype::simd<type_real, Tags::using_simd>::datatype;

  constexpr int N = specfem::constants::N_SLS;

  datatype R_xx_sum{ 0 };
  datatype R_yy_sum{ 0 };
  datatype R_xy_sum{ 0 };
  datatype R_xz_sum{ 0 };
  datatype R_yz_sum{ 0 };
  datatype R_kappa_sum{ 0 };

  for (int j = 0; j < N; ++j) {
    R_xx_sum += point_attenuation.Rxx(j);
    R_yy_sum += point_attenuation.Ryy(j);
    R_xy_sum += point_attenuation.Rxy(j);
    R_xz_sum += point_attenuation.Rxz(j);
    R_yz_sum += point_attenuation.Ryz(j);
    R_kappa_sum += point_attenuation.Rkappa(j);
  }

  // T layout: T(0,0)=sigma_xx, T(1,1)=sigma_yy, T(2,2)=sigma_zz
  //           T(0,1)=T(1,0)=sigma_xy, T(0,2)=T(2,0)=sigma_xz,
  //           T(1,2)=T(2,1)=sigma_yz
  // sigma_xx -= R_xx + R_kappa
  point_stress.T(0, 0) -= R_xx_sum + R_kappa_sum;
  // sigma_yy -= R_yy + R_kappa
  point_stress.T(1, 1) -= R_yy_sum + R_kappa_sum;
  // sigma_zz -= Rzz + R_kappa; Rzz = -(Rxx+Ryy) => += (Rxx+Ryy) - R_kappa
  point_stress.T(2, 2) += R_xx_sum + R_yy_sum - R_kappa_sum;
  // sigma_xy -= R_xy
  point_stress.T(0, 1) -= R_xy_sum;
  point_stress.T(1, 0) -= R_xy_sum;
  // sigma_xz -= R_xz
  point_stress.T(0, 2) -= R_xz_sum;
  point_stress.T(2, 0) -= R_xz_sum;
  // sigma_yz -= R_yz
  point_stress.T(1, 2) -= R_yz_sum;
  point_stress.T(2, 1) -= R_yz_sum;
}

// ---------------------------------------------------------------------------
// impl_assign_strain
// ---------------------------------------------------------------------------

/**
 * @brief Store the symmetrised strain of a displacement gradient in the
 *        strain slots of the point attenuation state.
 *
 * Stores the three normal components and the three shear components
 * \f$ \epsilon_{ij} = \tfrac{1}{2}(\partial_j u_i + \partial_i u_j) \f$.
 *
 * @tparam Tags Element tags (dim3, elastic, isotropic/anisotropic,
 * constant_isotropic)
 * @param point_attenuation Attenuation state; only epsilon_* is written
 * @param displacement_gradient Gradient whose strain is stored
 */
template <
    typename Tags,
    std::enable_if_t<
        Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
            Tags::medium_tag == specfem::element::medium_tag::elastic &&
            (Tags::property_tag == specfem::element::property_tag::isotropic ||
             Tags::property_tag ==
                 specfem::element::property_tag::anisotropic) &&
            Tags::attenuation_tag ==
                specfem::element::attenuation_tag::constant_isotropic,
        int> = 0>
KOKKOS_INLINE_FUNCTION void impl_assign_strain(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim3,
        specfem::element::medium_tag::elastic,
        specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>
        &point_attenuation,
    const specfem::point::field_derivatives<Tags> &displacement_gradient) {
  constexpr type_real half = static_cast<type_real>(0.5);
  point_attenuation.epsilon_xx = displacement_gradient.du(0, 0);
  point_attenuation.epsilon_yy = displacement_gradient.du(1, 1);
  point_attenuation.epsilon_zz = displacement_gradient.du(2, 2);
  point_attenuation.epsilon_xy =
      half * (displacement_gradient.du(0, 1) + displacement_gradient.du(1, 0));
  point_attenuation.epsilon_xz =
      half * (displacement_gradient.du(0, 2) + displacement_gradient.du(2, 0));
  point_attenuation.epsilon_yz =
      half * (displacement_gradient.du(1, 2) + displacement_gradient.du(2, 1));
}

// ---------------------------------------------------------------------------
// impl_integrate_memory_variables
// ---------------------------------------------------------------------------

/**
 * @brief Advance the SLS memory variables to the current step for 3D elastic
 *        media with isotropic shear relaxation.
 *
 * Implements Savage et al. (2010) BSSA eqs. 8-11 extended to 3D:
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
 * Five deviatoric components (Rxx, Ryy, Rxy, Rxz, Ryz) plus Rkappa are
 * tracked; Rzz = -(Rxx+Ryy) is not stored.
 *
 * @tparam Tags Element tags (dim3, elastic, isotropic/anisotropic,
 * constant_isotropic)
 * @tparam GradientPackType specfem::point::GradientPack; `has_dv` selects the
 *         previous-strain source
 * @param point_attenuation Attenuation state; R and epsilon updated in-place
 * @param gradient_pack Displacement gradient and, if present, the velocity
 *        gradient
 * @param deltat Time step size
 */
template <
    typename Tags, typename GradientPackType,
    std::enable_if_t<
        Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
            Tags::medium_tag == specfem::element::medium_tag::elastic &&
            (Tags::property_tag == specfem::element::property_tag::isotropic ||
             Tags::property_tag ==
                 specfem::element::property_tag::anisotropic) &&
            Tags::attenuation_tag ==
                specfem::element::attenuation_tag::constant_isotropic,
        int> = 0>
KOKKOS_INLINE_FUNCTION void impl_integrate_memory_variables(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim3,
        specfem::element::medium_tag::elastic,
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
  const datatype epsilon_yy_previous = point_attenuation.epsilon_yy;
  const datatype epsilon_zz_previous = point_attenuation.epsilon_zz;
  const datatype epsilon_xy_previous = point_attenuation.epsilon_xy;
  const datatype epsilon_xz_previous = point_attenuation.epsilon_xz;
  const datatype epsilon_yz_previous = point_attenuation.epsilon_yz;

  impl_assign_strain<Tags>(point_attenuation, displacement_gradient);
  const datatype epsilon_xx_current = point_attenuation.epsilon_xx;
  const datatype epsilon_yy_current = point_attenuation.epsilon_yy;
  const datatype epsilon_zz_current = point_attenuation.epsilon_zz;
  const datatype epsilon_xy_current = point_attenuation.epsilon_xy;
  const datatype epsilon_xz_current = point_attenuation.epsilon_xz;
  const datatype epsilon_yz_current = point_attenuation.epsilon_yz;

  const datatype trace_previous =
      epsilon_xx_previous + epsilon_yy_previous + epsilon_zz_previous;
  const datatype trace_current =
      epsilon_xx_current + epsilon_yy_current + epsilon_zz_current;

  // epsilondev_zz is not needed: Rzz = -(Rxx+Ryy)
  const datatype epsilondev_xx_previous =
      epsilon_xx_previous - one_third * trace_previous;
  const datatype epsilondev_yy_previous =
      epsilon_yy_previous - one_third * trace_previous;
  const datatype epsilondev_xx_current =
      epsilon_xx_current - one_third * trace_current;
  const datatype epsilondev_yy_current =
      epsilon_yy_current - one_third * trace_current;

  for (int j = 0; j < N; ++j) {
    const datatype alpha = point_attenuation.alpha_rk(j);
    const datatype beta = point_attenuation.beta_rk(j);
    const datatype gamma = point_attenuation.gamma_rk(j);
    const datatype mu_rate = point_attenuation.mu_relaxation_rate(j);
    const datatype kappa_rate = point_attenuation.kappa_relaxation_rate(j);

    point_attenuation.Rxx(j) = alpha * point_attenuation.Rxx(j) +
                               mu_rate * (beta * epsilondev_xx_previous +
                                          gamma * epsilondev_xx_current);

    point_attenuation.Ryy(j) = alpha * point_attenuation.Ryy(j) +
                               mu_rate * (beta * epsilondev_yy_previous +
                                          gamma * epsilondev_yy_current);

    point_attenuation.Rxy(j) =
        alpha * point_attenuation.Rxy(j) +
        mu_rate * (beta * epsilon_xy_previous + gamma * epsilon_xy_current);

    point_attenuation.Rxz(j) =
        alpha * point_attenuation.Rxz(j) +
        mu_rate * (beta * epsilon_xz_previous + gamma * epsilon_xz_current);

    point_attenuation.Ryz(j) =
        alpha * point_attenuation.Ryz(j) +
        mu_rate * (beta * epsilon_yz_previous + gamma * epsilon_yz_current);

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
 * @tparam Tags Element tags (dim3, elastic, isotropic/anisotropic,
 *             constant_isotropic)
 * @tparam GradientPackType specfem::point::GradientPack; `has_dv` selects the
 *         previous-strain source
 * @param point_attenuation Attenuation state; R and epsilon updated in-place
 * @param point_stress Elastic stress at the current step (modified in-place)
 * @param gradient_pack Displacement gradient and, if present, the velocity
 *        gradient
 * @param deltat Time step size
 */
template <
    typename Tags, typename GradientPackType,
    std::enable_if_t<
        Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
            Tags::medium_tag == specfem::element::medium_tag::elastic &&
            (Tags::property_tag == specfem::element::property_tag::isotropic ||
             Tags::property_tag ==
                 specfem::element::property_tag::anisotropic) &&
            Tags::attenuation_tag ==
                specfem::element::attenuation_tag::constant_isotropic,
        int> = 0>
KOKKOS_INLINE_FUNCTION void impl_apply_attenuation(
    specfem::point::attenuation<
        specfem::element::dimension_tag::dim3,
        specfem::element::medium_tag::elastic,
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
 * @tparam Tags          Element tags (dim3, elastic, isotropic/anisotropic,
 *                       constant_isotropic)
 * @tparam IndexType     Point index type
 * @tparam GradientPackType  stiffness_gradient_pack type; `has_dv` selects
 *                           the previous-strain source
 * @tparam AttenuationContainer  Assembly attenuation container
 *
 * @param index          GLL point index
 * @param point_stress   Elastic stress (modified in-place)
 * @param grad_pack      Gradient pack (du, and dv if present)
 * @param attenuation    Assembly attenuation container
 */
template <
    typename Tags, typename IndexType, typename GradientPackType,
    typename AttenuationContainer,
    std::enable_if_t<
        Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
            Tags::medium_tag == specfem::element::medium_tag::elastic &&
            (Tags::property_tag == specfem::element::property_tag::isotropic ||
             Tags::property_tag ==
                 specfem::element::property_tag::anisotropic) &&
            Tags::attenuation_tag ==
                specfem::element::attenuation_tag::constant_isotropic,
        int> = 0>
KOKKOS_INLINE_FUNCTION void
impl_compute_attenuation(const IndexType &index,
                         specfem::point::stress<Tags> &point_stress,
                         const GradientPackType &grad_pack,
                         const AttenuationContainer &attenuation) {

  using PointAttenuationType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, Tags::using_simd>;

  PointAttenuationType point_attenuation;
  specfem::assembly::load_on_device<PointAttenuationType, IndexType,
                                    Tags::property_tag>(index, attenuation,
                                                        point_attenuation);

  impl_apply_attenuation<Tags>(point_attenuation, point_stress, grad_pack,
                               attenuation.deltat);

  specfem::assembly::store_on_device<PointAttenuationType, IndexType,
                                     Tags::property_tag>(index, attenuation,
                                                         point_attenuation);
}

} // namespace medium_physics
} // namespace specfem
