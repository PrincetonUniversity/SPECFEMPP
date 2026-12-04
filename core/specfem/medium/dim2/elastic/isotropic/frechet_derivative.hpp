#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/datatype.hpp"
#include "specfem/element.hpp"
#include "specfem/point.hpp"

#include <Kokkos_Core.hpp>

namespace specfem {
namespace medium_physics {

/**
 * @defgroup specfem_medium_frechet_derivative_elastic_isotropic
 *
 */

/**
 * @defgroup specfem_medium_frechet_derivative_dim2_elastic_sh_isotropic
 *
 */

/**
 * @ingroup specfem_medium_frechet_derivative_elastic_isotropic
 * @brief Compute Fréchet derivatives for elastic isotropic media (2D P-SV
 * and 3D).
 *
 * One formulation for both dimensions, with \f$ n \f$ the number of spatial
 * dimensions. The strain is split into its trace
 * \f$ \theta = \nabla \cdot u \f$ and its traceless part
 * \f$ \varepsilon - \frac{\theta}{n} I \f$, and the modulus that goes with
 * that split is \f$ \kappa_n = \lambda + \frac{2}{n}\mu \f$.
 *
 * Each call returns the contribution \f$ \Delta K \f$ of one time step of
 * size \f$ \Delta t \f$; a kernel \f$ K \f$ is the sum of these over all time
 * steps, which approximates the time integral:
 * \f[
 *  \Delta K_{\kappa} = -\kappa_n \Delta t \, \theta^{\dagger} \theta^b
 * \f]
 * \f[
 *  \Delta K_{\mu} = -2\mu \Delta t \left[ \varepsilon^{\dagger} :
 *  \varepsilon^b - \frac{1}{n} \theta^{\dagger} \theta^b \right]
 * \f]
 * \f[
 *  \Delta K_{\rho} = -\rho \Delta t \, \ddot{u}^{\dagger} \cdot u^b
 * \f]
 * The bracket in \f$ K_\mu \f$ is the contraction of the deviatoric strains
 * \f$ D = \varepsilon - \frac{\theta}{n} I \f$, evaluated without building
 * them:
 * \f[
 *  D^{\dagger} : D^b = \varepsilon^{\dagger} : \varepsilon^b
 *  - \frac{2}{n} \theta^{\dagger} \theta^b
 *  + \frac{\theta^{\dagger} \theta^b}{n^2} \, I : I
 *  = \varepsilon^{\dagger} : \varepsilon^b
 *  - \frac{1}{n} \theta^{\dagger} \theta^b ,
 * \f]
 * since \f$ \varepsilon : I = \theta \f$ and \f$ I : I = n \f$.
 *
 * With \f$ c_n = 2(n-1)/n \f$, so that
 * \f$ \rho\alpha^2 = \kappa_n + c_n \mu \f$,
 * \f[
 *  K_{\rho'} = K_{\rho} + K_{\kappa} + K_{\mu}, \quad
 *  K_{\alpha} = 2 \left( 1 + c_n \frac{\mu}{\kappa_n} \right) K_{\kappa},
 *  \quad
 *  K_{\beta} = 2 \left( K_{\mu} - c_n \frac{\mu}{\kappa_n} K_{\kappa}
 *  \right)
 * \f]
 * In 3D this is Tromp et al. 2005, Eqs. 14-20. In 2D \f$ K_\kappa \f$ and
 * \f$ K_\mu \f$ are sensitivities to \f$ \lambda + \mu \f$ and to
 * \f$ \mu \f$ at fixed \f$ \lambda + \mu \f$. The stored property
 * `kappa()` is \f$ \lambda + \frac{2}{3}\mu \f$ in both dimensions.
 *
 * @tparam Tags Compile-time tag bundle (dimension, medium, property, SIMD)
 * @param properties Elastic material properties
 * (\f$ \rho, \mu, \kappa \f$)
 * @param adjoint_velocity Adjoint velocity field (unused)
 * @param adjoint_acceleration Adjoint acceleration field
 * @param backward_displacement Backward displacement field
 * @param adjoint_derivatives Spatial derivatives of the adjoint field
 * @param backward_derivatives Spatial derivatives of the backward field
 * @param dt Time step size
 * @return Point kernels
 * (\f$ K_\rho, K_\mu, K_\kappa, K_{\rho'}, K_\alpha, K_\beta \f$)
 */
template <typename Tags>
  requires(Tags::property_tag == specfem::element::property_tag::isotropic &&
           ((Tags::dimension_tag == specfem::element::dimension_tag::dim2 &&
             Tags::medium_tag == specfem::element::medium_tag::elastic_psv) ||
            (Tags::dimension_tag == specfem::element::dimension_tag::dim3 &&
             Tags::medium_tag == specfem::element::medium_tag::elastic)))
KOKKOS_FUNCTION specfem::point::kernels<Tags> compute_frechet_derivatives(
    const specfem::point::properties<Tags> &properties,
    const specfem::point::velocity<Tags> &adjoint_velocity,
    const specfem::point::acceleration<Tags> &adjoint_acceleration,
    const specfem::point::displacement<Tags> &backward_displacement,
    const specfem::point::field_derivatives<Tags> &adjoint_derivatives,
    const specfem::point::field_derivatives<Tags> &backward_derivatives,
    const type_real &dt) {

  (void)adjoint_velocity;

  constexpr int ndim = specfem::element::dimension<Tags::dimension_tag>::dim;

  const auto mu = properties.mu();

  // The n-dimensional modulus kappa_n = lambda + 2 mu / n. The stored
  // property is lambda + 2 mu / 3, which is kappa_n only in 3D.
  auto kappa = properties.kappa();
  if constexpr (ndim == 2) {
    // (lambda + 2 mu / 3) + mu / 3 = lambda + mu
    kappa += static_cast<type_real>(1.0 / 3.0) * mu;
  }

  // div(s#) * div(s)
  const auto trace_product = specfem::datatype::trace(adjoint_derivatives.du) *
                             specfem::datatype::trace(backward_derivatives.du);

  // eps# : eps
  const auto strain_contraction = specfem::datatype::symmetric_contraction(
      adjoint_derivatives.du, backward_derivatives.du);

  const auto kappa_kl =
      static_cast<type_real>(-1.0) * kappa * dt * trace_product;
  // D# : D = eps# : eps - tr(eps#) tr(eps) / n for D = eps - tr(eps) / n I
  const auto mu_kl =
      static_cast<type_real>(-2.0) * mu * dt *
      (strain_contraction - static_cast<type_real>(1.0 / ndim) * trace_product);
  const auto rho_kl =
      static_cast<type_real>(-1.0) * properties.rho() * dt *
      (adjoint_acceleration.get_data() * backward_displacement.get_data());

  // rho alpha^2 = kappa_n + 2 (n - 1) / n * mu
  const auto shear_to_bulk =
      static_cast<type_real>(2.0 * (ndim - 1) / ndim) * mu / kappa;

  const auto rhop_kl = rho_kl + kappa_kl + mu_kl;
  const auto beta_kl =
      static_cast<type_real>(2.0) * (mu_kl - shear_to_bulk * kappa_kl);
  const auto alpha_kl = static_cast<type_real>(2.0) *
                        (static_cast<type_real>(1.0) + shear_to_bulk) *
                        kappa_kl;

  return { rho_kl, mu_kl, kappa_kl, rhop_kl, alpha_kl, beta_kl };
}

/**
 * @ingroup specfem_medium_frechet_derivative_dim2_elastic_sh_isotropic
 * @brief Compute Fréchet derivatives for 2D elastic SH isotropic media.
 *
 * Calculates sensitivity kernels for SH (shear horizontal) wave propagation
 * using membrane wave assumptions (ux=uz=0, ∂/∂y=0). Only shear modulus
 * and density kernels are non-zero for SH waves.
 *
 * The kernels use deviatoric strain formulation:
 * \f[
 *  \Delta K_{mu} = -\mu \Delta t \left( \frac{\partial u_y^{\dagger}}{\partial
 * x}
 * \frac{\partial u_y^b}{\partial x} + \frac{\partial u_y^{\dagger}}{\partial z}
 * \frac{\partial u_y^b}{\partial z} \right)
 * \f]
 * \f[
 *  \Delta K_{rho} = -\rho \Delta t \, \ddot{u}^{\dagger} \cdot u^b
 * \f]
 *
 * @tparam Tags Compile-time tag bundle (dimension, medium, property, SIMD)
 *
 * @param properties Elastic material properties
 * @param adjoint_velocity Adjoint velocity field
 * @param adjoint_acceleration Adjoint acceleration field
 * @param backward_displacement Backward displacement field
 * @param adjoint_derivatives Spatial derivatives of adjoint field
 * @param backward_derivatives Spatial derivatives of backward field
 * @param dt Time step size
 * @return Point kernels with SH-specific parameter sensitivities
 *
 * @note For SH waves: K_{kappa} = 0, K_{alpha} = 0, K_{beta} = 2K_{mu}
 */
template <typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim2 &&
           Tags::medium_tag == specfem::element::medium_tag::elastic_sh &&
           Tags::property_tag == specfem::element::property_tag::isotropic)
KOKKOS_FUNCTION specfem::point::kernels<Tags> compute_frechet_derivatives(
    const specfem::point::properties<Tags> &properties,
    const specfem::point::velocity<Tags> &adjoint_velocity,
    const specfem::point::acceleration<Tags> &adjoint_acceleration,
    const specfem::point::displacement<Tags> &backward_displacement,
    const specfem::point::field_derivatives<Tags> &adjoint_derivatives,
    const specfem::point::field_derivatives<Tags> &backward_derivatives,
    const type_real &dt) {

  /*
    SH (membrane) waves
    -------------------

    The deviatroic strain tensor for SH waves in and isotropic elastic medium
    is given by:

    SH-waves: plane strain assumption ux==uz==0 and d/dy==0
      D = [   0             1/2 duy_dx       0,                   [0 0 0,
            1/2 duy_dx       0             1/2 duy_dz,       -     0 0 0,
              0             1/2 duy_dz       0          ]          0 0 0]

    Resulting in the following kernels D# : D
    D# : D = sum_i sum_j D#_ij * D_ij
              = 1/2du#y_dx * 1/2duy_dx + 1/2du#y_dx * 1/2duy_dx
                  + 1/2du#y_dz * 1/2duy_dz + 1/2du#y_dz * 1/2duy_dz
              = 1/2 ( du#y_dx * duy_dx) + 1/2 (du#y_dz * duy_dz)
              = 1/2 ( du#y_dx * duy_dx + du#y_dz * duy_dz )

    */
  const auto mu_kl =
      static_cast<type_real>(-2.0) * properties.mu() * dt *
      static_cast<type_real>(0.5) *
      // du#y_dx * duy_dx +
      (adjoint_derivatives.du(0, 0) * backward_derivatives.du(0, 0) +
       // du#y_dz * duy_dz
       adjoint_derivatives.du(0, 1) * backward_derivatives.du(0, 1));
  const auto rho_kl =
      static_cast<type_real>(-1.0) * properties.rho() * dt *
      (adjoint_acceleration.get_data() * backward_displacement.get_data());
  const auto kappa_kl = decltype(mu_kl)(0.0);

  const auto rhop_kl = rho_kl + kappa_kl + mu_kl;
  const auto alpha_kl = 0.0;
  const auto beta_kl = static_cast<type_real>(2.0) * mu_kl;

  return { rho_kl, mu_kl, kappa_kl, rhop_kl, alpha_kl, beta_kl };
}
} // namespace medium_physics
} // namespace specfem
