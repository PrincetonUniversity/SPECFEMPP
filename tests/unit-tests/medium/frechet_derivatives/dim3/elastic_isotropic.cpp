#include "specfem/enums.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/point.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <sstream>

namespace frechet_derivatives_dim3_elastic_isotropic_impl {

// Elastic isotropic Fréchet derivatives (3D), Tromp et al. 2005. kappa()
// stores lambda + 2/3 mu, which is the 3D bulk modulus kap.
//   K_kappa = -kap * dt * div(s^adj) * div(s^b)
//   K_mu    = -2 mu * dt * D^adj : D^b,  D = eps - 1/3 div(s) I
//   K_rho   = -rho * dt * ( ddot(s^adj) . s^b )
//   K_rhop  = K_rho + K_kappa + K_mu
//   K_beta  = 2 ( K_mu - 4/3 mu/kap * K_kappa )
//   K_alpha = 2 ( 1 + 4/3 mu/kap ) * K_kappa

using Tags =
    specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                        specfem::element::medium_tag::elastic,
                        specfem::element::property_tag::isotropic, false>;

using PropertiesType = specfem::point::properties<Tags>;
using VelocityType = specfem::point::velocity<Tags>;
using AccelerationType = specfem::point::acceleration<Tags>;
using DisplacementType = specfem::point::displacement<Tags>;
using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
using KernelsType = specfem::point::kernels<Tags>;

// The expected values below take a different summation order than the
// implementation, so compare each kernel with a relative tolerance.
void expect_kernel_near(const type_real computed, const type_real expected,
                        const char *name) {
  EXPECT_NEAR(computed, expected,
              static_cast<type_real>(1e-5) *
                  std::max(static_cast<type_real>(1.0), std::abs(expected)))
      << name;
}

type_real gradient_trace(const FieldDerivativesType &derivatives) {
  return derivatives.du(0, 0) + derivatives.du(1, 1) + derivatives.du(2, 2);
}

TEST(FrechetDerivatives, ElasticIsotropic3D_Basic) {
  const PropertiesType properties(2.0, 3.0, 4.0);

  VelocityType adjoint_velocity; // unused by the implementation
  AccelerationType adjoint_acceleration;
  DisplacementType backward_displacement;
  for (int i = 0; i < 3; ++i) {
    adjoint_velocity(i) = 0.0;
    adjoint_acceleration(i) = static_cast<type_real>(i + 1);
    backward_displacement(i) = static_cast<type_real>(3 - i) * 0.5;
  }

  // Non-symmetric gradients
  FieldDerivativesType adjoint_derivatives;
  FieldDerivativesType backward_derivatives;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      adjoint_derivatives.du(i, j) = static_cast<type_real>(3 * i + j + 1);
      backward_derivatives.du(i, j) =
          static_cast<type_real>(0.1 * (j * j + 1) - 0.2 * i);
    }
  }

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const type_real adjoint_trace = gradient_trace(adjoint_derivatives);
  const type_real backward_trace = gradient_trace(backward_derivatives);

  // Deviatoric strains D = eps - 1/3 tr(eps) I
  type_real adjoint_deviator[3][3];
  type_real backward_deviator[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      adjoint_deviator[i][j] =
          0.5 * (adjoint_derivatives.du(i, j) + adjoint_derivatives.du(j, i));
      backward_deviator[i][j] =
          0.5 * (backward_derivatives.du(i, j) + backward_derivatives.du(j, i));
    }
    adjoint_deviator[i][i] -= adjoint_trace / 3.0;
    backward_deviator[i][i] -= backward_trace / 3.0;
  }
  type_real deviator_contraction = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      deviator_contraction += adjoint_deviator[i][j] * backward_deviator[i][j];
    }
  }

  const type_real kappa = properties.kappa();
  const type_real mu = properties.mu();

  const type_real kappa_kl = -1.0 * kappa * dt * adjoint_trace * backward_trace;
  const type_real mu_kl = -2.0 * mu * dt * deviator_contraction;
  type_real rho_kl = 0.0;
  for (int i = 0; i < 3; ++i) {
    rho_kl += adjoint_acceleration(i) * backward_displacement(i);
  }
  rho_kl *= -1.0 * properties.rho() * dt;

  const type_real rhop_kl = rho_kl + kappa_kl + mu_kl;
  const type_real beta_kl = 2.0 * (mu_kl - (4.0 / 3.0) * mu / kappa * kappa_kl);
  const type_real alpha_kl = 2.0 * (1.0 + (4.0 / 3.0) * mu / kappa) * kappa_kl;

  expect_kernel_near(kernels.rho(), rho_kl, "rho");
  expect_kernel_near(kernels.mu(), mu_kl, "mu");
  expect_kernel_near(kernels.kappa(), kappa_kl, "kappa");
  expect_kernel_near(kernels.rhop(), rhop_kl, "rhop");
  expect_kernel_near(kernels.alpha(), alpha_kl, "alpha");
  expect_kernel_near(kernels.beta(), beta_kl, "beta");
}

TEST(FrechetDerivatives, ElasticIsotropic3D_ZeroFields) {
  const PropertiesType properties(2.0, 3.0, 4.0);

  VelocityType adjoint_velocity;
  AccelerationType adjoint_acceleration;
  DisplacementType backward_displacement;
  FieldDerivativesType adjoint_derivatives;
  FieldDerivativesType backward_derivatives;
  for (int i = 0; i < 3; ++i) {
    adjoint_velocity(i) = 0.0;
    adjoint_acceleration(i) = 0.0;
    backward_displacement(i) = 0.0;
    for (int j = 0; j < 3; ++j) {
      adjoint_derivatives.du(i, j) = 0.0;
      backward_derivatives.du(i, j) = 0.0;
    }
  }

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const KernelsType expected(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  std::ostringstream message;
  message << "Elastic 3D Fréchet kernels should be zero for zero fields: \n"
          << "Computed: " << kernels.print() << "\n"
          << "Expected: " << expected.print() << "\n";

  EXPECT_TRUE(kernels == expected) << message.str();
}

// Hardcoded-literal case with kappa=3, mu=3, rho=2, dt=1:
//   lambda + 2 mu = 3 + 4/3*3 = 7
//   adjoint du  = [[2, 1, 0], [1, 0, 0], [0, 0, 1]]: div = 3
//   backward du = [[1, 0, 0], [2, 0, 0], [0, 0, 1]]: div = 2
//   eps:eps = 2*1 + 1*1 + 2*1*1 = 5,  ddot(s^adj).s^b = 1
//   D:D = eps:eps - 1/3 div div = 5 - 2 = 3
//   K_kappa = -3*1*6 = -18,  K_mu = -2*3*1*3 = -18,  K_rho = -2*1*1 = -2
//   K_rhop  = -38,  K_beta = 2*(-18 - 4/3*(-18)) = 12,
//   K_alpha = 2*(1 + 4/3)*(-18) = -84 = -2*7*1*6
TEST(FrechetDerivatives, ElasticIsotropic3D_Literal) {
  const PropertiesType properties(3.0, 3.0, 2.0);

  VelocityType adjoint_velocity;
  AccelerationType adjoint_acceleration;
  DisplacementType backward_displacement;
  FieldDerivativesType adjoint_derivatives;
  FieldDerivativesType backward_derivatives;
  for (int i = 0; i < 3; ++i) {
    adjoint_velocity(i) = 0.0;
    adjoint_acceleration(i) = 0.0;
    backward_displacement(i) = 0.0;
    for (int j = 0; j < 3; ++j) {
      adjoint_derivatives.du(i, j) = 0.0;
      backward_derivatives.du(i, j) = 0.0;
    }
  }
  adjoint_acceleration(0) = 1.0;
  backward_displacement(0) = 1.0;

  adjoint_derivatives.du(0, 0) = 2.0;
  adjoint_derivatives.du(0, 1) = 1.0;
  adjoint_derivatives.du(1, 0) = 1.0;
  adjoint_derivatives.du(2, 2) = 1.0;
  backward_derivatives.du(0, 0) = 1.0;
  backward_derivatives.du(1, 0) = 2.0;
  backward_derivatives.du(2, 2) = 1.0;

  const type_real dt = 1.0;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  expect_kernel_near(kernels.rho(), -2.0, "rho");
  expect_kernel_near(kernels.mu(), -18.0, "mu");
  expect_kernel_near(kernels.kappa(), -18.0, "kappa");
  expect_kernel_near(kernels.rhop(), -38.0, "rhop");
  expect_kernel_near(kernels.alpha(), -84.0, "alpha");
  expect_kernel_near(kernels.beta(), 12.0, "beta");
}

// K_alpha = 2 (kap + 4/3 mu) / kap * K_kappa = -2 (lambda + 2 mu) dt div div
// holds in any dimension, independent of how the bulk modulus is split off.
TEST(FrechetDerivatives, ElasticIsotropic3D_AlphaInvariant) {
  const PropertiesType properties(5.0, 2.5, 3.0);

  VelocityType adjoint_velocity;
  AccelerationType adjoint_acceleration;
  DisplacementType backward_displacement;
  FieldDerivativesType adjoint_derivatives;
  FieldDerivativesType backward_derivatives;
  for (int i = 0; i < 3; ++i) {
    adjoint_velocity(i) = 0.0;
    adjoint_acceleration(i) = static_cast<type_real>(0.3 * i - 0.4);
    backward_displacement(i) = static_cast<type_real>(1.1 - 0.5 * i);
    for (int j = 0; j < 3; ++j) {
      adjoint_derivatives.du(i, j) = static_cast<type_real>(1.5 - i + 0.7 * j);
      backward_derivatives.du(i, j) =
          static_cast<type_real>(0.4 * i * j + 0.9 - j);
    }
  }

  const type_real dt = 0.25;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const type_real alpha_kl = -2.0 * properties.lambdaplus2mu() * dt *
                             gradient_trace(adjoint_derivatives) *
                             gradient_trace(backward_derivatives);

  expect_kernel_near(kernels.alpha(), alpha_kl, "alpha");
}

} // namespace frechet_derivatives_dim3_elastic_isotropic_impl
