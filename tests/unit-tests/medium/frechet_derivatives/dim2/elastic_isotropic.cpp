#include "specfem/enums.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/point.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <sstream>

namespace {

// Elastic isotropic Fréchet derivatives (2D), n-dimensional formulation with
// n = 2. kappa() stores lambda + 2/3 mu, so kap = kappa() + mu/3 = lambda + mu.
//
// PSV:
//   K_kappa = -kap * dt * div(s^adj) * div(s^b)
//   K_mu    = -2 mu * dt * D^adj : D^b,  D = eps - 1/2 div(s) I
//   K_rho   = -rho * dt * ( ddot(s^adj) . s^b )
//   K_rhop  = K_rho + K_kappa + K_mu
//   K_beta  = 2 ( K_mu - mu/kap * K_kappa )
//   K_alpha = 2 ( 1 + mu/kap ) * K_kappa

// The expected values below take a different summation order than the
// implementation, so compare each kernel with a relative tolerance.
void expect_kernel_near(const type_real computed, const type_real expected,
                        const char *name) {
  EXPECT_NEAR(computed, expected,
              static_cast<type_real>(1e-5) *
                  std::max(static_cast<type_real>(1.0), std::abs(expected)))
      << name;
}

TEST(FrechetDerivatives, ElasticIsotropic2D_PSV_Basic) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_psv;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
  using KernelsType = specfem::point::kernels<Tags>;

  const type_real kappa = 2.0;
  const type_real mu = 3.0;
  const type_real rho = 4.0;
  const PropertiesType properties(kappa, mu, rho);

  VelocityType adjoint_velocity; // unused by the implementation
  adjoint_velocity(0) = 0.0;
  adjoint_velocity(1) = 0.0;

  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 1.0;
  adjoint_acceleration(1) = 2.0;

  DisplacementType backward_displacement;
  backward_displacement(0) = 3.0;
  backward_displacement(1) = 4.0;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 1.0;
  adjoint_derivatives.du(1, 1) = 2.0;
  adjoint_derivatives.du(0, 1) = 3.0;
  adjoint_derivatives.du(1, 0) = 4.0;

  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 0.5;
  backward_derivatives.du(1, 1) = 0.6;
  backward_derivatives.du(0, 1) = 0.7;
  backward_derivatives.du(1, 0) = 0.8;

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const type_real kap = properties.kappa() + properties.mu() / 3.0;

  // Deviatoric strains D = eps - 1/2 tr(eps) I
  type_real adjoint_deviator[2][2];
  type_real backward_deviator[2][2];
  const type_real adjoint_trace =
      adjoint_derivatives.du(0, 0) + adjoint_derivatives.du(1, 1);
  const type_real backward_trace =
      backward_derivatives.du(0, 0) + backward_derivatives.du(1, 1);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      adjoint_deviator[i][j] =
          0.5 * (adjoint_derivatives.du(i, j) + adjoint_derivatives.du(j, i));
      backward_deviator[i][j] =
          0.5 * (backward_derivatives.du(i, j) + backward_derivatives.du(j, i));
    }
    adjoint_deviator[i][i] -= 0.5 * adjoint_trace;
    backward_deviator[i][i] -= 0.5 * backward_trace;
  }
  type_real deviator_contraction = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      deviator_contraction += adjoint_deviator[i][j] * backward_deviator[i][j];
    }
  }

  const type_real kappa_kl = -1.0 * kap * dt * adjoint_trace * backward_trace;
  const type_real mu_kl = -2.0 * properties.mu() * dt * deviator_contraction;
  const type_real rho_kl = -1.0 * properties.rho() * dt *
                           (adjoint_acceleration(0) * backward_displacement(0) +
                            adjoint_acceleration(1) * backward_displacement(1));

  const type_real rhop_kl = rho_kl + kappa_kl + mu_kl;
  const type_real beta_kl = 2.0 * (mu_kl - properties.mu() / kap * kappa_kl);
  const type_real alpha_kl = 2.0 * (1.0 + properties.mu() / kap) * kappa_kl;

  expect_kernel_near(kernels.rho(), rho_kl, "rho");
  expect_kernel_near(kernels.mu(), mu_kl, "mu");
  expect_kernel_near(kernels.kappa(), kappa_kl, "kappa");
  expect_kernel_near(kernels.rhop(), rhop_kl, "rhop");
  expect_kernel_near(kernels.alpha(), alpha_kl, "alpha");
  expect_kernel_near(kernels.beta(), beta_kl, "beta");
}

TEST(FrechetDerivatives, ElasticIsotropic2D_PSV_ZeroFields) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_psv;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
  using KernelsType = specfem::point::kernels<Tags>;

  const PropertiesType properties(2.0, 3.0, 4.0);

  VelocityType adjoint_velocity;
  adjoint_velocity(0) = 0.0;
  adjoint_velocity(1) = 0.0;
  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 0.0;
  adjoint_acceleration(1) = 0.0;
  DisplacementType backward_displacement;
  backward_displacement(0) = 0.0;
  backward_displacement(1) = 0.0;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 0.0;
  adjoint_derivatives.du(1, 1) = 0.0;
  adjoint_derivatives.du(0, 1) = 0.0;
  adjoint_derivatives.du(1, 0) = 0.0;
  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 0.0;
  backward_derivatives.du(1, 1) = 0.0;
  backward_derivatives.du(0, 1) = 0.0;
  backward_derivatives.du(1, 0) = 0.0;

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const KernelsType expected(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  std::ostringstream message;
  message << "PSV 2D Fréchet kernels should be zero for zero fields: \n"
          << "Computed: " << kernels.print() << "\n"
          << "Expected: " << expected.print() << "\n";

  EXPECT_TRUE(kernels == expected) << message.str();
}

// Hardcoded-literal case with kappa=3, mu=3, rho=2, dt=1:
//   kap = 3 + 3/3 = 4,  lambda + 2 mu = 3 + 4/3*3 = 7
//   adjoint du  = [[2, 1], [1, 0]]: eps = [[2, 1], [1, 0]], div = 2
//   backward du = [[1, 0], [2, 0]]: eps = [[1, 1], [1, 0]], div = 1
//   eps:eps = 2*1 + 0*0 + 2*1*1 = 4,  ddot(s^adj).s^b = 1
//   D:D = eps:eps - 1/2 div div = 4 - 1 = 3
//   K_kappa = -4*1*2 = -8,  K_mu = -2*3*1*3 = -18,  K_rho = -2*1*1 = -2
//   K_rhop  = -28,  K_beta = 2*(-18 - 3/4*(-8)) = -24,
//   K_alpha = 2*(1 + 3/4)*(-8) = -28 = -2*7*1*2
TEST(FrechetDerivatives, ElasticIsotropic2D_PSV_Literal) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_psv;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
  using KernelsType = specfem::point::kernels<Tags>;

  const PropertiesType properties(3.0, 3.0, 2.0);

  VelocityType adjoint_velocity;
  adjoint_velocity(0) = 0.0;
  adjoint_velocity(1) = 0.0;
  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 1.0;
  adjoint_acceleration(1) = 0.0;
  DisplacementType backward_displacement;
  backward_displacement(0) = 1.0;
  backward_displacement(1) = 0.0;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 2.0;
  adjoint_derivatives.du(1, 1) = 0.0;
  adjoint_derivatives.du(0, 1) = 1.0;
  adjoint_derivatives.du(1, 0) = 1.0;
  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 1.0;
  backward_derivatives.du(1, 1) = 0.0;
  backward_derivatives.du(0, 1) = 0.0;
  backward_derivatives.du(1, 0) = 2.0;

  const type_real dt = 1.0;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  KernelsType expected;
  expected.rho() = -2.0;
  expected.mu() = -18.0;
  expected.kappa() = -8.0;
  expected.rhop() = -28.0;
  expected.alpha() = -28.0;
  expected.beta() = -24.0;

  std::ostringstream message;
  message << "PSV 2D Fréchet kernels are not equal to literal value: \n"
          << "Computed: " << kernels.print() << "\n"
          << "Expected: " << expected.print() << "\n";

  EXPECT_TRUE(kernels == expected) << message.str();
}

// K_alpha = 2 (kap + mu) / kap * K_kappa = -2 (lambda + 2 mu) dt div div holds
// in any dimension, independent of how the bulk modulus is split off.
TEST(FrechetDerivatives, ElasticIsotropic2D_PSV_AlphaInvariant) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_psv;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;

  const PropertiesType properties(5.0, 2.5, 3.0);

  VelocityType adjoint_velocity;
  adjoint_velocity(0) = 0.0;
  adjoint_velocity(1) = 0.0;
  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 0.3;
  adjoint_acceleration(1) = -0.4;
  DisplacementType backward_displacement;
  backward_displacement(0) = 1.1;
  backward_displacement(1) = 0.2;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 1.5;
  adjoint_derivatives.du(1, 1) = -0.5;
  adjoint_derivatives.du(0, 1) = 0.7;
  adjoint_derivatives.du(1, 0) = -1.3;
  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 0.4;
  backward_derivatives.du(1, 1) = 0.9;
  backward_derivatives.du(0, 1) = 2.0;
  backward_derivatives.du(1, 0) = 0.1;

  const type_real dt = 0.25;

  const auto kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const type_real adjoint_trace =
      adjoint_derivatives.du(0, 0) + adjoint_derivatives.du(1, 1);
  const type_real backward_trace =
      backward_derivatives.du(0, 0) + backward_derivatives.du(1, 1);
  const type_real alpha_kl =
      -2.0 * properties.lambdaplus2mu() * dt * adjoint_trace * backward_trace;

  expect_kernel_near(kernels.alpha(), alpha_kl, "alpha");
}

// SH waves: only shear modulus and density kernels are non-zero.
//   K_mu    = -2 mu * dt * 1/2 ( du^adj_y/dx du^b_y/dx + du^adj_y/dz du^b_y/dz
//   ) K_rho   = -rho * dt * ( ddot(u^adj_y) u^b_y ) K_kappa = K_alpha = 0,
//   K_rhop = K_rho + K_mu,  K_beta = 2 K_mu

TEST(FrechetDerivatives, ElasticIsotropic2D_SH_Basic) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_sh;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
  using KernelsType = specfem::point::kernels<Tags>;

  const type_real kappa = 2.0;
  const type_real mu = 3.0;
  const type_real rho = 2.0;
  const PropertiesType properties(kappa, mu, rho);

  VelocityType adjoint_velocity; // unused by the implementation
  adjoint_velocity(0) = 0.0;
  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 5.0;
  DisplacementType backward_displacement;
  backward_displacement(0) = 6.0;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 1.0;
  adjoint_derivatives.du(0, 1) = 2.0;
  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 3.0;
  backward_derivatives.du(0, 1) = 4.0;

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const type_real mu_kl =
      -2.0 * properties.mu() * dt * 0.5 *
      (adjoint_derivatives.du(0, 0) * backward_derivatives.du(0, 0) +
       adjoint_derivatives.du(0, 1) * backward_derivatives.du(0, 1));
  const type_real rho_kl = -1.0 * properties.rho() * dt *
                           (adjoint_acceleration(0) * backward_displacement(0));
  const type_real kappa_kl = 0.0;
  const type_real rhop_kl = rho_kl + kappa_kl + mu_kl;
  const type_real alpha_kl = 0.0;
  const type_real beta_kl = 2.0 * mu_kl;

  const KernelsType expected(rho_kl, mu_kl, kappa_kl, rhop_kl, alpha_kl,
                             beta_kl);

  std::ostringstream message;
  message << "SH 2D Fréchet kernels are not equal to expected value: \n"
          << "Computed: " << kernels.print() << "\n"
          << "Expected: " << expected.print() << "\n";

  EXPECT_TRUE(kernels == expected) << message.str();
}

TEST(FrechetDerivatives, ElasticIsotropic2D_SH_ZeroFields) {
  static constexpr auto dimension = specfem::element::dimension_tag::dim2;
  static constexpr auto medium_tag = specfem::element::medium_tag::elastic_sh;
  static constexpr auto property_tag =
      specfem::element::property_tag::isotropic;

  using Tags = specfem::tags::Tags<dimension, medium_tag, property_tag, false>;

  using PropertiesType = specfem::point::properties<Tags>;
  using VelocityType = specfem::point::velocity<Tags>;
  using AccelerationType = specfem::point::acceleration<Tags>;
  using DisplacementType = specfem::point::displacement<Tags>;
  using FieldDerivativesType = specfem::point::field_derivatives<Tags>;
  using KernelsType = specfem::point::kernels<Tags>;

  const PropertiesType properties(2.0, 3.0, 2.0);

  VelocityType adjoint_velocity;
  adjoint_velocity(0) = 0.0;
  AccelerationType adjoint_acceleration;
  adjoint_acceleration(0) = 0.0;
  DisplacementType backward_displacement;
  backward_displacement(0) = 0.0;

  FieldDerivativesType adjoint_derivatives;
  adjoint_derivatives.du(0, 0) = 0.0;
  adjoint_derivatives.du(0, 1) = 0.0;
  FieldDerivativesType backward_derivatives;
  backward_derivatives.du(0, 0) = 0.0;
  backward_derivatives.du(0, 1) = 0.0;

  const type_real dt = 0.5;

  const KernelsType kernels =
      specfem::medium_physics::compute_frechet_derivatives<Tags>(
          properties, adjoint_velocity, adjoint_acceleration,
          backward_displacement, adjoint_derivatives, backward_derivatives, dt);

  const KernelsType expected(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  std::ostringstream message;
  message << "SH 2D Fréchet kernels should be zero for zero fields: \n"
          << "Computed: " << kernels.print() << "\n"
          << "Expected: " << expected.print() << "\n";

  EXPECT_TRUE(kernels == expected) << message.str();
}

} // namespace
