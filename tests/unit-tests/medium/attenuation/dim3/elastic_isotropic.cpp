#include "specfem/attenuation/strain_source.hpp"
#include "specfem/enums.hpp"
#include "specfem/medium/dim3/elastic/isotropic/attenuation.hpp"
#include "specfem/point.hpp"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <type_traits>

// N_SLS = 3 (specfem::constants::N_SLS)
// Tags: dim3, elastic, isotropic/anisotropic, constant_isotropic
// T layout: T(0,0)=sigma_xx, T(1,1)=sigma_yy, T(2,2)=sigma_zz
//           T(0,1)=T(1,0)=sigma_xy, T(0,2)=T(2,0)=sigma_xz,
//           T(1,2)=T(2,1)=sigma_yz

namespace specfem::medium_physics::dim3_attenuation_test_impl {

// -------------------------------------------------------------------------
// impl_add_relaxation_to_stress — dim3 elastic
// -------------------------------------------------------------------------

TEST(AttenuationRelaxation, Dim3Elastic_ZeroMemoryVariables) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  // Default-constructed: all R = 0
  AttType att;

  StressType stress;
  stress.T(0, 0) = 1.0;
  stress.T(1, 1) = 2.0;
  stress.T(2, 2) = 3.0;
  stress.T(0, 1) = 4.0;
  stress.T(1, 0) = 4.0;
  stress.T(0, 2) = 5.0;
  stress.T(2, 0) = 5.0;
  stress.T(1, 2) = 6.0;
  stress.T(2, 1) = 6.0;

  StressType expected = stress;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim3Elastic_PureDeviatoric) {
  // Rxx nonzero only: affects T(0,0), T(1,1) [unchanged], T(2,2) [+Rxx]
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 1.0;
    // Ryy, Rxy, Rxz, Ryz, Rkappa = 0 (default)
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(1, 1) = 0.0;
  stress.T(2, 2) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(0, 2) = 0.0;
  stress.T(2, 0) = 0.0;
  stress.T(1, 2) = 0.0;
  stress.T(2, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // R_xx_sum = 3, all others = 0
  // T(0,0) -= 3 + 0 = -3
  // T(1,1) -= 0 + 0 = 0
  // T(2,2) += 3 + 0 - 0 = +3
  StressType expected;
  expected.T(0, 0) = -3.0;
  expected.T(1, 1) = 0.0;
  expected.T(2, 2) = 3.0;
  expected.T(0, 1) = 0.0;
  expected.T(1, 0) = 0.0;
  expected.T(0, 2) = 0.0;
  expected.T(2, 0) = 0.0;
  expected.T(1, 2) = 0.0;
  expected.T(2, 1) = 0.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim3Elastic_PureVolumetric) {
  // Rkappa nonzero only: shifts all three normal stress components
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rkappa(j) = 1.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(1, 1) = 0.0;
  stress.T(2, 2) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(0, 2) = 0.0;
  stress.T(2, 0) = 0.0;
  stress.T(1, 2) = 0.0;
  stress.T(2, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // R_kappa_sum = 3, all deviatoric sums = 0
  // T(0,0) -= 0 + 3 = -3
  // T(1,1) -= 0 + 3 = -3
  // T(2,2) += 0 + 0 - 3 = -3
  StressType expected;
  expected.T(0, 0) = -3.0;
  expected.T(1, 1) = -3.0;
  expected.T(2, 2) = -3.0;
  expected.T(0, 1) = 0.0;
  expected.T(1, 0) = 0.0;
  expected.T(0, 2) = 0.0;
  expected.T(2, 0) = 0.0;
  expected.T(1, 2) = 0.0;
  expected.T(2, 1) = 0.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim3Elastic_PureShear) {
  // Rxy, Rxz, Ryz nonzero only: only off-diagonal T entries change
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxy(j) = 1.0;
    att.Rxz(j) = 2.0;
    att.Ryz(j) = 3.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(1, 1) = 0.0;
  stress.T(2, 2) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(0, 2) = 0.0;
  stress.T(2, 0) = 0.0;
  stress.T(1, 2) = 0.0;
  stress.T(2, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // Sums: R_xy=3, R_xz=6, R_yz=9; normal unchanged
  StressType expected;
  expected.T(0, 0) = 0.0;
  expected.T(1, 1) = 0.0;
  expected.T(2, 2) = 0.0;
  expected.T(0, 1) = -3.0;
  expected.T(1, 0) = -3.0;
  expected.T(0, 2) = -6.0;
  expected.T(2, 0) = -6.0;
  expected.T(1, 2) = -9.0;
  expected.T(2, 1) = -9.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim3Elastic_AllNonzero) {
  // Rxx=1, Ryy=2, Rxy=3, Rxz=4, Ryz=5, Rkappa=6 for all j
  // Sums (N=3): R_xx=3, R_yy=6, R_xy=9, R_xz=12, R_yz=15, R_kappa=18
  // Initial T = 0 everywhere
  //
  // T(0,0) -= 3 + 18 = -21
  // T(1,1) -= 6 + 18 = -24
  // T(2,2) += 3 + 6 - 18 = -9
  // T(0,1) = T(1,0) -= 9  => -9
  // T(0,2) = T(2,0) -= 12 => -12
  // T(1,2) = T(2,1) -= 15 => -15
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim3,
      specfem::element::medium_tag::elastic,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS;

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 1.0;
    att.Ryy(j) = 2.0;
    att.Rxy(j) = 3.0;
    att.Rxz(j) = 4.0;
    att.Ryz(j) = 5.0;
    att.Rkappa(j) = 6.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(1, 1) = 0.0;
  stress.T(2, 2) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(0, 2) = 0.0;
  stress.T(2, 0) = 0.0;
  stress.T(1, 2) = 0.0;
  stress.T(2, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  StressType expected;
  expected.T(0, 0) = -21.0;
  expected.T(1, 1) = -24.0;
  expected.T(2, 2) = -9.0;
  expected.T(0, 1) = -9.0;
  expected.T(1, 0) = -9.0;
  expected.T(0, 2) = -12.0;
  expected.T(2, 0) = -12.0;
  expected.T(1, 2) = -15.0;
  expected.T(2, 1) = -15.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

// -------------------------------------------------------------------------
// impl_integrate_memory_variables / impl_apply_attenuation — dim3 elastic
//
// Both previous-strain sources are instantiated in this binary: the stored
// source (GradientPack<T>) and the velocity-gradient source
// (GradientPack<T, T>), for isotropic and anisotropic elements, each with and
// without SIMD.
// -------------------------------------------------------------------------

template <specfem::element::property_tag PropertyTag, bool UseSIMD>
struct ElementMode {
  static constexpr specfem::element::property_tag property_tag = PropertyTag;
  static constexpr bool using_simd = UseSIMD;
};

using ElementModes = ::testing::Types<
    ElementMode<specfem::element::property_tag::isotropic, false>,
    ElementMode<specfem::element::property_tag::isotropic, true>,
    ElementMode<specfem::element::property_tag::anisotropic, false>,
    ElementMode<specfem::element::property_tag::anisotropic, true>>;

template <typename Mode>
using ElasticTags = specfem::tags::Tags<
    specfem::element::dimension_tag::dim3,
    specfem::element::medium_tag::elastic, Mode::property_tag,
    specfem::element::attenuation_tag::constant_isotropic, Mode::using_simd>;

template <typename Mode>
using ElasticAttenuation = specfem::point::attenuation<
    specfem::element::dimension_tag::dim3,
    specfem::element::medium_tag::elastic,
    specfem::element::attenuation_tag::constant_isotropic, Mode::using_simd>;

template <typename Mode>
using ElasticGradient = specfem::point::field_derivatives<ElasticTags<Mode>>;

template <typename Mode>
using ElasticStress = specfem::point::stress<ElasticTags<Mode>>;

/// Gradient pack type that selects @p Source in the attenuation update.
template <typename Mode, specfem::attenuation::StrainSource Source>
using ElasticGradientPack = std::conditional_t<
    Source == specfem::attenuation::StrainSource::stored,
    specfem::point::GradientPack<typename ElasticGradient<Mode>::value_type>,
    specfem::point::GradientPack<typename ElasticGradient<Mode>::value_type,
                                 typename ElasticGradient<Mode>::value_type>>;

constexpr int number_of_sls = specfem::constants::N_SLS;

/// Absolute tolerance for O(1) inputs: a few hundred ulp of type_real.
constexpr type_real tolerance =
    std::is_same_v<type_real, float> ? type_real(2e-5) : type_real(1e-12);

using Matrix = std::array<std::array<double, 3>, 3>;

/// Symmetrised strain xx, yy, zz, xy, xz, yz in double precision, independent
/// of the code under test.
using Strain = std::array<double, 6>;

Strain strain_of(const Matrix &gradient) {
  return { gradient[0][0],
           gradient[1][1],
           gradient[2][2],
           0.5 * (gradient[0][1] + gradient[1][0]),
           0.5 * (gradient[0][2] + gradient[2][0]),
           0.5 * (gradient[1][2] + gradient[2][1]) };
}

/// Memory variables Rxx, Ryy, Rxy, Rxz, Ryz, Rkappa, one array per SLS.
using MemoryVariables = std::array<std::array<double, number_of_sls>, 6>;

/// Stress xx, yy, zz, xy, xz, yz.
using Stress = std::array<double, 6>;

/// Inputs of one attenuation step. Values are arbitrary, O(1) and distinct.
struct ElasticStep {
  Matrix displacement_gradient = {
    { { 0.83, -0.41, 0.12 }, { 0.27, -0.66, 0.58 }, { -0.33, 0.19, 0.71 } }
  };
  Matrix velocity_gradient = {
    { { 1.9, -0.7, 0.4 }, { 2.3, 0.45, -1.1 }, { 0.6, -1.7, 0.85 } }
  };
  double deltat = 0.0137;
  std::array<double, number_of_sls> alpha = { 0.91, 0.67, 0.43 };
  std::array<double, number_of_sls> beta = { 0.04, 0.13, 0.21 };
  std::array<double, number_of_sls> gamma = { 0.05, 0.18, 0.30 };
  std::array<double, number_of_sls> mu_rate = { 1.1, 0.8, 0.5 };
  std::array<double, number_of_sls> kappa_rate = { 0.3, 0.2, 0.1 };
  MemoryVariables memory_variables = { { { 0.12, -0.05, 0.31 },
                                         { -0.17, 0.22, 0.06 },
                                         { -0.22, 0.08, 0.04 },
                                         { 0.09, -0.14, 0.25 },
                                         { 0.03, 0.18, -0.11 },
                                         { 0.15, 0.27, -0.09 } } };
  Stress stress = { 0.4, -0.3, 0.9, 0.25, -0.6, 0.35 };

  /// S_k = eps(u_k)
  Strain current_strain() const { return strain_of(displacement_gradient); }

  /// S_{k-1} = eps(u_k - dt v)
  Strain previous_strain() const {
    Matrix previous_gradient;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        previous_gradient[i][j] =
            displacement_gradient[i][j] - deltat * velocity_gradient[i][j];
    return strain_of(previous_gradient);
  }
};

Stress relaxed_stress(const ElasticStep &step, const MemoryVariables &memory) {
  std::array<double, 6> sums = {};
  for (int component = 0; component < 6; ++component)
    for (int j = 0; j < number_of_sls; ++j)
      sums[component] += memory[component][j];
  const double Rxx = sums[0], Ryy = sums[1], Rxy = sums[2], Rxz = sums[3],
               Ryz = sums[4], Rkappa = sums[5];
  return { step.stress[0] - Rxx - Rkappa,
           step.stress[1] - Ryy - Rkappa,
           step.stress[2] + Rxx + Ryy - Rkappa,
           step.stress[3] - Rxy,
           step.stress[4] - Rxz,
           step.stress[5] - Ryz };
}

/// Expected memory variables R_k in double precision.
MemoryVariables expected_memory_variables(const ElasticStep &step) {
  const Strain previous = step.previous_strain();
  const Strain current = step.current_strain();
  const double trace_previous = previous[0] + previous[1] + previous[2];
  const double trace_current = current[0] + current[1] + current[2];
  // Driving strain per memory variable: dev_xx, dev_yy, xy, xz, yz, trace
  const std::array<double, 6> driving_previous = {
    previous[0] - trace_previous / 3.0,
    previous[1] - trace_previous / 3.0,
    previous[3],
    previous[4],
    previous[5],
    trace_previous
  };
  const std::array<double, 6> driving_current = {
    current[0] - trace_current / 3.0,
    current[1] - trace_current / 3.0,
    current[3],
    current[4],
    current[5],
    trace_current
  };
  MemoryVariables expected;
  for (int component = 0; component < 6; ++component) {
    for (int j = 0; j < number_of_sls; ++j) {
      const double rate = component == 5 ? step.kappa_rate[j] : step.mu_rate[j];
      expected[component][j] =
          step.alpha[j] * step.memory_variables[component][j] +
          rate * (step.beta[j] * driving_previous[component] +
                  step.gamma[j] * driving_current[component]);
    }
  }
  return expected;
}

template <typename Mode>
ElasticGradient<Mode> gradient_of(const Matrix &matrix) {
  ElasticGradient<Mode> result;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      result.du(i, j) = static_cast<type_real>(matrix[i][j]);
  return result;
}

/// Value of one SIMD lane (or the scalar itself).
template <bool UseSIMD, typename DataType>
type_real lane(const DataType &value, const int lane_index) {
  if constexpr (UseSIMD) {
    return value[lane_index];
  } else {
    return value;
  }
}

/// State and stress after one step of the update under test.
template <typename Mode> struct ElasticResult {
  ElasticAttenuation<Mode> attenuation;
  ElasticStress<Mode> stress;
};

template <typename Mode, typename Function>
void for_each_memory_variable(ElasticAttenuation<Mode> &attenuation,
                              const Function &function) {
  function(0, attenuation.Rxx);
  function(1, attenuation.Ryy);
  function(2, attenuation.Rxy);
  function(3, attenuation.Rxz);
  function(4, attenuation.Ryz);
  function(5, attenuation.Rkappa);
}

/**
 * Run impl_apply_attenuation for @p step with @p Source. The strain slots are
 * loaded with @p stored_strain, which only the stored source may read.
 */
template <typename Mode, specfem::attenuation::StrainSource Source>
ElasticResult<Mode> run_elastic_step(const ElasticStep &step,
                                     const Strain &stored_strain) {
  ElasticResult<Mode> result;
  auto &attenuation = result.attenuation;
  for (int j = 0; j < number_of_sls; ++j) {
    attenuation.alpha_rk(j) = static_cast<type_real>(step.alpha[j]);
    attenuation.beta_rk(j) = static_cast<type_real>(step.beta[j]);
    attenuation.gamma_rk(j) = static_cast<type_real>(step.gamma[j]);
    attenuation.mu_relaxation_rate(j) = static_cast<type_real>(step.mu_rate[j]);
    attenuation.kappa_relaxation_rate(j) =
        static_cast<type_real>(step.kappa_rate[j]);
  }
  for_each_memory_variable<Mode>(
      attenuation, [&](const int component, auto &memory_variable) {
        for (int j = 0; j < number_of_sls; ++j)
          memory_variable(j) =
              static_cast<type_real>(step.memory_variables[component][j]);
      });
  attenuation.epsilon_xx = static_cast<type_real>(stored_strain[0]);
  attenuation.epsilon_yy = static_cast<type_real>(stored_strain[1]);
  attenuation.epsilon_zz = static_cast<type_real>(stored_strain[2]);
  attenuation.epsilon_xy = static_cast<type_real>(stored_strain[3]);
  attenuation.epsilon_xz = static_cast<type_real>(stored_strain[4]);
  attenuation.epsilon_yz = static_cast<type_real>(stored_strain[5]);

  // Voigt-like order xx, yy, zz, xy, xz, yz into the symmetric tensor
  constexpr int row[6] = { 0, 1, 2, 0, 0, 1 };
  constexpr int column[6] = { 0, 1, 2, 1, 2, 2 };
  for (int component = 0; component < 6; ++component) {
    const auto value = static_cast<type_real>(step.stress[component]);
    result.stress.T(row[component], column[component]) = value;
    result.stress.T(column[component], row[component]) = value;
  }

  const auto displacement_gradient =
      gradient_of<Mode>(step.displacement_gradient);
  const auto velocity_gradient = gradient_of<Mode>(step.velocity_gradient);
  using PackType = ElasticGradientPack<Mode, Source>;
  const PackType pack = [&]() {
    if constexpr (PackType::has_dv) {
      return PackType(displacement_gradient.du, velocity_gradient.du);
    } else {
      return PackType(displacement_gradient.du);
    }
  }();

  specfem::medium_physics::impl_apply_attenuation<ElasticTags<Mode>>(
      attenuation, result.stress, pack, static_cast<type_real>(step.deltat));
  return result;
}

template <typename Mode>
void expect_elastic_result(ElasticResult<Mode> result,
                           const MemoryVariables &expected_memory,
                           const Stress &expected_stress, const Strain &strain,
                           const std::string &label) {
  constexpr bool using_simd = Mode::using_simd;
  constexpr int lane_count =
      specfem::datatype::simd<type_real, using_simd>::size();
  constexpr const char *memory_names[6] = { "Rxx", "Ryy", "Rxy",
                                            "Rxz", "Ryz", "Rkappa" };
  constexpr int row[6] = { 0, 1, 2, 0, 0, 1 };
  constexpr int column[6] = { 0, 1, 2, 1, 2, 2 };
  auto &attenuation = result.attenuation;
  for (int lane_index = 0; lane_index < lane_count; ++lane_index) {
    for_each_memory_variable<Mode>(
        attenuation, [&](const int component, const auto &memory_variable) {
          for (int j = 0; j < number_of_sls; ++j)
            EXPECT_NEAR(lane<using_simd>(memory_variable(j), lane_index),
                        expected_memory[component][j], tolerance)
                << label << " " << memory_names[component] << "(" << j << ")";
        });
    for (int component = 0; component < 6; ++component) {
      EXPECT_NEAR(
          lane<using_simd>(result.stress.T(row[component], column[component]),
                           lane_index),
          expected_stress[component], tolerance)
          << label << " stress component " << component;
      EXPECT_NEAR(
          lane<using_simd>(result.stress.T(column[component], row[component]),
                           lane_index),
          expected_stress[component], tolerance)
          << label << " stress component " << component << " (transpose)";
    }
    const std::array<type_real, 6> stored = {
      lane<using_simd>(attenuation.epsilon_xx, lane_index),
      lane<using_simd>(attenuation.epsilon_yy, lane_index),
      lane<using_simd>(attenuation.epsilon_zz, lane_index),
      lane<using_simd>(attenuation.epsilon_xy, lane_index),
      lane<using_simd>(attenuation.epsilon_xz, lane_index),
      lane<using_simd>(attenuation.epsilon_yz, lane_index)
    };
    for (int component = 0; component < 6; ++component)
      EXPECT_NEAR(stored[component], strain[component], tolerance)
          << label << " strain component " << component;
  }
}

template <typename Mode>
class Dim3ElasticAttenuationStep : public ::testing::Test {};
TYPED_TEST_SUITE(Dim3ElasticAttenuationStep, ElementModes);

// S_k - S_{k-1} = dt eps(v): both sources give the same R_k and stress, the
// stress uses R_k (not R_{k-1}), and S_k is left in the strain slots.
TYPED_TEST(Dim3ElasticAttenuationStep, BothSourcesUpdateThenUse) {
  const ElasticStep step;
  const MemoryVariables expected_memory = expected_memory_variables(step);
  const Stress expected_stress = relaxed_stress(step, expected_memory);

  // The old use-then-update order would give a stress this far off.
  const Stress stale_stress = relaxed_stress(step, step.memory_variables);
  for (int component = 0; component < 6; ++component)
    ASSERT_GT(std::abs(stale_stress[component] - expected_stress[component]),
              100 * tolerance);

  const auto stored =
      run_elastic_step<TypeParam, specfem::attenuation::StrainSource::stored>(
          step, step.previous_strain());
  // The velocity-gradient source must ignore the strain slots.
  const Strain unused_strain = { 1e3, -2e3, 3e3, -4e3, 5e3, -6e3 };
  const auto velocity =
      run_elastic_step<TypeParam,
                       specfem::attenuation::StrainSource::velocity_gradient>(
          step, unused_strain);

  expect_elastic_result<TypeParam>(stored, expected_memory, expected_stress,
                                   step.current_strain(), "stored");
  expect_elastic_result<TypeParam>(velocity, expected_memory, expected_stress,
                                   step.current_strain(), "velocity_gradient");
}

// The stored source reads S_{k-1} from the strain slots: with a zero stored
// strain the beta term vanishes.
TYPED_TEST(Dim3ElasticAttenuationStep, StoredSourceReadsStoredStrain) {
  ElasticStep step;
  const Strain zero = {};
  // velocity_gradient = u_k / dt makes S_{k-1} = eps(0) = 0 in the reference
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      step.velocity_gradient[i][j] =
          step.displacement_gradient[i][j] / step.deltat;
  const MemoryVariables expected_memory = expected_memory_variables(step);
  const Stress expected_stress = relaxed_stress(step, expected_memory);

  ElasticStep constant_strain = step;
  for (auto &row : constant_strain.velocity_gradient)
    row.fill(0.0);
  const MemoryVariables constant_memory =
      expected_memory_variables(constant_strain);
  for (int j = 0; j < number_of_sls; ++j)
    ASSERT_GT(std::abs(constant_memory[0][j] - expected_memory[0][j]),
              100 * tolerance);

  expect_elastic_result<TypeParam>(
      run_elastic_step<TypeParam, specfem::attenuation::StrainSource::stored>(
          step, zero),
      expected_memory, expected_stress, step.current_strain(), "stored");
}

// beta = gamma = 0: pure decay R_k = alpha R_{k-1}, and the stress uses it.
TYPED_TEST(Dim3ElasticAttenuationStep, AlphaDecay) {
  ElasticStep step;
  step.beta.fill(0.0);
  step.gamma.fill(0.0);
  const MemoryVariables expected_memory = expected_memory_variables(step);
  for (int j = 0; j < number_of_sls; ++j)
    EXPECT_DOUBLE_EQ(expected_memory[0][j],
                     step.alpha[j] * step.memory_variables[0][j]);
  const Stress expected_stress = relaxed_stress(step, expected_memory);
  expect_elastic_result<TypeParam>(
      run_elastic_step<TypeParam, specfem::attenuation::StrainSource::stored>(
          step, step.previous_strain()),
      expected_memory, expected_stress, step.current_strain(), "stored");
  expect_elastic_result<TypeParam>(
      run_elastic_step<TypeParam,
                       specfem::attenuation::StrainSource::velocity_gradient>(
          step, step.previous_strain()),
      expected_memory, expected_stress, step.current_strain(),
      "velocity_gradient");
}

// impl_integrate_memory_variables alone: hand-computed single step.
// du = diag(3, 6, 9) + symmetric shear (xy=1, xz=2, yz=3), constant strain,
// alpha = beta = gamma = 0.5, rates = 1, R_{k-1} = 0:
//   trace = 18, dev_xx = 3 - 6 = -3, dev_yy = 6 - 6 = 0
//   Rxx = -3, Ryy = 0, Rxy = 1, Rxz = 2, Ryz = 3, Rkappa = 18
TEST(AttenuationIntegrate, Dim3Elastic_SingleStepRecurrence) {
  using Mode = ElementMode<specfem::element::property_tag::isotropic, false>;
  using Pack =
      ElasticGradientPack<Mode, specfem::attenuation::StrainSource::stored>;
  ElasticAttenuation<Mode> attenuation;
  for (int j = 0; j < number_of_sls; ++j) {
    attenuation.alpha_rk(j) = 0.5;
    attenuation.beta_rk(j) = 0.5;
    attenuation.gamma_rk(j) = 0.5;
    attenuation.mu_relaxation_rate(j) = 1.0;
    attenuation.kappa_relaxation_rate(j) = 1.0;
  }
  attenuation.epsilon_xx = 3.0;
  attenuation.epsilon_yy = 6.0;
  attenuation.epsilon_zz = 9.0;
  attenuation.epsilon_xy = 1.0;
  attenuation.epsilon_xz = 2.0;
  attenuation.epsilon_yz = 3.0;

  const auto displacement_gradient = gradient_of<Mode>(
      { { { 3.0, 1.0, 2.0 }, { 1.0, 6.0, 3.0 }, { 2.0, 3.0, 9.0 } } });

  specfem::medium_physics::impl_integrate_memory_variables<ElasticTags<Mode>>(
      attenuation, Pack(displacement_gradient.du), 1.0);

  for (int j = 0; j < number_of_sls; ++j) {
    EXPECT_NEAR(attenuation.Rxx(j), -3.0, 1e-6);
    EXPECT_NEAR(attenuation.Ryy(j), 0.0, 1e-6);
    EXPECT_NEAR(attenuation.Rxy(j), 1.0, 1e-6);
    EXPECT_NEAR(attenuation.Rxz(j), 2.0, 1e-6);
    EXPECT_NEAR(attenuation.Ryz(j), 3.0, 1e-6);
    EXPECT_NEAR(attenuation.Rkappa(j), 18.0, 1e-6);
  }
  EXPECT_NEAR(attenuation.epsilon_xx, 3.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_yy, 6.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_zz, 9.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_xy, 1.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_xz, 2.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_yz, 3.0, 1e-6);
}

} // namespace specfem::medium_physics::dim3_attenuation_test_impl
