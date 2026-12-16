#include "specfem/attenuation/strain_source.hpp"
#include "specfem/enums.hpp"
#include "specfem/medium/dim2/elastic/isotropic/attenuation.hpp"
#include "specfem/point.hpp"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <type_traits>

// N_SLS = 3 (specfem::constants::N_SLS)
// Tags: dim2, elastic_psv, isotropic, constant_isotropic
// T layout: T(0,0)=sigma_xx, T(0,1)=T(1,0)=sigma_xz, T(1,1)=sigma_zz

namespace specfem::medium_physics::dim2_attenuation_test_impl {

// -------------------------------------------------------------------------
// impl_add_relaxation_to_stress — dim2 PSV
// -------------------------------------------------------------------------

TEST(AttenuationRelaxation, Dim2PSV_ZeroMemoryVariables) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                          specfem::element::medium_tag::elastic_psv,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  // Default-constructed attenuation: all R = 0
  AttType att;

  StressType stress;
  stress.T(0, 0) = 1.0;
  stress.T(0, 1) = 2.0;
  stress.T(1, 0) = 2.0;
  stress.T(1, 1) = 3.0;

  StressType expected = stress;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim2PSV_PureDeviatoric) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                          specfem::element::medium_tag::elastic_psv,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 1.0;
    att.Rxz(j) = 0.0;
    att.Rkappa(j) = 0.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(1, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // R_xx_sum = 3, R_kappa_sum = 0
  // T(0,0) -= 3 + 0 = -3
  // T(1,1) += 3 - 0 = +3
  StressType expected;
  expected.T(0, 0) = -3.0;
  expected.T(0, 1) = 0.0;
  expected.T(1, 0) = 0.0;
  expected.T(1, 1) = 3.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim2PSV_PureVolumetric) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                          specfem::element::medium_tag::elastic_psv,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 0.0;
    att.Rxz(j) = 0.0;
    att.Rkappa(j) = 1.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(1, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // R_xx_sum = 0, R_kappa_sum = 3
  // T(0,0) -= 0 + 3 = -3
  // T(1,1) += 0 - 3 = -3
  StressType expected;
  expected.T(0, 0) = -3.0;
  expected.T(0, 1) = 0.0;
  expected.T(1, 0) = 0.0;
  expected.T(1, 1) = -3.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim2PSV_PureShear) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                          specfem::element::medium_tag::elastic_psv,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 0.0;
    att.Rxz(j) = 1.0;
    att.Rkappa(j) = 0.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.0;
  stress.T(0, 1) = 0.0;
  stress.T(1, 0) = 0.0;
  stress.T(1, 1) = 0.0;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // R_xz_sum = 3; normal stress unchanged, shear -= 3
  StressType expected;
  expected.T(0, 0) = 0.0;
  expected.T(0, 1) = -3.0;
  expected.T(1, 0) = -3.0;
  expected.T(1, 1) = 0.0;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

TEST(AttenuationRelaxation, Dim2PSV_AllNonzero) {
  using Tags =
      specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                          specfem::element::medium_tag::elastic_psv,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::constant_isotropic,
                          false>;

  using AttType = specfem::point::attenuation<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::elastic_psv,
      specfem::element::attenuation_tag::constant_isotropic, false>;
  using StressType = specfem::point::stress<Tags>;

  constexpr int N = specfem::constants::N_SLS; // 3

  // Rxx(j)=1, Rxz(j)=2, Rkappa(j)=3 for all j
  // Sums: R_xx_sum=3, R_xz_sum=6, R_kappa_sum=9
  AttType att;
  for (int j = 0; j < N; ++j) {
    att.Rxx(j) = 1.0;
    att.Rxz(j) = 2.0;
    att.Rkappa(j) = 3.0;
  }

  StressType stress;
  stress.T(0, 0) = 0.5;
  stress.T(0, 1) = 0.5;
  stress.T(1, 0) = 0.5;
  stress.T(1, 1) = 0.5;

  specfem::medium_physics::impl_add_relaxation_to_stress<Tags>(att, stress);

  // T(0,0) = 0.5 - (3 + 9) = 0.5 - 12 = -11.5
  // T(1,1) = 0.5 + (3 - 9) = 0.5 - 6  = -5.5
  // T(0,1) = T(1,0) = 0.5 - 6 = -5.5
  StressType expected;
  expected.T(0, 0) = -11.5;
  expected.T(0, 1) = -5.5;
  expected.T(1, 0) = -5.5;
  expected.T(1, 1) = -5.5;

  std::ostringstream msg;
  msg << "Computed: " << stress.print() << "\nExpected: " << expected.print();
  EXPECT_TRUE(stress == expected) << msg.str();
}

// -------------------------------------------------------------------------
// impl_integrate_memory_variables / impl_apply_attenuation — dim2 PSV
//
// Both previous-strain sources are instantiated in this binary: the stored
// source (GradientPack<T>) and the velocity-gradient source
// (GradientPack<T, T>), each with and without SIMD.
// -------------------------------------------------------------------------

template <bool UseSIMD> struct SimdMode {
  static constexpr bool value = UseSIMD;
};

using SimdModes = ::testing::Types<SimdMode<false>, SimdMode<true>>;

template <bool UseSIMD>
using PSVTags =
    specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                        specfem::element::medium_tag::elastic_psv,
                        specfem::element::property_tag::isotropic,
                        specfem::element::attenuation_tag::constant_isotropic,
                        UseSIMD>;

template <bool UseSIMD>
using PSVAttenuation = specfem::point::attenuation<
    specfem::element::dimension_tag::dim2,
    specfem::element::medium_tag::elastic_psv,
    specfem::element::attenuation_tag::constant_isotropic, UseSIMD>;

template <bool UseSIMD>
using PSVGradient = specfem::point::field_derivatives<PSVTags<UseSIMD>>;

template <bool UseSIMD>
using PSVStress = specfem::point::stress<PSVTags<UseSIMD>>;

/// Gradient pack type that selects @p Source in the attenuation update.
template <bool UseSIMD, specfem::attenuation::StrainSource Source>
using PSVGradientPack = std::conditional_t<
    Source == specfem::attenuation::StrainSource::stored,
    specfem::point::GradientPack<typename PSVGradient<UseSIMD>::value_type>,
    specfem::point::GradientPack<typename PSVGradient<UseSIMD>::value_type,
                                 typename PSVGradient<UseSIMD>::value_type>>;

constexpr int number_of_sls = specfem::constants::N_SLS;

/// Absolute tolerance for O(1) inputs: a few hundred ulp of type_real.
constexpr type_real tolerance =
    std::is_same_v<type_real, float> ? type_real(2e-5) : type_real(1e-12);

/// Symmetrised strain in double precision, independent of the code under test.
struct PSVStrain {
  double xx;
  double zz;
  double xz;
};

PSVStrain psv_strain(const std::array<std::array<double, 2>, 2> &gradient) {
  return { gradient[0][0], gradient[1][1],
           0.5 * (gradient[0][1] + gradient[1][0]) };
}

/// Inputs of one attenuation step. Values are arbitrary, O(1) and distinct.
struct PSVStep {
  std::array<std::array<double, 2>, 2> displacement_gradient = {
    { { 0.83, -0.41 }, { 0.27, -0.66 } }
  };
  std::array<std::array<double, 2>, 2> velocity_gradient = {
    { { 1.9, -0.7 }, { 2.3, 0.45 } }
  };
  double deltat = 0.0137;
  std::array<double, number_of_sls> alpha = { 0.91, 0.67, 0.43 };
  std::array<double, number_of_sls> beta = { 0.04, 0.13, 0.21 };
  std::array<double, number_of_sls> gamma = { 0.05, 0.18, 0.30 };
  std::array<double, number_of_sls> mu_rate = { 1.1, 0.8, 0.5 };
  std::array<double, number_of_sls> kappa_rate = { 0.3, 0.2, 0.1 };
  std::array<double, number_of_sls> Rxx = { 0.12, -0.05, 0.31 };
  std::array<double, number_of_sls> Rxz = { -0.22, 0.08, 0.04 };
  std::array<double, number_of_sls> Rkappa = { 0.15, 0.27, -0.09 };
  std::array<double, 3> stress = { 0.4, -0.3, 0.9 }; ///< xx, xz, zz

  /// S_k = eps(u_k)
  PSVStrain current_strain() const { return psv_strain(displacement_gradient); }

  /// S_{k-1} = eps(u_k - dt v)
  PSVStrain previous_strain() const {
    std::array<std::array<double, 2>, 2> previous_gradient;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        previous_gradient[i][j] =
            displacement_gradient[i][j] - deltat * velocity_gradient[i][j];
    return psv_strain(previous_gradient);
  }
};

/// Expected memory variables R_k and stress in double precision.
struct PSVExpected {
  std::array<double, number_of_sls> Rxx;
  std::array<double, number_of_sls> Rxz;
  std::array<double, number_of_sls> Rkappa;
  std::array<double, 3> stress; ///< xx, xz, zz
};

std::array<double, 3>
psv_relaxed_stress(const PSVStep &step,
                   const std::array<double, number_of_sls> &Rxx,
                   const std::array<double, number_of_sls> &Rxz,
                   const std::array<double, number_of_sls> &Rkappa) {
  double Rxx_sum = 0, Rxz_sum = 0, Rkappa_sum = 0;
  for (int j = 0; j < number_of_sls; ++j) {
    Rxx_sum += Rxx[j];
    Rxz_sum += Rxz[j];
    Rkappa_sum += Rkappa[j];
  }
  return { step.stress[0] - Rxx_sum - Rkappa_sum, step.stress[1] - Rxz_sum,
           step.stress[2] + Rxx_sum - Rkappa_sum };
}

PSVExpected psv_expected(const PSVStep &step) {
  const PSVStrain previous = step.previous_strain();
  const PSVStrain current = step.current_strain();
  const double trace_previous = previous.xx + previous.zz;
  const double trace_current = current.xx + current.zz;
  const double deviator_xx_previous = previous.xx - trace_previous / 3.0;
  const double deviator_xx_current = current.xx - trace_current / 3.0;
  PSVExpected expected;
  for (int j = 0; j < number_of_sls; ++j) {
    expected.Rxx[j] = step.alpha[j] * step.Rxx[j] +
                      step.mu_rate[j] * (step.beta[j] * deviator_xx_previous +
                                         step.gamma[j] * deviator_xx_current);
    expected.Rxz[j] = step.alpha[j] * step.Rxz[j] +
                      step.mu_rate[j] * (step.beta[j] * previous.xz +
                                         step.gamma[j] * current.xz);
    expected.Rkappa[j] = step.alpha[j] * step.Rkappa[j] +
                         step.kappa_rate[j] * (step.beta[j] * trace_previous +
                                               step.gamma[j] * trace_current);
  }
  expected.stress =
      psv_relaxed_stress(step, expected.Rxx, expected.Rxz, expected.Rkappa);
  return expected;
}

template <bool UseSIMD>
PSVGradient<UseSIMD>
psv_gradient(const std::array<std::array<double, 2>, 2> &gradient) {
  PSVGradient<UseSIMD> result;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      result.du(i, j) = static_cast<type_real>(gradient[i][j]);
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

template <bool UseSIMD> constexpr int lane_count() {
  return specfem::datatype::simd<type_real, UseSIMD>::size();
}

/// State and stress after one step of the update under test.
template <bool UseSIMD> struct PSVResult {
  PSVAttenuation<UseSIMD> attenuation;
  PSVStress<UseSIMD> stress;
};

/**
 * Run impl_apply_attenuation for @p step with @p Source. The strain slots are
 * loaded with @p stored_strain, which only the stored source may read.
 */
template <bool UseSIMD, specfem::attenuation::StrainSource Source>
PSVResult<UseSIMD> run_psv_step(const PSVStep &step,
                                const PSVStrain &stored_strain) {
  PSVResult<UseSIMD> result;
  auto &attenuation = result.attenuation;
  for (int j = 0; j < number_of_sls; ++j) {
    attenuation.alpha_rk(j) = static_cast<type_real>(step.alpha[j]);
    attenuation.beta_rk(j) = static_cast<type_real>(step.beta[j]);
    attenuation.gamma_rk(j) = static_cast<type_real>(step.gamma[j]);
    attenuation.mu_relaxation_rate(j) = static_cast<type_real>(step.mu_rate[j]);
    attenuation.kappa_relaxation_rate(j) =
        static_cast<type_real>(step.kappa_rate[j]);
    attenuation.Rxx(j) = static_cast<type_real>(step.Rxx[j]);
    attenuation.Rxz(j) = static_cast<type_real>(step.Rxz[j]);
    attenuation.Rkappa(j) = static_cast<type_real>(step.Rkappa[j]);
  }
  attenuation.epsilon_xx = static_cast<type_real>(stored_strain.xx);
  attenuation.epsilon_zz = static_cast<type_real>(stored_strain.zz);
  attenuation.epsilon_xz = static_cast<type_real>(stored_strain.xz);

  result.stress.T(0, 0) = static_cast<type_real>(step.stress[0]);
  result.stress.T(0, 1) = static_cast<type_real>(step.stress[1]);
  result.stress.T(1, 0) = static_cast<type_real>(step.stress[1]);
  result.stress.T(1, 1) = static_cast<type_real>(step.stress[2]);

  const auto displacement_gradient =
      psv_gradient<UseSIMD>(step.displacement_gradient);
  const auto velocity_gradient = psv_gradient<UseSIMD>(step.velocity_gradient);
  using PackType = PSVGradientPack<UseSIMD, Source>;
  const PackType pack = [&]() {
    if constexpr (PackType::has_dv) {
      return PackType(displacement_gradient.du, velocity_gradient.du);
    } else {
      return PackType(displacement_gradient.du);
    }
  }();

  specfem::medium_physics::impl_apply_attenuation<PSVTags<UseSIMD>>(
      attenuation, result.stress, pack, static_cast<type_real>(step.deltat));
  return result;
}

template <bool UseSIMD>
void expect_psv_result(const PSVResult<UseSIMD> &result,
                       const PSVExpected &expected, const PSVStrain &strain,
                       const std::string &label) {
  for (int lane_index = 0; lane_index < lane_count<UseSIMD>(); ++lane_index) {
    const auto &attenuation = result.attenuation;
    for (int j = 0; j < number_of_sls; ++j) {
      EXPECT_NEAR(lane<UseSIMD>(attenuation.Rxx(j), lane_index),
                  expected.Rxx[j], tolerance)
          << label << " Rxx(" << j << ")";
      EXPECT_NEAR(lane<UseSIMD>(attenuation.Rxz(j), lane_index),
                  expected.Rxz[j], tolerance)
          << label << " Rxz(" << j << ")";
      EXPECT_NEAR(lane<UseSIMD>(attenuation.Rkappa(j), lane_index),
                  expected.Rkappa[j], tolerance)
          << label << " Rkappa(" << j << ")";
    }
    EXPECT_NEAR(lane<UseSIMD>(result.stress.T(0, 0), lane_index),
                expected.stress[0], tolerance)
        << label << " sigma_xx";
    EXPECT_NEAR(lane<UseSIMD>(result.stress.T(0, 1), lane_index),
                expected.stress[1], tolerance)
        << label << " sigma_xz";
    EXPECT_NEAR(lane<UseSIMD>(result.stress.T(1, 0), lane_index),
                expected.stress[1], tolerance)
        << label << " sigma_zx";
    EXPECT_NEAR(lane<UseSIMD>(result.stress.T(1, 1), lane_index),
                expected.stress[2], tolerance)
        << label << " sigma_zz";
    EXPECT_NEAR(lane<UseSIMD>(attenuation.epsilon_xx, lane_index), strain.xx,
                tolerance)
        << label << " epsilon_xx";
    EXPECT_NEAR(lane<UseSIMD>(attenuation.epsilon_zz, lane_index), strain.zz,
                tolerance)
        << label << " epsilon_zz";
    EXPECT_NEAR(lane<UseSIMD>(attenuation.epsilon_xz, lane_index), strain.xz,
                tolerance)
        << label << " epsilon_xz";
  }
}

template <typename Mode>
class Dim2PSVAttenuationStep : public ::testing::Test {};
TYPED_TEST_SUITE(Dim2PSVAttenuationStep, SimdModes);

// S_k - S_{k-1} = dt eps(v): both sources give the same R_k and stress, the
// stress uses R_k (not R_{k-1}), and S_k is left in the strain slots.
TYPED_TEST(Dim2PSVAttenuationStep, BothSourcesUpdateThenUse) {
  constexpr bool using_simd = TypeParam::value;
  const PSVStep step;
  const PSVExpected expected = psv_expected(step);

  // The old use-then-update order would give a stress this far off.
  const auto stale_stress =
      psv_relaxed_stress(step, step.Rxx, step.Rxz, step.Rkappa);
  for (int component = 0; component < 3; ++component)
    ASSERT_GT(std::abs(stale_stress[component] - expected.stress[component]),
              100 * tolerance);

  const auto stored =
      run_psv_step<using_simd, specfem::attenuation::StrainSource::stored>(
          step, step.previous_strain());
  // The velocity-gradient source must ignore the strain slots.
  const PSVStrain unused_strain = { 1e3, -2e3, 3e3 };
  const auto velocity =
      run_psv_step<using_simd,
                   specfem::attenuation::StrainSource::velocity_gradient>(
          step, unused_strain);

  expect_psv_result<using_simd>(stored, expected, step.current_strain(),
                                "stored");
  expect_psv_result<using_simd>(velocity, expected, step.current_strain(),
                                "velocity_gradient");
}

// The stored source reads S_{k-1} from the strain slots: a different stored
// strain changes R_k exactly as the recurrence predicts.
TYPED_TEST(Dim2PSVAttenuationStep, StoredSourceReadsStoredStrain) {
  constexpr bool using_simd = TypeParam::value;
  PSVStep step;
  // Zero velocity gradient: S_{k-1} = S_k for the reference...
  for (auto &row : step.velocity_gradient)
    row.fill(0.0);
  const PSVExpected unchanged_strain = psv_expected(step);
  // ...while the stored strain is zero, so the beta term vanishes.
  const auto stored =
      run_psv_step<using_simd, specfem::attenuation::StrainSource::stored>(
          step, PSVStrain{ 0.0, 0.0, 0.0 });

  const PSVStrain current = step.current_strain();
  const double trace = current.xx + current.zz;
  const double deviator_xx = current.xx - trace / 3.0;
  for (int lane_index = 0; lane_index < lane_count<using_simd>();
       ++lane_index) {
    for (int j = 0; j < number_of_sls; ++j) {
      const double expected_Rxx = step.alpha[j] * step.Rxx[j] +
                                  step.mu_rate[j] * step.gamma[j] * deviator_xx;
      EXPECT_NEAR(lane<using_simd>(stored.attenuation.Rxx(j), lane_index),
                  expected_Rxx, tolerance);
      EXPECT_GT(std::abs(expected_Rxx - unchanged_strain.Rxx[j]),
                100 * tolerance);
    }
  }
}

// Zero gradients and zero state stay zero for both sources.
TYPED_TEST(Dim2PSVAttenuationStep, ZeroStateStaysZero) {
  constexpr bool using_simd = TypeParam::value;
  PSVStep step;
  for (auto &row : step.displacement_gradient)
    row.fill(0.0);
  for (auto &row : step.velocity_gradient)
    row.fill(0.0);
  step.Rxx.fill(0.0);
  step.Rxz.fill(0.0);
  step.Rkappa.fill(0.0);
  step.stress.fill(0.0);
  const PSVExpected expected = psv_expected(step);
  const PSVStrain zero = { 0.0, 0.0, 0.0 };
  expect_psv_result<using_simd>(
      run_psv_step<using_simd, specfem::attenuation::StrainSource::stored>(
          step, zero),
      expected, zero, "stored");
  expect_psv_result<using_simd>(
      run_psv_step<using_simd,
                   specfem::attenuation::StrainSource::velocity_gradient>(step,
                                                                          zero),
      expected, zero, "velocity_gradient");
}

// beta = gamma = 0: pure decay R_k = alpha R_{k-1}, and the stress uses it.
TYPED_TEST(Dim2PSVAttenuationStep, AlphaDecay) {
  constexpr bool using_simd = TypeParam::value;
  PSVStep step;
  step.beta.fill(0.0);
  step.gamma.fill(0.0);
  const PSVExpected expected = psv_expected(step);
  for (int j = 0; j < number_of_sls; ++j)
    EXPECT_DOUBLE_EQ(expected.Rxx[j], step.alpha[j] * step.Rxx[j]);
  expect_psv_result<using_simd>(
      run_psv_step<using_simd, specfem::attenuation::StrainSource::stored>(
          step, step.previous_strain()),
      expected, step.current_strain(), "stored");
  expect_psv_result<using_simd>(
      run_psv_step<using_simd,
                   specfem::attenuation::StrainSource::velocity_gradient>(
          step, step.previous_strain()),
      expected, step.current_strain(), "velocity_gradient");
}

// impl_integrate_memory_variables alone: hand-computed single step.
// du(0,0) = du(1,1) = 3, du(0,1) = du(1,0) = 2, constant strain (dv = 0),
// alpha = beta = gamma = 0.5, rates = 1, R_{k-1} = 0:
//   trace = 6, deviator_xx = 3 - 6/3 = 1, epsilon_xz = 2
//   Rxx = 0.5 + 0.5 = 1, Rxz = 1 + 1 = 2, Rkappa = 3 + 3 = 6
TEST(AttenuationIntegrate, Dim2PSV_SingleStepRecurrence) {
  using Tags = PSVTags<false>;
  using Pack =
      PSVGradientPack<false, specfem::attenuation::StrainSource::stored>;
  PSVAttenuation<false> attenuation;
  for (int j = 0; j < number_of_sls; ++j) {
    attenuation.alpha_rk(j) = 0.5;
    attenuation.beta_rk(j) = 0.5;
    attenuation.gamma_rk(j) = 0.5;
    attenuation.mu_relaxation_rate(j) = 1.0;
    attenuation.kappa_relaxation_rate(j) = 1.0;
  }
  attenuation.epsilon_xx = 3.0;
  attenuation.epsilon_zz = 3.0;
  attenuation.epsilon_xz = 2.0;

  PSVGradient<false> displacement_gradient;
  displacement_gradient.du(0, 0) = 3.0;
  displacement_gradient.du(1, 1) = 3.0;
  displacement_gradient.du(0, 1) = 2.0;
  displacement_gradient.du(1, 0) = 2.0;

  specfem::medium_physics::impl_integrate_memory_variables<Tags>(
      attenuation, Pack(displacement_gradient.du), 1.0);

  for (int j = 0; j < number_of_sls; ++j) {
    EXPECT_NEAR(attenuation.Rxx(j), 1.0, 1e-6);
    EXPECT_NEAR(attenuation.Rxz(j), 2.0, 1e-6);
    EXPECT_NEAR(attenuation.Rkappa(j), 6.0, 1e-6);
  }
  EXPECT_NEAR(attenuation.epsilon_xx, 3.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_zz, 3.0, 1e-6);
  EXPECT_NEAR(attenuation.epsilon_xz, 2.0, 1e-6);
}

} // namespace specfem::medium_physics::dim2_attenuation_test_impl
