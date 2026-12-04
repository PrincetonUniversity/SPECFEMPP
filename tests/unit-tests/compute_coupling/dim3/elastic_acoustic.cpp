#include "specfem/chunk_element/acceleration.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/point.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <ostream>
#include <string>

/**
 * @brief One pointwise elastic-acoustic coupling case in 3D.
 *
 * Self is the elastic (solid) side, which receives a vector acceleration from
 * the fluid side's scalar acceleration projected along the face normal.
 */
struct ElasticAcousticDim3TestParams {
  type_real face_factor;
  std::array<type_real, 3> normal;
  type_real acceleration;
  std::array<type_real, 3> expected_result;
  type_real tolerance;
  std::string name;
};

void PrintTo(const ElasticAcousticDim3TestParams &, std::ostream *os) {
  *os << "";
}

std::ostream &operator<<(std::ostream &os,
                         const ElasticAcousticDim3TestParams &params) {
  os << params.name;
  return os;
}

class ElasticAcousticDim3CouplingTest
    : public ::testing::TestWithParam<ElasticAcousticDim3TestParams> {};

TEST_P(ElasticAcousticDim3CouplingTest, CouplingCalculation) {
  const auto &params = GetParam();

  specfem::point::conforming_interface<
      specfem::element::dimension_tag::dim3,
      specfem::element_coupling::interface_tag::elastic_acoustic,
      specfem::element::boundary_tag::none>
      interface_data(params.face_factor,
                     { params.normal[0], params.normal[1], params.normal[2] });

  // Coupled field: scalar acceleration on the acoustic side.
  specfem::point::acceleration<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::acoustic, false>>
      coupled_field;
  coupled_field(0) = params.acceleration;

  // Self field: vector acceleration on the elastic side.
  specfem::point::acceleration<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic, false>>
      self_field;

  specfem::medium_physics::compute_coupling(interface_data, coupled_field,
                                            self_field);

  EXPECT_NEAR(self_field(0), params.expected_result[0], params.tolerance);
  EXPECT_NEAR(self_field(1), params.expected_result[1], params.tolerance);
  EXPECT_NEAR(self_field(2), params.expected_result[2], params.tolerance);
}

INSTANTIATE_TEST_SUITE_P(
    ElasticAcousticDim3Variations, ElasticAcousticDim3CouplingTest,
    ::testing::Values(
        ElasticAcousticDim3TestParams{ 1.5,               // face_factor
                                       { 0.8, 0.6, 0.0 }, // normal
                                       2.0,               // acceleration
                                       { 2.4, 1.8, 0.0 }, // 1.5 * n * 2.0
                                       1e-6,
                                       "BasicCouplingCalculation" },
        // CMB sense: the solid mantle sits above the fluid outer core, so the
        // solid element's outward normal on its bottom face points along -r.
        ElasticAcousticDim3TestParams{ 1.0,                // face_factor
                                       { 0.0, 0.0, -1.0 }, // normal
                                       3.0,                // acceleration
                                       { 0.0, 0.0, -3.0 },
                                       1e-6,
                                       "InwardRadialNormal" },
        // ICB sense: the solid inner core sits below the fluid, so the normal
        // reverses and so must every component of the coupling term.
        ElasticAcousticDim3TestParams{ 1.0,               // face_factor
                                       { 0.0, 0.0, 1.0 }, // normal
                                       3.0,               // acceleration
                                       { 0.0, 0.0, 3.0 },
                                       1e-6,
                                       "OutwardRadialNormalFlipsSign" },
        ElasticAcousticDim3TestParams{ 0.0,               // face_factor
                                       { 1.0, 0.0, 0.0 }, // normal
                                       3.0,               // acceleration
                                       { 0.0, 0.0, 0.0 },
                                       1e-12,
                                       "ZeroFaceFactorTest" },
        ElasticAcousticDim3TestParams{ 2.0,               // face_factor
                                       { 0.8, 0.6, 0.0 }, // normal
                                       0.0,               // acceleration
                                       { 0.0, 0.0, 0.0 },
                                       1e-12,
                                       "ZeroAccelerationTest" },
        // Fully oblique normal, so no component is spuriously ignored.
        ElasticAcousticDim3TestParams{ 2.0,                       // face_factor
                                       { 0.5, -0.5, 0.70710678 }, // normal
                                       4.0, // acceleration
                                       { 4.0, -4.0, 5.65685424 }, // 2.0 * n
                                                                  // * 4.0
                                       1e-5,
                                       "ObliqueNormalTest" }),
    [](const ::testing::TestParamInfo<ElasticAcousticDim3TestParams> &info)
        -> std::string { return info.param.name; });

namespace cowling_coupling_test_impl {
using dimension = specfem::element::dimension_tag;
using medium = specfem::element::medium_tag;
template <specfem::point::ConformingGravity Gravity>
using interface = specfem::point::conforming_interface<
    dimension::dim3, specfem::element_coupling::interface_tag::elastic_acoustic,
    specfem::element::boundary_tag::none, Gravity>;
using fluid = specfem::tags::Tags<dimension::dim3, medium::acoustic, false>;
using solid = specfem::tags::Tags<dimension::dim3, medium::elastic, false>;
using fluid_2d = specfem::tags::Tags<dimension::dim2, medium::acoustic, false>;
using fluid_a = specfem::point::acceleration<fluid>;
using solid_u = specfem::point::displacement<solid>;
using solid_a = specfem::point::acceleration<solid>;

using cowling_interface = interface<specfem::point::ConformingGravity::cowling>;
using geometry_interface = interface<specfem::point::ConformingGravity::none>;

template <typename Fluid, typename Displacement, typename Output,
          typename Interface = cowling_interface>
concept CanCouple = requires(const Interface &face, const Fluid &a,
                             const Displacement &u, Output &result) {
  specfem::medium_physics::compute_coupling(face, a, u, result);
};

static_assert(CanCouple<fluid_a, solid_u, solid_a>);
static_assert(!CanCouple<fluid_a, solid_u, solid_a, geometry_interface>);
static_assert(
    !CanCouple<specfem::point::acceleration<fluid_2d>, solid_u, solid_a>);
static_assert(!CanCouple<solid_a, solid_u, solid_a>);
static_assert(
    !CanCouple<specfem::point::displacement<fluid>, solid_u, solid_a>);
static_assert(
    !CanCouple<fluid_a, specfem::point::displacement<fluid>, solid_a>);
static_assert(!CanCouple<fluid_a, solid_a, solid_a>);
static_assert(!CanCouple<fluid_a, solid_u, fluid_a>);
static_assert(!CanCouple<fluid_a, solid_u, solid_u>);
using chunk_output =
    specfem::chunk_element::acceleration<1, 5, dimension::dim3, medium::elastic,
                                         false>;
static_assert(!CanCouple<fluid_a, solid_u, chunk_output>);
} // namespace cowling_coupling_test_impl

struct ElasticAcousticDim3CowlingTestParams {
  type_real face_factor;
  std::array<type_real, 3> normal;
  type_real pressure_density;
  type_real gravity_factor;
  type_real fluid_acceleration;
  std::array<type_real, 3> solid_displacement;
  std::array<type_real, 3> expected_result;
  type_real tolerance;
  std::string name;
};

void PrintTo(const ElasticAcousticDim3CowlingTestParams &, std::ostream *os) {
  *os << "";
}

std::ostream &operator<<(std::ostream &os,
                         const ElasticAcousticDim3CowlingTestParams &params) {
  os << params.name;
  return os;
}

class ElasticAcousticDim3CowlingCouplingTest
    : public ::testing::TestWithParam<ElasticAcousticDim3CowlingTestParams> {};

TEST_P(ElasticAcousticDim3CowlingCouplingTest, CowlingCouplingCalculation) {
  const auto &params = GetParam();

  cowling_coupling_test_impl::cowling_interface interface_data(
      params.face_factor,
      { params.normal[0], params.normal[1], params.normal[2] },
      params.pressure_density, params.gravity_factor);

  specfem::point::acceleration<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::acoustic, false>>
      coupled_field;
  coupled_field(0) = params.fluid_acceleration;

  specfem::point::displacement<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic, false>>
      self_displacement;
  self_displacement(0) = params.solid_displacement[0];
  self_displacement(1) = params.solid_displacement[1];
  self_displacement(2) = params.solid_displacement[2];

  specfem::point::acceleration<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::elastic, false>>
      self_field;

  specfem::medium_physics::compute_coupling(interface_data, coupled_field,
                                            self_displacement, self_field);

  EXPECT_TRUE(std::isfinite(self_field(0)));
  EXPECT_TRUE(std::isfinite(self_field(1)));
  EXPECT_TRUE(std::isfinite(self_field(2)));
  EXPECT_NEAR(self_field(0), params.expected_result[0], params.tolerance);
  EXPECT_NEAR(self_field(1), params.expected_result[1], params.tolerance);
  EXPECT_NEAR(self_field(2), params.expected_result[2], params.tolerance);

  // Even a configured interface must not change the legacy traction.
  specfem::medium_physics::compute_coupling(interface_data, coupled_field,
                                            self_field);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(self_field(i),
                params.face_factor * params.normal[i] *
                    params.fluid_acceleration,
                params.tolerance);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ElasticAcousticDim3CowlingVariations,
    ElasticAcousticDim3CowlingCouplingTest,
    ::testing::Values(
        // Non-gravity defaults (pressure_density=1, gravity_factor=0) must
        // ignore solid displacement and match the 3-arg overload.
        ElasticAcousticDim3CowlingTestParams{ 1.5,               // face_factor
                                              { 0.8, 0.6, 0.0 }, // normal
                                                                 // (unit)
                                              1.0, // pressure_density
                                              0.0, // gravity_factor
                                              2.0, // fluid_acceleration
                                              { 7.0, -3.0, 5.0 },
                                              { 2.4, 1.8, 0.0 },
                                              1e-6,
                                              "DefaultMatchesNonGravity" },
        // CMB with non-unit Jacobian-scaled normal: ||face_normal|| = 2.5,
        // unit_n = (0.6, -0.8, 0). u . unit_n = 0.6*2 - 0.8*(-1) = 2.0.
        // scalar = 9900 * 3 + (-100000) * 2 = -170300.
        // result = 0.5 * (1.5, -2.0, 0) * (-170300) = (-127725, 170300, 0).
        ElasticAcousticDim3CowlingTestParams{
            0.5,                // face_factor
            { 1.5, -2.0, 0.0 }, // J2D * unit_n (J2D = 2.5)
            9900.0,             // rho_top_oc
            -100000.0,          // +rho_top_oc * minus_g_cmb (< 0)
            3.0,                // fluid_acceleration
            { 2.0, -1.0, 4.0 }, // solid_displacement
            { -127725.0, 170300.0, 0.0 },
            1e-1,
            "CMBNormalizesFaceNormalForProjection" },
        // ICB with opposite gravity_factor sign (-rho_bottom_oc * minus_g_icb >
        // 0) and outward radial normal (0, 0, 2.0), unit_n = (0, 0, 1).
        // u . unit_n = -1.5. scalar = 12000 * 0.5 + 50000 * (-1.5) = -69000.
        // result = 1.0 * (0, 0, 2.0) * (-69000) = (0, 0, -138000).
        ElasticAcousticDim3CowlingTestParams{
            1.0,                // face_factor
            { 0.0, 0.0, 2.0 },  // J2D * unit_n (J2D = 2.0)
            12000.0,            // rho_bottom_oc
            50000.0,            // -rho_bottom_oc * minus_g_icb (> 0)
            0.5,                // fluid_acceleration
            { 3.0, 4.0, -1.5 }, // solid_displacement
            { 0.0, 0.0, -138000.0 },
            1e-1,
            "ICBPositiveGravityFactor" },
        // Tangential solid displacement contributes zero gravity restoring
        // force (u . unit_n = 0).
        ElasticAcousticDim3CowlingTestParams{
            2.0,                // face_factor
            { 0.0, 0.0, -3.0 }, // J2D = 3.0
            9900.0,             // rho_top_oc
            -100000.0,          // gravity_factor
            1.5,                // fluid_acceleration
            { 5.0, -7.0, 0.0 }, // tangential to (0, 0, -1)
            { 0.0, 0.0, -89100.0 },
            1e-1,
            "TangentialDisplacementZeroGravity" },
        // Zero face_normal must not divide by zero or produce NaN.
        ElasticAcousticDim3CowlingTestParams{
            1.0,               // face_factor
            { 0.0, 0.0, 0.0 }, // zero normal
            9900.0,            // pressure_density
            -100000.0,         // gravity_factor
            2.0,               // fluid_acceleration
            { 1.0, 2.0, 3.0 }, // solid_displacement
            { 0.0, 0.0, 0.0 },
            1e-12,
            "ZeroNormalGuardNoNaN" }),
    [](const ::testing::TestParamInfo<ElasticAcousticDim3CowlingTestParams>
           &info) -> std::string { return info.param.name; });
