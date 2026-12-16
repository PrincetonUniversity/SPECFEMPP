#include "specfem/chunk_element/acceleration.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/point.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <ostream>
#include <string>
#include <type_traits>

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

namespace elastic_acoustic_dim3_coupling_test {

using Attributes = specfem::element_coupling::attributes<
    specfem::element::dimension_tag::dim3,
    specfem::element_coupling::interface_tag::elastic_acoustic>;
using AcousticTags =
    specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                        specfem::element::medium_tag::acoustic, false>;
constexpr auto weakly_conforming =
    specfem::element_connections::type::weakly_conforming;

static_assert(
    Attributes::coupled_data_class(specfem::simulation::field_type::forward) ==
    specfem::data_access::DataClassType::acceleration);
static_assert(
    Attributes::coupled_data_class(specfem::simulation::field_type::backward) ==
    specfem::data_access::DataClassType::acceleration);
static_assert(
    Attributes::coupled_data_class(specfem::simulation::field_type::buffer) ==
    specfem::data_access::DataClassType::acceleration);
static_assert(
    Attributes::coupled_data_class(specfem::simulation::field_type::adjoint) ==
    specfem::data_access::DataClassType::displacement);
static_assert(std::is_same_v<
              Attributes::coupled_field_t<
                  weakly_conforming, specfem::simulation::field_type::forward>,
              specfem::point::acceleration<AcousticTags>>);
static_assert(std::is_same_v<
              Attributes::coupled_field_t<
                  weakly_conforming, specfem::simulation::field_type::backward>,
              specfem::point::acceleration<AcousticTags>>);
static_assert(std::is_same_v<
              Attributes::coupled_field_t<
                  weakly_conforming, specfem::simulation::field_type::adjoint>,
              specfem::point::displacement<AcousticTags>>);

} // namespace elastic_acoustic_dim3_coupling_test

class ElasticAcousticDim3AdjointCouplingTest
    : public ::testing::TestWithParam<ElasticAcousticDim3TestParams> {};

// Adjoint field: the coupled value is the adjoint potential, and the term
// changes sign, a = -factor * n * potential.
TEST_P(ElasticAcousticDim3AdjointCouplingTest, CouplingCalculation) {
  const auto &params = GetParam();

  specfem::point::conforming_interface<
      specfem::element::dimension_tag::dim3,
      specfem::element_coupling::interface_tag::elastic_acoustic,
      specfem::element::boundary_tag::none>
      interface_data(params.face_factor,
                     { params.normal[0], params.normal[1], params.normal[2] });

  specfem::point::displacement<
      specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                          specfem::element::medium_tag::acoustic, false>>
      coupled_field;
  coupled_field(0) = params.acceleration;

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
    ElasticAcousticDim3AdjointVariations,
    ElasticAcousticDim3AdjointCouplingTest,
    ::testing::Values(
        ElasticAcousticDim3TestParams{ 1.5,                 // face_factor
                                       { 0.8, 0.6, 0.0 },   // normal
                                       2.0,                 // potential
                                       { -2.4, -1.8, 0.0 }, // -1.5 * n * 2.0
                                       1e-6,
                                       "BasicCouplingCalculation" },
        ElasticAcousticDim3TestParams{ 2.0,                       // face_factor
                                       { 0.5, -0.5, 0.70710678 }, // normal
                                       4.0,                       // potential
                                       { -4.0, 4.0, -5.65685424 }, // -2.0 * n
                                                                   // * 4.0
                                       1e-5,
                                       "ObliqueNormalTest" },
        ElasticAcousticDim3TestParams{ 2.0,               // face_factor
                                       { 0.8, 0.6, 0.0 }, // normal
                                       0.0,               // potential
                                       { 0.0, 0.0, 0.0 },
                                       1e-12,
                                       "ZeroPotentialTest" }),
    [](const ::testing::TestParamInfo<ElasticAcousticDim3TestParams> &info)
        -> std::string { return info.param.name; });

namespace cowling_coupling_test_impl {
using dimension = specfem::element::dimension_tag;
using medium = specfem::element::medium_tag;
using gravity = specfem::element::gravity_tag;
template <specfem::element_coupling::interface_tag InterfaceTag,
          gravity GravityTag>
using interface =
    specfem::point::conforming_interface<dimension::dim3, InterfaceTag,
                                         specfem::element::boundary_tag::none,
                                         GravityTag>;
using cowling_interface =
    interface<specfem::element_coupling::interface_tag::elastic_acoustic,
              gravity::cowling>;
using solid_receiver_interface =
    interface<specfem::element_coupling::interface_tag::elastic_acoustic,
              gravity::none>;
using fluid_receiver_interface =
    interface<specfem::element_coupling::interface_tag::acoustic_elastic,
              gravity::cowling>;
using fluid = specfem::tags::Tags<dimension::dim3, medium::acoustic, false>;
using solid = specfem::tags::Tags<dimension::dim3, medium::elastic, false>;
using solid_u = specfem::point::displacement<solid>;
using solid_a = specfem::point::acceleration<solid>;
using fluid_u = specfem::point::displacement<fluid>;
using fluid_a = specfem::point::acceleration<fluid>;

template <typename Interface, typename Displacement, typename Output>
concept CanCoupleGravity =
    requires(const Interface &face, const Displacement &u, Output &result) {
      specfem::medium_physics::compute_gravity_coupling(face, u, result);
    };

static_assert(CanCoupleGravity<cowling_interface, solid_u, solid_a>);
// Points without gravity data resolve to a no-op.
static_assert(CanCoupleGravity<solid_receiver_interface, solid_u, solid_a>);
static_assert(CanCoupleGravity<fluid_receiver_interface, fluid_u, fluid_a>);

// Only the solid side of a Cowling face carries gravity data.
static_assert(cowling_interface::gravity_type::is_enabled);
static_assert(!solid_receiver_interface::gravity_type::is_enabled);
static_assert(!fluid_receiver_interface::gravity_type::is_enabled);
} // namespace cowling_coupling_test_impl

struct ElasticAcousticDim3CowlingTestParams {
  type_real face_factor;
  std::array<type_real, 3> normal;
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
      params.gravity_factor);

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
                                            self_field);
  specfem::medium_physics::compute_gravity_coupling(
      interface_data, self_displacement, self_field);

  EXPECT_TRUE(std::isfinite(self_field(0)));
  EXPECT_TRUE(std::isfinite(self_field(1)));
  EXPECT_TRUE(std::isfinite(self_field(2)));
  EXPECT_NEAR(self_field(0), params.expected_result[0], params.tolerance);
  EXPECT_NEAR(self_field(1), params.expected_result[1], params.tolerance);
  EXPECT_NEAR(self_field(2), params.expected_result[2], params.tolerance);

  // A face without gravity keeps the traction of the fluid pressure alone.
  const cowling_coupling_test_impl::solid_receiver_interface geometry_only(
      params.face_factor,
      { params.normal[0], params.normal[1], params.normal[2] });
  decltype(self_field) geometry_only_field;
  specfem::medium_physics::compute_coupling(geometry_only, coupled_field,
                                            geometry_only_field);
  specfem::medium_physics::compute_gravity_coupling(
      geometry_only, self_displacement, geometry_only_field);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(geometry_only_field(i),
                params.face_factor * params.normal[i] *
                    params.fluid_acceleration,
                params.tolerance);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ElasticAcousticDim3CowlingVariations,
    ElasticAcousticDim3CowlingCouplingTest,
    ::testing::Values(
        // A zero factor must ignore the solid displacement and match the
        // traction of a face without gravity.
        ElasticAcousticDim3CowlingTestParams{ 1.5,               // face_factor
                                              { 0.8, 0.6, 0.0 }, // normal
                                                                 // (unit)
                                              0.0, // gravity_factor
                                              2.0, // fluid_acceleration
                                              { 7.0, -3.0, 5.0 },
                                              { 2.4, 1.8, 0.0 },
                                              1e-6,
                                              "ZeroFactorMatchesNoGravity" },
        // CMB with non-unit Jacobian-scaled normal: ||face_normal|| = 2.5,
        // unit_n = (0.6, -0.8, 0). u . unit_n = 0.6*2 - 0.8*(-1) = 2.0.
        // scalar = 3 + (-100000) * 2 = -199997.
        // result = 0.5 * (1.5, -2.0, 0) * (-199997) = (-149997.75, 199997, 0).
        ElasticAcousticDim3CowlingTestParams{
            0.5,                // face_factor
            { 1.5, -2.0, 0.0 }, // J2D * unit_n (J2D = 2.5)
            -100000.0,          // +rho_top_oc * minus_g_cmb (< 0)
            3.0,                // fluid_acceleration
            { 2.0, -1.0, 4.0 }, // solid_displacement
            { -149997.75, 199997.0, 0.0 },
            1e-1,
            "CMBNormalizesFaceNormalForProjection" },
        // ICB with opposite gravity_factor sign (-rho_bottom_oc * minus_g_icb >
        // 0) and outward radial normal (0, 0, 2.0), unit_n = (0, 0, 1).
        // u . unit_n = -1.5. scalar = 0.5 + 50000 * (-1.5) = -74999.5.
        // result = 1.0 * (0, 0, 2.0) * (-74999.5) = (0, 0, -149999).
        ElasticAcousticDim3CowlingTestParams{
            1.0,                // face_factor
            { 0.0, 0.0, 2.0 },  // J2D * unit_n (J2D = 2.0)
            50000.0,            // -rho_bottom_oc * minus_g_icb (> 0)
            0.5,                // fluid_acceleration
            { 3.0, 4.0, -1.5 }, // solid_displacement
            { 0.0, 0.0, -149999.0 },
            1e-1,
            "ICBPositiveGravityFactor" },
        // Tangential solid displacement contributes zero gravity restoring
        // force (u . unit_n = 0).
        ElasticAcousticDim3CowlingTestParams{
            2.0,                // face_factor
            { 0.0, 0.0, -3.0 }, // J2D = 3.0
            -100000.0,          // gravity_factor
            1.5,                // fluid_acceleration
            { 5.0, -7.0, 0.0 }, // tangential to (0, 0, -1)
            { 0.0, 0.0, -9.0 },
            1e-5,
            "TangentialDisplacementZeroGravity" }),
    [](const ::testing::TestParamInfo<ElasticAcousticDim3CowlingTestParams>
           &info) -> std::string { return info.param.name; });
