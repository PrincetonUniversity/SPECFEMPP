// Unit tests for specfem/tag_dispatch/is_valid.hpp
//
// Tests all four constexpr validity predicates:
//   is_valid_medium_combo   (dim × medium)
//   is_valid_property_combo (dim × medium × property)
//   is_valid_material_combo (dim × medium × property × attenuation)
//   is_valid_boundary_combo (dim × medium × property × boundary)
//   is_valid_full_combo     (dim × medium × property × attenuation × boundary
//                            × gravity)
//   is_valid_gravity_combo  (dim × medium × gravity)
//   is_valid                (gravity branch of the generic tuple dispatcher)
//
// Both runtime (EXPECT_TRUE/FALSE) and compile-time (static_assert) coverage.

#include "specfem/tag_dispatch/element_combinations.hpp"
#include "specfem/tag_dispatch/is_valid.hpp"
#include <gtest/gtest.h>

using specfem::tag_dispatch::impl::BoundaryComboTuple;
using specfem::tag_dispatch::impl::ElementTagTuple;
using specfem::tag_dispatch::impl::GravityComboTuple;
using specfem::tag_dispatch::impl::is_valid;
using specfem::tag_dispatch::impl::is_valid_boundary_combo;
using specfem::tag_dispatch::impl::is_valid_full_combo;
using specfem::tag_dispatch::impl::is_valid_gravity_combo;
using specfem::tag_dispatch::impl::is_valid_material_combo;
using specfem::tag_dispatch::impl::is_valid_medium_combo;
using specfem::tag_dispatch::impl::is_valid_property_combo;
using specfem::tag_dispatch::impl::MaterialTagTuple;
using specfem::tag_dispatch::impl::MediumTagTuple;
using specfem::tag_dispatch::impl::PropertyComboTuple;
using specfem::tag_dispatch::impl::TagValueTuple;

using D = specfem::element::dimension_tag;
using M = specfem::element::medium_tag;
using P = specfem::element::property_tag;
using A = specfem::element::attenuation_tag;
using B = specfem::element::boundary_tag;
using G = specfem::element::gravity_tag;

// ── is_valid_medium_combo ─────────────────────────────────────────────

TEST(IsValidMedium, Dim2ValidMedia) {
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::elastic_psv }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::elastic_sh }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::elastic_psv_t }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::acoustic }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::poroelastic }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim2, M::electromagnetic_te }));
}

TEST(IsValidMedium, Dim2InvalidMedia) {
  EXPECT_FALSE(is_valid_medium_combo({ D::dim2, M::elastic }));
  EXPECT_FALSE(is_valid_medium_combo({ D::dim2, M::elastic_spin }));
}

TEST(IsValidMedium, Dim3ValidMedia) {
  EXPECT_TRUE(is_valid_medium_combo({ D::dim3, M::elastic }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim3, M::acoustic }));
  EXPECT_TRUE(is_valid_medium_combo({ D::dim3, M::elastic_spin }));
}

TEST(IsValidMedium, Dim3InvalidMedia) {
  EXPECT_FALSE(is_valid_medium_combo({ D::dim3, M::elastic_psv }));
  EXPECT_FALSE(is_valid_medium_combo({ D::dim3, M::elastic_sh }));
  EXPECT_FALSE(is_valid_medium_combo({ D::dim3, M::elastic_psv_t }));
  EXPECT_FALSE(is_valid_medium_combo({ D::dim3, M::poroelastic }));
  EXPECT_FALSE(is_valid_medium_combo({ D::dim3, M::electromagnetic_te }));
}

// ── is_valid_property_combo ───────────────────────────────────────────

TEST(IsValidProperty, ElasticPSV_SH_IsotropicOrAnisotropic) {
  EXPECT_TRUE(
      is_valid_property_combo({ D::dim2, M::elastic_psv, P::isotropic }));
  EXPECT_TRUE(
      is_valid_property_combo({ D::dim2, M::elastic_psv, P::anisotropic }));
  EXPECT_FALSE(is_valid_property_combo(
      { D::dim2, M::elastic_psv, P::isotropic_cosserat }));
  EXPECT_TRUE(
      is_valid_property_combo({ D::dim2, M::elastic_sh, P::isotropic }));
  EXPECT_TRUE(
      is_valid_property_combo({ D::dim2, M::elastic_sh, P::anisotropic }));
  EXPECT_FALSE(is_valid_property_combo(
      { D::dim2, M::elastic_sh, P::isotropic_cosserat }));
}

TEST(IsValidProperty, ElasticDim3_IsotropicOrAnisotropic) {
  EXPECT_TRUE(is_valid_property_combo({ D::dim3, M::elastic, P::isotropic }));
  EXPECT_TRUE(is_valid_property_combo({ D::dim3, M::elastic, P::anisotropic }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim3, M::elastic, P::isotropic_cosserat }));
}

TEST(IsValidProperty, Cosserat_IsotropicCosseratOnly) {
  EXPECT_TRUE(is_valid_property_combo(
      { D::dim2, M::elastic_psv_t, P::isotropic_cosserat }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim2, M::elastic_psv_t, P::isotropic }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim2, M::elastic_psv_t, P::anisotropic }));
  EXPECT_TRUE(is_valid_property_combo(
      { D::dim3, M::elastic_spin, P::isotropic_cosserat }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim3, M::elastic_spin, P::isotropic }));
}

TEST(IsValidProperty, Acoustic_Poroelastic_EMTE_IsotropicOnly) {
  EXPECT_TRUE(is_valid_property_combo({ D::dim2, M::acoustic, P::isotropic }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim2, M::acoustic, P::anisotropic }));
  EXPECT_TRUE(
      is_valid_property_combo({ D::dim2, M::poroelastic, P::isotropic }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim2, M::poroelastic, P::anisotropic }));
  EXPECT_TRUE(is_valid_property_combo(
      { D::dim2, M::electromagnetic_te, P::isotropic }));
  EXPECT_FALSE(is_valid_property_combo(
      { D::dim2, M::electromagnetic_te, P::anisotropic }));
}

TEST(IsValidProperty, PropagatesInvalidMedium) {
  // dim3 × elastic_psv → medium is invalid → property also invalid
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim3, M::elastic_psv, P::isotropic }));
  EXPECT_FALSE(
      is_valid_property_combo({ D::dim3, M::elastic_psv, P::anisotropic }));
}

// ── is_valid_material_combo ───────────────────────────────────────────

TEST(IsValidMaterial, Cosserat_NoAttenuation) {
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim2, M::elastic_psv_t, P::isotropic_cosserat, A::none }));
  EXPECT_FALSE(is_valid_material_combo({ D::dim2, M::elastic_psv_t,
                                         P::isotropic_cosserat,
                                         A::constant_isotropic }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim3, M::elastic_spin, P::isotropic_cosserat, A::none }));
  EXPECT_FALSE(
      is_valid_material_combo({ D::dim3, M::elastic_spin, P::isotropic_cosserat,
                                A::constant_isotropic }));
}

TEST(IsValidMaterial, EMTE_NoAttenuation) {
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim2, M::electromagnetic_te, P::isotropic, A::none }));
  EXPECT_FALSE(is_valid_material_combo(
      { D::dim2, M::electromagnetic_te, P::isotropic, A::constant_isotropic }));
}

TEST(IsValidMaterial, OthersAllowBothAttenuation) {
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim2, M::elastic_psv, P::isotropic, A::none }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim2, M::elastic_psv, P::isotropic, A::constant_isotropic }));
  EXPECT_TRUE(
      is_valid_material_combo({ D::dim2, M::acoustic, P::isotropic, A::none }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim2, M::acoustic, P::isotropic, A::constant_isotropic }));
  EXPECT_TRUE(
      is_valid_material_combo({ D::dim3, M::elastic, P::isotropic, A::none }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim3, M::elastic, P::isotropic, A::constant_isotropic }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim3, M::elastic, P::anisotropic, A::none }));
  EXPECT_TRUE(is_valid_material_combo(
      { D::dim3, M::elastic, P::anisotropic, A::constant_isotropic }));
}

// ── is_valid_boundary_combo ───────────────────────────────────────────

TEST(IsValidBoundary, Dim3_ElasticNoneOrStacey) {
  EXPECT_TRUE(
      is_valid_boundary_combo({ D::dim3, M::elastic, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim3, M::elastic, P::isotropic, B::stacey }));
  // composite_stacey_dirichlet requires acoustic medium
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim3, M::elastic, P::isotropic, B::composite_stacey_dirichlet }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim3, M::elastic, P::isotropic, B::acoustic_free_surface }));
}

TEST(IsValidBoundary, Dim3_AcousticAllBoundaries) {
  EXPECT_TRUE(
      is_valid_boundary_combo({ D::dim3, M::acoustic, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim3, M::acoustic, P::isotropic, B::acoustic_free_surface }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim3, M::acoustic, P::isotropic, B::stacey }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim3, M::acoustic, P::isotropic, B::composite_stacey_dirichlet }));
}

TEST(IsValidBoundary, Acoustic_AllBoundaries) {
  EXPECT_TRUE(
      is_valid_boundary_combo({ D::dim2, M::acoustic, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::acoustic, P::isotropic, B::acoustic_free_surface }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::acoustic, P::isotropic, B::stacey }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::acoustic, P::isotropic, B::composite_stacey_dirichlet }));
}

TEST(IsValidBoundary, EMTE_NoneOnly) {
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::electromagnetic_te, P::isotropic, B::none }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim2, M::electromagnetic_te, P::isotropic, B::stacey }));
  EXPECT_FALSE(
      is_valid_boundary_combo({ D::dim2, M::electromagnetic_te, P::isotropic,
                                B::acoustic_free_surface }));
}

TEST(IsValidBoundary, ElasticPSV_NoneOrStacey) {
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::elastic_psv, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::elastic_psv, P::isotropic, B::stacey }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim2, M::elastic_psv, P::isotropic, B::acoustic_free_surface }));
  EXPECT_FALSE(is_valid_boundary_combo({ D::dim2, M::elastic_psv, P::isotropic,
                                         B::composite_stacey_dirichlet }));
}

TEST(IsValidBoundary, ElasticSH_NoneOrStacey) {
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::elastic_sh, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::elastic_sh, P::isotropic, B::stacey }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim2, M::elastic_sh, P::isotropic, B::acoustic_free_surface }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim2, M::elastic_sh, P::isotropic, B::composite_stacey_dirichlet }));
}

TEST(IsValidBoundary, Poroelastic_NoneOrStacey) {
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::poroelastic, P::isotropic, B::none }));
  EXPECT_TRUE(is_valid_boundary_combo(
      { D::dim2, M::poroelastic, P::isotropic, B::stacey }));
  EXPECT_FALSE(is_valid_boundary_combo(
      { D::dim2, M::poroelastic, P::isotropic, B::acoustic_free_surface }));
  EXPECT_FALSE(is_valid_boundary_combo({ D::dim2, M::poroelastic, P::isotropic,
                                         B::composite_stacey_dirichlet }));
}

// ── is_valid_full_combo ───────────────────────────────────────────────

TEST(IsValidFull, ValidCombos) {
  EXPECT_TRUE(is_valid_full_combo(
      { D::dim2, M::elastic_psv, P::isotropic, A::none, B::none, G::none }));
  EXPECT_TRUE(
      is_valid_full_combo({ D::dim2, M::elastic_psv, P::isotropic,
                            A::constant_isotropic, B::stacey, G::none }));
  EXPECT_TRUE(is_valid_full_combo({ D::dim2, M::acoustic, P::isotropic, A::none,
                                    B::acoustic_free_surface, G::none }));
  EXPECT_TRUE(is_valid_full_combo({ D::dim3, M::elastic, P::isotropic,
                                    A::constant_isotropic, B::none, G::none }));
  EXPECT_TRUE(is_valid_full_combo({ D::dim3, M::elastic, P::anisotropic,
                                    A::constant_isotropic, B::none, G::none }));
}

TEST(IsValidFull, InvalidByMaterial) {
  // Cosserat does not allow constant_isotropic attenuation
  EXPECT_FALSE(
      is_valid_full_combo({ D::dim2, M::elastic_psv_t, P::isotropic_cosserat,
                            A::constant_isotropic, B::none, G::none }));
}

TEST(IsValidFull, InvalidByBoundary) {
  // acoustic_free_surface not allowed on elastic_psv (dim2)
  EXPECT_FALSE(
      is_valid_full_combo({ D::dim2, M::elastic_psv, P::isotropic, A::none,
                            B::acoustic_free_surface, G::none }));
  // composite_stacey_dirichlet not allowed on elastic (dim3)
  EXPECT_FALSE(is_valid_full_combo({ D::dim3, M::elastic, P::isotropic, A::none,
                                     B::composite_stacey_dirichlet, G::none }));
}

TEST(IsValidFull, Dim3StaceyAndAcousticFreeSurface) {
  // stacey is now valid on dim3 for both elastic and acoustic
  EXPECT_TRUE(is_valid_full_combo(
      { D::dim3, M::elastic, P::isotropic, A::none, B::stacey, G::none }));
  EXPECT_TRUE(is_valid_full_combo({ D::dim3, M::acoustic, P::isotropic, A::none,
                                    B::acoustic_free_surface, G::none }));
  EXPECT_TRUE(is_valid_full_combo(
      { D::dim3, M::acoustic, P::isotropic, A::none, B::stacey, G::none }));
  EXPECT_TRUE(is_valid_full_combo({ D::dim3, M::acoustic, P::isotropic, A::none,
                                    B::composite_stacey_dirichlet, G::none }));
}

TEST(IsValidFull, InvalidByMedium) {
  // elastic (dim3-only medium) used on dim2
  EXPECT_FALSE(is_valid_full_combo(
      { D::dim2, M::elastic, P::isotropic, A::none, B::none, G::none }));
}

// ── is_valid_gravity_combo ────────────────────────────────────────────

TEST(IsValidGravity, NoneValidForAllMedia) {
  for (auto m : { M::elastic_psv, M::elastic_sh, M::elastic_psv_t, M::acoustic,
                  M::poroelastic, M::electromagnetic_te })
    EXPECT_TRUE(is_valid_gravity_combo({ D::dim2, m, G::none }));
  for (auto m : { M::elastic, M::acoustic, M::elastic_spin })
    EXPECT_TRUE(is_valid_gravity_combo({ D::dim3, m, G::none }));
}

TEST(IsValidGravity, CowlingOnlyForDim3ElasticAndAcoustic) {
  EXPECT_TRUE(is_valid_gravity_combo({ D::dim3, M::elastic, G::cowling }));
  EXPECT_TRUE(is_valid_gravity_combo({ D::dim3, M::acoustic, G::cowling }));
  EXPECT_FALSE(
      is_valid_gravity_combo({ D::dim3, M::elastic_spin, G::cowling }));
  for (auto m : { M::elastic_psv, M::elastic_sh, M::elastic_psv_t, M::acoustic,
                  M::poroelastic, M::electromagnetic_te })
    EXPECT_FALSE(is_valid_gravity_combo({ D::dim2, m, G::cowling }));
}

// ── is_valid: gravity branch of the generic dispatcher ────────────────

using FullGravityTuple = TagValueTuple<D, M, P, A, B, G>;

TEST(IsValidGravity, GenericDispatcherAppliesGravityFilter) {
  EXPECT_TRUE(is_valid(FullGravityTuple{ D::dim3, M::elastic, P::isotropic,
                                         A::none, B::none, G::cowling }));
  EXPECT_TRUE(is_valid(FullGravityTuple{ D::dim3, M::elastic_spin,
                                         P::isotropic_cosserat, A::none,
                                         B::none, G::none }));
  EXPECT_FALSE(is_valid(FullGravityTuple{ D::dim3, M::elastic_spin,
                                          P::isotropic_cosserat, A::none,
                                          B::none, G::cowling }));
  EXPECT_FALSE(is_valid(FullGravityTuple{ D::dim2, M::acoustic, P::isotropic,
                                          A::none, B::none, G::cowling }));
}

TEST(IsValidGravity, FullComboAppliesGravityFilter) {
  EXPECT_TRUE(is_valid_full_combo(
      { D::dim3, M::elastic, P::isotropic, A::none, B::none, G::cowling }));
  EXPECT_TRUE(is_valid_full_combo(
      { D::dim3, M::acoustic, P::isotropic, A::none, B::none, G::cowling }));
  EXPECT_FALSE(
      is_valid_full_combo({ D::dim3, M::elastic_spin, P::isotropic_cosserat,
                            A::none, B::none, G::cowling }));
  EXPECT_FALSE(is_valid_full_combo(
      { D::dim2, M::elastic_psv, P::isotropic, A::none, B::none, G::cowling }));
}

// Interface tuples: the gravity tag must be valid for the self medium.
TEST(IsValidGravity, InterfaceTuplesFollowSelfMedium) {
  using C = specfem::element_connections::type;
  using I = specfem::element_coupling::interface_tag;
  using F = specfem::element_coupling::flux_scheme_tag;
  using specfem::tag_dispatch::impl::is_valid_interface_gravity;
  using EdgeGravityTuple = TagValueTuple<D, C, I, B, F, G>;

  for (const auto i : { I::elastic_acoustic, I::acoustic_elastic }) {
    EXPECT_TRUE(is_valid_interface_gravity({ D::dim3, i, G::none }));
    EXPECT_TRUE(is_valid_interface_gravity({ D::dim3, i, G::cowling }));
    EXPECT_TRUE(is_valid_interface_gravity({ D::dim2, i, G::none }));
    EXPECT_FALSE(is_valid_interface_gravity({ D::dim2, i, G::cowling }));

    // Fluid-side faces of a Cowling run must not be dropped.
    EXPECT_TRUE(is_valid(EdgeGravityTuple{ D::dim3, C::weakly_conforming, i,
                                           B::none, F::natural, G::cowling }));
    EXPECT_FALSE(is_valid(EdgeGravityTuple{ D::dim2, C::weakly_conforming, i,
                                            B::none, F::natural, G::cowling }));
    EXPECT_TRUE(is_valid(EdgeGravityTuple{ D::dim2, C::nonconforming, i,
                                           B::none, F::natural, G::none }));
  }

  // A valid gravity tag must not mask an invalid edge.
  EXPECT_FALSE(is_valid(
      EdgeGravityTuple{ D::dim3, C::weakly_conforming, I::elastic_acoustic,
                        B::acoustic_free_surface, F::natural, G::cowling }));
  EXPECT_FALSE(
      is_valid(EdgeGravityTuple{ D::dim3, C::nonconforming, I::elastic_acoustic,
                                 B::none, F::natural, G::cowling }));
}

// (dimension, medium, gravity) keys of the gravity containers.
using MediumGravityTuple = TagValueTuple<D, M, G>;

TEST(IsValidGravity, GenericDispatcherValidatesMediumGravityKeys) {
  EXPECT_TRUE(is_valid(MediumGravityTuple{ D::dim3, M::elastic, G::cowling }));
  EXPECT_TRUE(is_valid(MediumGravityTuple{ D::dim3, M::acoustic, G::none }));
  EXPECT_FALSE(
      is_valid(MediumGravityTuple{ D::dim3, M::elastic_spin, G::cowling }));
  // The medium itself must be valid for the dimension.
  EXPECT_FALSE(
      is_valid(MediumGravityTuple{ D::dim3, M::poroelastic, G::none }));
  EXPECT_FALSE(is_valid(MediumGravityTuple{ D::dim2, M::elastic, G::none }));
}

// A full element tuple without a gravity slot is an element without gravity.
TEST(IsValidGravity, GenericDispatcherDefaultsToNoGravity) {
  using FullTuple = TagValueTuple<D, M, P, A, B>;
  EXPECT_TRUE(is_valid(
      FullTuple{ D::dim3, M::elastic, P::isotropic, A::none, B::none }));
  EXPECT_TRUE(is_valid(
      FullTuple{ D::dim2, M::elastic_psv, P::isotropic, A::none, B::stacey }));
}

TEST(IsValidGravity, GenericDispatcherStillAppliesOtherRules) {
  // A valid gravity tag must not mask an invalid boundary.
  EXPECT_FALSE(
      is_valid(FullGravityTuple{ D::dim3, M::elastic, P::isotropic, A::none,
                                 B::composite_stacey_dirichlet, G::cowling }));
}

// ── compile-time static_assert ────────────────────────────────────────

namespace {

static_assert(is_valid_medium_combo({ D::dim2, M::elastic_psv }));
static_assert(is_valid_medium_combo({ D::dim3, M::elastic }));
static_assert(!is_valid_medium_combo({ D::dim2, M::elastic }));
static_assert(!is_valid_medium_combo({ D::dim3, M::elastic_psv }));

static_assert(is_valid_property_combo({ D::dim2, M::elastic_psv,
                                        P::isotropic }));
static_assert(is_valid_property_combo({ D::dim2, M::elastic_psv,
                                        P::anisotropic }));
static_assert(!is_valid_property_combo({ D::dim2, M::elastic_psv,
                                         P::isotropic_cosserat }));
static_assert(is_valid_property_combo({ D::dim3, M::elastic, P::anisotropic }));

static_assert(is_valid_material_combo({ D::dim2, M::elastic_psv, P::isotropic,
                                        A::none }));
static_assert(is_valid_material_combo({ D::dim2, M::elastic_psv, P::isotropic,
                                        A::constant_isotropic }));
static_assert(!is_valid_material_combo({ D::dim2, M::elastic_psv_t,
                                         P::isotropic_cosserat,
                                         A::constant_isotropic }));

static_assert(is_valid_boundary_combo({ D::dim2, M::acoustic, P::isotropic,
                                        B::acoustic_free_surface }));
static_assert(is_valid_boundary_combo({ D::dim3, M::elastic, P::isotropic,
                                        B::stacey }));
static_assert(is_valid_boundary_combo({ D::dim3, M::acoustic, P::isotropic,
                                        B::acoustic_free_surface }));
static_assert(!is_valid_boundary_combo({ D::dim3, M::elastic, P::isotropic,
                                         B::composite_stacey_dirichlet }));

static_assert(is_valid_full_combo({ D::dim2, M::elastic_psv, P::isotropic,
                                    A::none, B::stacey, G::none }));
static_assert(!is_valid_full_combo({ D::dim2, M::elastic_psv, P::isotropic,
                                     A::none, B::acoustic_free_surface,
                                     G::none }));

static_assert(is_valid_gravity_combo({ D::dim3, M::elastic, G::cowling }));

// Gravity tuple shapes the generic dispatcher accepts. Any other shape is
// rejected at compile time, because part of it would go unchecked.
using specfem::tag_dispatch::impl::has_supported_gravity_shape;
using MpiTag = specfem::element::mpi_tag;
using Connection = specfem::element_connections::type;
using Interface = specfem::element_coupling::interface_tag;
static_assert(has_supported_gravity_shape<TagValueTuple<D, M, P, A, B>>());
static_assert(has_supported_gravity_shape<TagValueTuple<D, M, G>>());
static_assert(has_supported_gravity_shape<TagValueTuple<D, M, P, A, B, G>>());
static_assert(
    has_supported_gravity_shape<TagValueTuple<D, M, MpiTag, P, A, B, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, M, B, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, M, A, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, M, P, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, M, P, B, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, M, P, A, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<M, G>>());
// Interface tuples carry the gravity tag of the self element.
using Flux = specfem::element_coupling::flux_scheme_tag;
static_assert(
    has_supported_gravity_shape<TagValueTuple<D, Connection, Interface, G>>());
static_assert(has_supported_gravity_shape<
              TagValueTuple<D, Connection, Interface, B, G>>());
static_assert(has_supported_gravity_shape<
              TagValueTuple<D, Connection, Interface, B, Flux, G>>());
static_assert(!has_supported_gravity_shape<
              TagValueTuple<D, M, Connection, Interface, G>>());
static_assert(!has_supported_gravity_shape<TagValueTuple<D, Connection, G>>());
static_assert(!is_valid_gravity_combo({ D::dim2, M::acoustic, G::cowling }));

} // namespace
