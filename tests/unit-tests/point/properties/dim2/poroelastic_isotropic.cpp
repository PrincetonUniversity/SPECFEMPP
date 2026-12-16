#include "../properties_tests.hpp"
#include "specfem/point/properties.hpp"
#include "specfem/setup.hpp"
#include "specfem/utilities.hpp"
#include "test_macros.hpp"
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

// ============================================================================
// 2D Poroelastic Tests
// ============================================================================
TYPED_TEST(PointPropertiesTest, PoroelasticIsotropic2D) {
  constexpr bool using_simd = TypeParam::value; ///< Use SIMD if true

  // Get the SIMD size from the implementation
  using simd_type =
      typename specfem::datatype::simd<type_real, using_simd>::datatype;
  using T = typename specfem::datatype::simd<type_real, using_simd>::base_type;
  constexpr int simd_size =
      specfem::datatype::simd<type_real, using_simd>::size();

  // Declare variables for properties
  simd_type phi;
  simd_type rho_s;
  simd_type rho_f;
  simd_type tortuosity;
  simd_type mu_G;
  simd_type H_Biot;
  simd_type C_Biot;
  simd_type M_Biot;
  simd_type permxx;
  simd_type permxz;
  simd_type permzz;
  simd_type eta_f;

  // Variables for computed properties
  simd_type lambda_G_val;
  simd_type rho_bar_val;
  simd_type perm_det;
  simd_type inverse_permxx_val;
  simd_type inverse_permxz_val;
  simd_type inverse_permzz_val;
  simd_type vs_expected;

  if constexpr (using_simd) {
    T phi_arr[simd_size];
    T rho_s_arr[simd_size];
    T rho_f_arr[simd_size];
    T tortuosity_arr[simd_size];
    T mu_G_arr[simd_size];
    T H_Biot_arr[simd_size];
    T C_Biot_arr[simd_size];
    T M_Biot_arr[simd_size];
    T permxx_arr[simd_size];
    T permxz_arr[simd_size];
    T permzz_arr[simd_size];
    T eta_f_arr[simd_size];

    T lambda_G_arr[simd_size];
    T rho_bar_arr[simd_size];
    T perm_det_arr[simd_size];
    T inverse_permxx_arr[simd_size];
    T inverse_permxz_arr[simd_size];
    T inverse_permzz_arr[simd_size];
    T vs_expected_arr[simd_size];
    // Setup test data for SIMD
    for (int i = 0; i < simd_size; ++i) {
      const type_real i_real = 1.0;
      phi_arr[i] = static_cast<type_real>(0.2) +
                   i_real * static_cast<type_real>(0.01); // porosity
      rho_s_arr[i] =
          static_cast<type_real>(2650.0) +
          i_real * static_cast<type_real>(10.0); // solid density (kg/m³)
      rho_f_arr[i] =
          static_cast<type_real>(1000.0) +
          i_real * static_cast<type_real>(5.0); // fluid density (kg/m³)
      tortuosity_arr[i] = static_cast<type_real>(2.0) +
                          i_real * static_cast<type_real>(0.1); // tortuosity
      mu_G_arr[i] =
          static_cast<type_real>(10.0e9) +
          i_real * static_cast<type_real>(1.0e8); // shear modulus (Pa)
      H_Biot_arr[i] =
          static_cast<type_real>(25.0e9) +
          i_real * static_cast<type_real>(1.0e8); // Biot's H modulus (Pa)
      C_Biot_arr[i] =
          static_cast<type_real>(10.0e9) +
          i_real * static_cast<type_real>(1.0e7); // Biot's C modulus (Pa)
      M_Biot_arr[i] =
          static_cast<type_real>(15.0e9) +
          i_real * static_cast<type_real>(1.0e7); // Biot's M modulus (Pa)
      permxx_arr[i] =
          static_cast<type_real>(1.0e-12) +
          i_real * static_cast<type_real>(1.0e-14); // permeability in xx (m²)
      permxz_arr[i] = static_cast<type_real>(0.0);  // permeability in xz (m²)
      permzz_arr[i] =
          static_cast<type_real>(1.0e-12) +
          i_real * static_cast<type_real>(1.0e-14); // permeability in zz (m²)
      eta_f_arr[i] =
          static_cast<type_real>(1.0e-3) +
          i_real * static_cast<type_real>(1.0e-5); // fluid viscosity (Pa·s)

      // Compute expected properties for verification
      lambda_G_arr[i] = H_Biot_arr[i] - 2.0 * mu_G_arr[i];
      rho_bar_arr[i] =
          (1.0 - phi_arr[i]) * rho_s_arr[i] + phi_arr[i] * rho_f_arr[i];
      perm_det_arr[i] =
          permxx_arr[i] * permzz_arr[i] - permxz_arr[i] * permxz_arr[i];
      inverse_permxx_arr[i] = permzz_arr[i] / perm_det_arr[i];
      inverse_permxz_arr[i] = -permxz_arr[i] / perm_det_arr[i];
      inverse_permzz_arr[i] = permxx_arr[i] / perm_det_arr[i];

      auto phi_over_tort = phi_arr[i] / tortuosity_arr[i];
      auto afactor = rho_bar_arr[i] - phi_over_tort * rho_f_arr[i];
      vs_expected_arr[i] = Kokkos::sqrt(mu_G_arr[i] / afactor);
    }
    // Copy to SIMD types
    phi = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        phi_arr, Kokkos::Experimental::simd_flag_default);
    rho_s = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        rho_s_arr, Kokkos::Experimental::simd_flag_default);
    rho_f = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        rho_f_arr, Kokkos::Experimental::simd_flag_default);
    tortuosity = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        tortuosity_arr, Kokkos::Experimental::simd_flag_default);
    mu_G = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        mu_G_arr, Kokkos::Experimental::simd_flag_default);
    H_Biot = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        H_Biot_arr, Kokkos::Experimental::simd_flag_default);
    C_Biot = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        C_Biot_arr, Kokkos::Experimental::simd_flag_default);
    M_Biot = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        M_Biot_arr, Kokkos::Experimental::simd_flag_default);
    permxx = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        permxx_arr, Kokkos::Experimental::simd_flag_default);
    permxz = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        permxz_arr, Kokkos::Experimental::simd_flag_default);
    permzz = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        permzz_arr, Kokkos::Experimental::simd_flag_default);
    eta_f = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        eta_f_arr, Kokkos::Experimental::simd_flag_default);

    lambda_G_val = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        lambda_G_arr, Kokkos::Experimental::simd_flag_default);
    rho_bar_val = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        rho_bar_arr, Kokkos::Experimental::simd_flag_default);
    perm_det = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        perm_det_arr, Kokkos::Experimental::simd_flag_default);
    inverse_permxx_val = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        inverse_permxx_arr, Kokkos::Experimental::simd_flag_default);
    inverse_permxz_val = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        inverse_permxz_arr, Kokkos::Experimental::simd_flag_default);
    inverse_permzz_val = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        inverse_permzz_arr, Kokkos::Experimental::simd_flag_default);
    vs_expected = Kokkos::Experimental::simd_unchecked_load<simd_type>(
        vs_expected_arr, Kokkos::Experimental::simd_flag_default);
  } else {
    // Sandstone-like poroelastic material for scalar case
    phi = 0.2;        // porosity
    rho_s = 2650.0;   // solid density (kg/m³)
    rho_f = 1000.0;   // fluid density (kg/m³)
    tortuosity = 2.0; // tortuosity
    mu_G = 10.0e9;    // shear modulus (Pa)
    H_Biot = 25.0e9;  // Biot's H modulus (Pa)
    C_Biot = 10.0e9;  // Biot's C modulus (Pa)
    M_Biot = 15.0e9;  // Biot's M modulus (Pa)
    permxx = 1.0e-12; // permeability in xx (m²)
    permxz = 0.0;     // permeability in xz (m²)
    permzz = 1.0e-12; // permeability in zz (m²)
    eta_f = 1.0e-3;   // fluid viscosity (Pa·s)

    // Compute expected values for verification
    lambda_G_val = H_Biot - static_cast<type_real>(2.0) * mu_G;
    rho_bar_val = (static_cast<type_real>(1.0) - phi) * rho_s + phi * rho_f;
    perm_det = permxx * permzz - permxz * permxz;
    inverse_permxx_val = permzz / perm_det;
    inverse_permxz_val = -permxz / perm_det;
    inverse_permzz_val = permxx / perm_det;

    auto phi_over_tort = phi / tortuosity;
    auto afactor = rho_bar_val - phi_over_tort * rho_f;
    vs_expected = Kokkos::sqrt(mu_G / afactor);
  }

  // Create the properties object
  using PointPropertiesType = specfem::point::properties<specfem::tags::Tags<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::poroelastic,
      specfem::element::property_tag::isotropic, using_simd>>;
  PointPropertiesType props(phi, rho_s, rho_f, tortuosity, mu_G, H_Biot, C_Biot,
                            M_Biot, permxx, permxz, permzz, eta_f);

  EXPECT_TRUE(specfem::utilities::is_close(props.phi(), phi))
      << ExpectedGot(phi, props.phi());
  EXPECT_TRUE(specfem::utilities::is_close(props.rho_s(), rho_s))
      << ExpectedGot(rho_s, props.rho_s());
  EXPECT_TRUE(specfem::utilities::is_close(props.rho_f(), rho_f))
      << ExpectedGot(rho_f, props.rho_f());
  EXPECT_TRUE(specfem::utilities::is_close(props.tortuosity(), tortuosity))
      << ExpectedGot(tortuosity, props.tortuosity());
  EXPECT_TRUE(specfem::utilities::is_close(props.mu_G(), mu_G))
      << ExpectedGot(mu_G, props.mu_G());
  EXPECT_TRUE(specfem::utilities::is_close(props.H_Biot(), H_Biot))
      << ExpectedGot(H_Biot, props.H_Biot());
  EXPECT_TRUE(specfem::utilities::is_close(props.C_Biot(), C_Biot))
      << ExpectedGot(C_Biot, props.C_Biot());
  EXPECT_TRUE(specfem::utilities::is_close(props.M_Biot(), M_Biot))
      << ExpectedGot(M_Biot, props.M_Biot());
  EXPECT_TRUE(specfem::utilities::is_close(props.permxx(), permxx))
      << ExpectedGot(permxx, props.permxx());
  EXPECT_TRUE(specfem::utilities::is_close(props.permxz(), permxz))
      << ExpectedGot(permxz, props.permxz());
  EXPECT_TRUE(specfem::utilities::is_close(props.permzz(), permzz))
      << ExpectedGot(permzz, props.permzz());
  EXPECT_TRUE(specfem::utilities::is_close(props.eta_f(), eta_f))
      << ExpectedGot(eta_f, props.eta_f());

  EXPECT_TRUE(specfem::utilities::is_close(props.lambda_G(), lambda_G_val))
      << ExpectedGot(lambda_G_val, props.lambda_G());
  EXPECT_TRUE(specfem::utilities::is_close(props.lambdaplus2mu_G(), H_Biot))
      << ExpectedGot(H_Biot, props.lambdaplus2mu_G());

  EXPECT_TRUE(
      specfem::utilities::is_close(props.inverse_permxx(), inverse_permxx_val))
      << ExpectedGot(inverse_permxx_val, props.inverse_permxx());
  EXPECT_TRUE(
      specfem::utilities::is_close(props.inverse_permxz(), inverse_permxz_val))
      << ExpectedGot(inverse_permxz_val, props.inverse_permxz());
  EXPECT_TRUE(
      specfem::utilities::is_close(props.inverse_permzz(), inverse_permzz_val))
      << ExpectedGot(inverse_permzz_val, props.inverse_permzz());

  EXPECT_TRUE(specfem::utilities::is_close(props.rho_bar(), rho_bar_val))
      << ExpectedGot(rho_bar_val, props.rho_bar());

  // Wave velocities are complex calculations, so we just check they return
  // reasonable values
  simd_type zero{ static_cast<type_real>(0.0) };
  EXPECT_TRUE(specfem::utilities::is_close(props.vpI(), zero) == false)
      << ExpectedGot(zero, props.vpI());
  EXPECT_TRUE(specfem::utilities::is_close(props.vpII(), zero) == false)
      << ExpectedGot(zero, props.vpII());
  EXPECT_TRUE(specfem::utilities::is_close(props.vs(), zero) == false)
      << ExpectedGot(zero, props.vs());
  EXPECT_TRUE(specfem::utilities::is_close(props.vpII(), props.vpI()) == false)
      << "vpII is typically slower than vpI\n"
      << ExpectedGot(props.vpII(), props.vpI());
  EXPECT_TRUE(specfem::utilities::is_close(props.vs(), vs_expected))
      << ExpectedGot(vs_expected, props.vs());

  // New property checks (vp = vpI, rho = rho_bar, vmax = max(vpI, vs))
  EXPECT_TRUE(specfem::utilities::is_close(props.vp(), props.vpI()))
      << ExpectedGot(props.vpI(), props.vp());
  EXPECT_TRUE(specfem::utilities::is_close(props.rho(), rho_bar_val))
      << ExpectedGot(rho_bar_val, props.rho());
  simd_type vmax_expected = Kokkos::max(props.vpI(), props.vs());
  EXPECT_TRUE(specfem::utilities::is_close(props.vmax(), vmax_expected))
      << ExpectedGot(vmax_expected, props.vmax());
  simd_type vmin_expected =
      Kokkos::min(Kokkos::min(props.vpI(), props.vpII()), props.vs());
  EXPECT_TRUE(specfem::utilities::is_close(props.vmin(), vmin_expected))
      << ExpectedGot(vmin_expected, props.vmin());

  // Additional constructors and assignment tests
  PointPropertiesType props2;
  props2.phi() = phi;
  props2.rho_s() = rho_s;
  props2.rho_f() = rho_f;
  props2.tortuosity() = tortuosity;
  props2.mu_G() = mu_G;
  props2.H_Biot() = H_Biot;
  props2.C_Biot() = C_Biot;
  props2.M_Biot() = M_Biot;
  props2.permxx() = permxx;
  props2.permxz() = permxz;
  props2.permzz() = permzz;
  props2.eta_f() = eta_f;

  simd_type data[] = { phi,    rho_s,  rho_f,  tortuosity, mu_G,   H_Biot,
                       C_Biot, M_Biot, permxx, permxz,     permzz, eta_f };
  PointPropertiesType props3(data);

  PointPropertiesType props4(phi);

  EXPECT_TRUE(props2 == props)
      << ExpectedGot(props2.phi(), props.phi())
      << ExpectedGot(props2.rho_s(), props.rho_s())
      << ExpectedGot(props2.rho_f(), props.rho_f())
      << ExpectedGot(props2.tortuosity(), props.tortuosity())
      << ExpectedGot(props2.mu_G(), props.mu_G())
      << ExpectedGot(props2.H_Biot(), props.H_Biot())
      << ExpectedGot(props2.C_Biot(), props.C_Biot())
      << ExpectedGot(props2.M_Biot(), props.M_Biot())
      << ExpectedGot(props2.permxx(), props.permxx())
      << ExpectedGot(props2.permxz(), props.permxz())
      << ExpectedGot(props2.permzz(), props.permzz())
      << ExpectedGot(props2.eta_f(), props.eta_f());

  EXPECT_TRUE(props2 == props3)
      << ExpectedGot(props3.phi(), props2.phi())
      << ExpectedGot(props3.rho_s(), props2.rho_s())
      << ExpectedGot(props3.rho_f(), props2.rho_f())
      << ExpectedGot(props3.tortuosity(), props2.tortuosity())
      << ExpectedGot(props3.mu_G(), props2.mu_G())
      << ExpectedGot(props3.H_Biot(), props2.H_Biot())
      << ExpectedGot(props3.C_Biot(), props2.C_Biot())
      << ExpectedGot(props3.M_Biot(), props2.M_Biot())
      << ExpectedGot(props3.permxx(), props2.permxx())
      << ExpectedGot(props3.permxz(), props2.permxz())
      << ExpectedGot(props3.permzz(), props2.permzz())
      << ExpectedGot(props3.eta_f(), props2.eta_f());

  EXPECT_TRUE(specfem::utilities::is_close(props4.phi(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.rho_s(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.rho_f(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.tortuosity(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.mu_G(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.H_Biot(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.C_Biot(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.M_Biot(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.permxx(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.permxz(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.permzz(), phi));
  EXPECT_TRUE(specfem::utilities::is_close(props4.eta_f(), phi));
}

// Wave speeds of a known Biot medium. The reference speeds are the square
// roots of the eigenvalues of R^-1 K, with K = [[H, C], [C, M]] and
// R = [[rho_bar, rho_f], [rho_f, rho_f * tortuosity / phi]], computed
// independently of the closed form used by the implementation.
TYPED_TEST(PointPropertiesTest, PoroelasticIsotropic2DWaveSpeeds) {
  constexpr bool using_simd = TypeParam::value;
  using simd_type =
      typename specfem::datatype::simd<type_real, using_simd>::datatype;

  const double porosity = 0.1;
  const double solid_density = 2650.0;
  const double fluid_density = 880.0;
  const double tortuosity = 2.0;
  const double solid_bulk_modulus = 12.2e9;
  const double fluid_bulk_modulus = 1.985e9;
  const double frame_bulk_modulus = 9.6e9;
  const double frame_shear_modulus = 5.1e9;

  // Biot moduli from the grain, fluid and frame moduli
  const double biot_denominator =
      solid_bulk_modulus *
          (1.0 + porosity * (solid_bulk_modulus / fluid_bulk_modulus - 1.0)) -
      frame_bulk_modulus;
  const double bulk_modulus_difference =
      solid_bulk_modulus - frame_bulk_modulus;
  const double H_Biot =
      bulk_modulus_difference * bulk_modulus_difference / biot_denominator +
      frame_bulk_modulus + 4.0 / 3.0 * frame_shear_modulus;
  const double C_Biot =
      solid_bulk_modulus * bulk_modulus_difference / biot_denominator;
  const double M_Biot =
      solid_bulk_modulus * solid_bulk_modulus / biot_denominator;

  const auto to_simd = [](const double value) {
    return simd_type{ static_cast<type_real>(value) };
  };

  using PointPropertiesType = specfem::point::properties<specfem::tags::Tags<
      specfem::element::dimension_tag::dim2,
      specfem::element::medium_tag::poroelastic,
      specfem::element::property_tag::isotropic, using_simd>>;
  const PointPropertiesType properties(
      to_simd(porosity), to_simd(solid_density), to_simd(fluid_density),
      to_simd(tortuosity), to_simd(frame_shear_modulus), to_simd(H_Biot),
      to_simd(C_Biot), to_simd(M_Biot), to_simd(1.0e-10), to_simd(0.0),
      to_simd(1.0e-10), to_simd(0.0));

  const simd_type relative_tolerance{ static_cast<type_real>(1.0e-4) };
  const simd_type absolute_tolerance{ static_cast<type_real>(0.0) };
  const auto expect_close = [&](const simd_type &value, const double expected) {
    EXPECT_TRUE(specfem::utilities::is_close(
        value, to_simd(expected), relative_tolerance, absolute_tolerance))
        << ExpectedGot(to_simd(expected), value);
  };

  const double fast_p_speed = 2639.02976788;
  const double slow_p_speed = 960.95712852;
  const double s_speed = 1449.00982645;

  expect_close(properties.vpI(), fast_p_speed);
  expect_close(properties.vpII(), slow_p_speed);
  expect_close(properties.vs(), s_speed);
  expect_close(properties.vp(), fast_p_speed);
  expect_close(properties.vmax(), fast_p_speed);
  expect_close(properties.vmin(), slow_p_speed);

  // The squared P speeds are the two roots of det(K - v^2 R) = 0, so their
  // sum and product are trace(R^-1 K) and det(K) / det(R).
  const double average_density =
      (1.0 - porosity) * solid_density + porosity * fluid_density;
  const double fluid_inertia = fluid_density * tortuosity / porosity;
  const double density_determinant =
      average_density * fluid_inertia - fluid_density * fluid_density;
  const double squared_speed_sum =
      (fluid_inertia * H_Biot - 2.0 * fluid_density * C_Biot +
       average_density * M_Biot) /
      density_determinant;
  const double squared_speed_product =
      (H_Biot * M_Biot - C_Biot * C_Biot) / density_determinant;

  const simd_type fast_squared = properties.vpI() * properties.vpI();
  const simd_type slow_squared = properties.vpII() * properties.vpII();
  expect_close(fast_squared + slow_squared, squared_speed_sum);
  expect_close(fast_squared * slow_squared, squared_speed_product);
}
