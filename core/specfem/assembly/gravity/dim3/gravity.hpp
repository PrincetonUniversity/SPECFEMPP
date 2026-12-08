#pragma once

#include "specfem/assembly/element_types.hpp"
#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::globe {
class ModelEvaluator;
class PlanetConstants;
} // namespace specfem::globe

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;
template <specfem::element::dimension_tag DimensionTag> struct mesh;
template <specfem::element::dimension_tag DimensionTag,
          specfem::simulation::field_type FieldType>
struct simulation_field;

/** @brief Globe gravity at medium-local assembled points. */
template <> struct Gravity<specfem::element::dimension_tag::dim3> {
  static constexpr auto dimension = specfem::element::dimension_tag::dim3;

  Gravity() = default;

  /**
   * @brief Prepare gravity from the final Cartesian positions of the GLL
   * points.
   * @param evaluator Configured reference model oracle.
   * @param planet Validated SI planet constants.
   * @param ellipticity Whether to undo ellipticity for the table lookup.
   * @param full_gravity Whether to store the extra scalar for fluid points.
   * @param mesh Assembly mesh with its host Cartesian GLL coordinates.
   * @param element_types Compute-order medium tags.
   * @param field Buffer field providing medium-local point numbering.
   */
  Gravity(
      const specfem::globe::ModelEvaluator &evaluator,
      const specfem::globe::PlanetConstants &planet, bool ellipticity,
      bool full_gravity, const specfem::assembly::mesh<dimension> &mesh,
      const specfem::assembly::element_types<dimension> &element_types,
      const simulation_field<dimension, specfem::simulation::field_type::buffer>
          &field);

  /// @brief Whether Globe gravity is enabled for this assembly.
  KOKKOS_INLINE_FUNCTION bool is_enabled() const { return enabled; }

  /**
   * @brief Medium-local point number of a GLL point.
   * @tparam MediumTag Medium owning the point (elastic or acoustic).
   * @param ispec Element index.
   * @param iz Z GLL index.
   * @param iy Y GLL index.
   * @param ix X GLL index.
   * @return Row index into the medium's gravity views.
   */
  template <specfem::element::medium_tag MediumTag>
  KOKKOS_INLINE_FUNCTION int point_index(const int ispec, const int iz,
                                         const int iy, const int ix) const {
    if constexpr (MediumTag == specfem::element::medium_tag::elastic) {
      return index_mapping(ispec, iz, iy, ix) - elastic_offset;
    } else {
      static_assert(MediumTag == specfem::element::medium_tag::acoustic,
                    "Gravity is stored only for elastic and acoustic media");
      return index_mapping(ispec, iz, iy, ix) - acoustic_offset;
    }
  }

  bool enabled = false;
  /// @brief Assembled point numbering shared with the simulation fields.
  Kokkos::View<int ****, Kokkos::LayoutLeft, Kokkos::DefaultExecutionSpace>
      index_mapping;
  /// @brief First assembled point number of the elastic medium.
  int elastic_offset = 0;
  /// @brief First assembled point number of the acoustic medium.
  int acoustic_offset = 0;
  /// @brief Signed inward gravity at the CMB, m/s^2 (negative).
  type_real minus_g_cmb = 0;
  /// @brief Signed inward gravity at the ICB, m/s^2 (negative).
  type_real minus_g_icb = 0;
  /// @brief Reference outer-core density at the CMB, kg/m^3.
  type_real rho_top_oc = 0;
  /// @brief Reference outer-core density at the ICB, kg/m^3.
  type_real rho_bottom_oc = 0;
  /// @brief Solid gravity vector times reference density, kg/(m^2 s^2).
  Kokkos::View<type_real *[3], Kokkos::LayoutRight> solid_density_gravity;
  /// @brief Solid gravity gradient times density, kg/(m^3 s^2), in
  /// xx, yy, zz, xy, xz, yz order.
  Kokkos::View<type_real *[6], Kokkos::LayoutRight>
      solid_density_gravity_gradient;
  /// @brief Fluid radial direction times -rho*g/kappa, 1/m.
  Kokkos::View<type_real *[3], Kokkos::LayoutRight> fluid_gravity_vector;
  /// @brief Fluid -rho*g/kappa, 1/m, stored only for full gravity.
  Kokkos::View<type_real *> fluid_minus_rho_g_over_kappa;
};

} // namespace specfem::assembly
