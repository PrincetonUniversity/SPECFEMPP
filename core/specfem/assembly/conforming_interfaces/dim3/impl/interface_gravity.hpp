#pragma once

#include "specfem/assembly/element_intersections.hpp"
#include "specfem/assembly/element_types.hpp"
#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/enums.hpp"
#include "specfem/point/interface_gravity.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::assembly::conforming_interfaces_impl {

/**
 * @brief Gravity data of the faces of one (interface, gravity) combination.
 *
 * The primary template stores nothing and its fill and load are no-ops: it
 * is used when the self elements carry no gravity or the interface has no
 * boundary-gravity term. Specializations store the data of a combination
 * and fill the matching `specfem::point::interface_gravity`.
 *
 * @tparam DimensionTag Spatial dimension.
 * @tparam InterfaceTag Interface type; its self medium receives the term.
 * @tparam GravityTag Gravity approximation of the self elements.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::gravity_tag GravityTag>
struct InterfaceGravity {
  /// @brief Self faces of a combination, on the host.
  using FaceViewType = typename specfem::assembly::element_intersections<
      DimensionTag>::FaceViewType::host_mirror_type;

  InterfaceGravity() = default;

  /**
   * @brief Nothing to store.
   *
   * @param self_faces Self faces of the combination.
   * @param element_types Tags of the self elements.
   * @param gravity Gravity data of the assembly.
   */
  InterfaceGravity(
      const FaceViewType & /*self_faces*/,
      const specfem::assembly::element_types<DimensionTag> & /*element_types*/,
      const specfem::assembly::Gravity<DimensionTag> & /*gravity*/) {}

  /**
   * @brief Nothing to load.
   *
   * @tparam on_device Whether to read the device or the host views.
   * @tparam PointType Empty interface gravity point.
   * @param iface Face index within the combination.
   * @param point Point to fill.
   */
  template <bool on_device, typename PointType>
  KOKKOS_FORCEINLINE_FUNCTION void load(const int /*iface*/,
                                        PointType & /*point*/) const {}
};

/**
 * @brief Cowling boundary factor of the 3D fluid-solid faces whose solid
 * (self) element carries Cowling gravity: the CMB and the ICB.
 *
 * Stores one factor per face, `Gravity::solid_boundary_factor` of the
 * region of the solid element.
 */
template <>
struct InterfaceGravity<
    specfem::element::dimension_tag::dim3,
    specfem::element_coupling::interface_tag::elastic_acoustic,
    specfem::element::gravity_tag::cowling> {
  static constexpr auto dimension_tag = specfem::element::dimension_tag::dim3;

  /// @brief Self faces of a combination, on the host.
  using FaceViewType = typename specfem::assembly::element_intersections<
      dimension_tag>::FaceViewType::host_mirror_type;
  /// @brief Point filled by this container.
  using PointType = specfem::point::interface_gravity<
      dimension_tag, specfem::element_coupling::interface_tag::elastic_acoustic,
      specfem::element::gravity_tag::cowling>;
  /// @brief View type of the per-face factors: (nfaces).
  using FactorView =
      Kokkos::View<type_real *, Kokkos::DefaultExecutionSpace::memory_space>;

  FactorView factor;                     ///< Boundary factor per face.
  FactorView::host_mirror_type h_factor; ///< Host mirror of @c factor.

  InterfaceGravity() = default;

  /**
   * @brief Set the boundary factor of every face from its solid element.
   *
   * @param self_faces Solid-side faces of the combination.
   * @param element_types Region tags of the solid elements.
   * @param gravity Gravity data with the CMB/ICB boundary scalars.
   * @throws std::runtime_error if a solid element is in neither the
   * crust-mantle nor the inner core.
   */
  InterfaceGravity(
      const FaceViewType &self_faces,
      const specfem::assembly::element_types<dimension_tag> &element_types,
      const specfem::assembly::Gravity<dimension_tag> &gravity)
      : factor("specfem::assembly::coupled_interfaces::gravity_factor",
               self_faces.N),
        h_factor(Kokkos::create_mirror_view(factor)) {
    for (int iface = 0; iface < self_faces.N; ++iface) {
      h_factor(iface) = gravity.solid_boundary_factor(
          element_types.get_region_tag(self_faces.element_index(iface)));
    }
    Kokkos::deep_copy(factor, h_factor);
  }

  /**
   * @brief Load the boundary factor of a face.
   *
   * @tparam on_device Whether to read the device or the host view.
   * @param iface Face index within the combination.
   * @param point Point to fill.
   */
  template <bool on_device>
  KOKKOS_FORCEINLINE_FUNCTION void load(const int iface,
                                        PointType &point) const {
    if constexpr (on_device) {
      point.gravity_factor = factor(iface);
    } else {
      point.gravity_factor = h_factor(iface);
    }
  }
};

} // namespace specfem::assembly::conforming_interfaces_impl
