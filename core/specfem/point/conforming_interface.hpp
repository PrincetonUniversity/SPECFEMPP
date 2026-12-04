#pragma once

#include "specfem/data_access.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::point {

/// @brief Gravity contribution to weakly conforming interface traction.
enum class ConformingGravity { none, cowling };

/**
 * @struct conforming_interface
 * @brief Primary template for coupled interface points
 *
 * @tparam DimensionTag Spatial dimension
 * @tparam InterfaceTag Interface type (elastic-acoustic, acoustic-elastic)
 * @tparam BoundaryTag Boundary condition type
 * @tparam Gravity Cowling is supported only for 3D elastic receivers.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag,
          ConformingGravity Gravity = ConformingGravity::none>
struct conforming_interface;

/**
 * @brief 2D coupled interface point data structure
 *
 * Represents a point on a coupled interface between different physical
 * media in 2D spectral element simulations. Contains geometric data
 * (edge factor and normal vector) needed for interface computations.
 *
 * @tparam InterfaceTag Type of interface (elastic-acoustic or acoustic-elastic)
 * @tparam BoundaryTag Boundary condition applied to the interface
 */
template <specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag>
struct conforming_interface<specfem::element::dimension_tag::dim2, InterfaceTag,
                            BoundaryTag>
    : public specfem::data_access::Accessor<
          specfem::datatype::AccessorType::point,
          specfem::data_access::DataClassType::conforming_interface,
          specfem::element::dimension_tag::dim2, false> {
private:
  /**
   * @brief Base accessor type alias.
   */
  using base_type = specfem::data_access::Accessor<
      specfem::datatype::AccessorType::point,
      specfem::data_access::DataClassType::conforming_interface,
      specfem::element::dimension_tag::dim2, false>;

public:
  /**
   * @brief Dimension tag for 2D specialization.
   */
  static constexpr auto dimension_tag = specfem::element::dimension_tag::dim2;

  /**
   * @brief Connection type between elements.
   */
  static constexpr auto connection_tag =
      specfem::element_connections::type::weakly_conforming;

  /**
   * @brief Interface type (elastic-acoustic or acoustic-elastic).
   */
  static constexpr auto interface_tag = InterfaceTag;

  /**
   * @brief Boundary condition type.
   */
  static constexpr auto boundary_tag = BoundaryTag;

  /**
   * @brief Edge scaling factor for interface computations.
   */
  scalar_type<type_real> edge_factor;

  /**
   * @brief Edge normal vector (2D).
   */
  vector_type<type_real, 2> edge_normal;

  /**
   * @brief Constructs coupled interface point with geometric data.
   *
   * @param edge_factor Scaling factor for the interface edge.
   * @param edge_normal_ Normal vector at the interface edge.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface(const scalar_type<type_real> &edge_factor,
                       const vector_type<type_real, 2> &edge_normal_)
      : edge_factor(edge_factor), edge_normal(edge_normal_) {}

  /**
   * @brief Default constructor.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface() = default;
};

/// @brief Only the elastic receiver uses Cowling boundary traction.
template <ConformingGravity Gravity> struct CowlingCoefficients {};

template <> struct CowlingCoefficients<ConformingGravity::cowling> {
  /// @brief Outer-core boundary density converting potential to pressure.
  type_real pressure_density = 1;
  /// @brief Signed density times boundary gravity (opposite signs at CMB/ICB).
  type_real gravity_factor = 0;
};

/**
 * @brief 3D coupled interface point data structure
 *
 * Represents a point on a coupled interface between different physical
 * media in 3D spectral element simulations. Contains geometric data
 * (face factor and normal vector) needed for interface computations.
 *
 * @tparam InterfaceTag Type of interface (elastic-acoustic or acoustic-elastic)
 * @tparam BoundaryTag Boundary condition applied to the interface
 */
template <specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag, ConformingGravity Gravity>
  requires(Gravity == ConformingGravity::none ||
           InterfaceTag ==
               specfem::element_coupling::interface_tag::elastic_acoustic)
struct conforming_interface<specfem::element::dimension_tag::dim3, InterfaceTag,
                            BoundaryTag, Gravity>
    : public specfem::data_access::Accessor<
          specfem::datatype::AccessorType::point,
          specfem::data_access::DataClassType::conforming_interface,
          specfem::element::dimension_tag::dim3, false>,
      public CowlingCoefficients<Gravity> {
private:
  /**
   * @brief Base accessor type alias.
   */
  using base_type = specfem::data_access::Accessor<
      specfem::datatype::AccessorType::point,
      specfem::data_access::DataClassType::conforming_interface,
      specfem::element::dimension_tag::dim3, false>;

public:
  /// @brief Selects geometry-only or Cowling coefficient loads.
  static constexpr auto gravity = Gravity;

  /**
   * @brief Dimension tag for 3D specialization.
   */
  static constexpr auto dimension_tag = specfem::element::dimension_tag::dim3;

  /**
   * @brief Connection type between elements.
   */
  static constexpr auto connection_tag =
      specfem::element_connections::type::weakly_conforming;

  /**
   * @brief Interface type (elastic-acoustic or acoustic-elastic).
   */
  static constexpr auto interface_tag = InterfaceTag;

  /**
   * @brief Boundary condition type.
   */
  static constexpr auto boundary_tag = BoundaryTag;

  /**
   * @brief Product of the two tangential GLL weights (no surface Jacobian).
   */
  scalar_type<type_real> face_factor;

  /**
   * @brief Self-outward normal multiplied by the surface Jacobian (3D).
   */
  vector_type<type_real, 3> face_normal;

  /// @brief Construct a geometry-only interface point.
  KOKKOS_INLINE_FUNCTION
  conforming_interface(const scalar_type<type_real> &face_factor_,
                       const vector_type<type_real, 3> &face_normal_)
      : face_factor(face_factor_), face_normal(face_normal_) {}

  /**
   * @brief Construct an elastic-receiver point with Cowling coefficients.
   *
   * @param face_factor_ Scaling factor for the interface face.
   * @param face_normal_ Normal vector at the interface face.
   * @param pressure_density_ Boundary fluid density multiplier.
   * @param gravity_factor_ Signed boundary gravity coupling factor.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface(const scalar_type<type_real> &face_factor_,
                       const vector_type<type_real, 3> &face_normal_,
                       type_real pressure_density_, type_real gravity_factor_)
    requires(Gravity == ConformingGravity::cowling)
      : CowlingCoefficients<Gravity>{ pressure_density_, gravity_factor_ },
        face_factor(face_factor_), face_normal(face_normal_) {}

  /**
   * @brief Default constructor.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface() = default;
};

} // namespace specfem::point
