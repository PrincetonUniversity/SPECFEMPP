#pragma once

#include "specfem/data_access.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/enums.hpp"
#include "specfem/point/interface_gravity.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::point {

/**
 * @struct conforming_interface
 * @brief Primary template for coupled interface points
 *
 * @tparam DimensionTag Spatial dimension
 * @tparam InterfaceTag Interface type (elastic-acoustic, acoustic-elastic)
 * @tparam BoundaryTag Boundary condition type
 * @tparam GravityTag Gravity approximation of the self element
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag,
          specfem::element::gravity_tag GravityTag =
              specfem::element::gravity_tag::none>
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
 * @tparam GravityTag Gravity approximation of the self element; only @c none
 *                    exists in 2D
 */
template <specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag,
          specfem::element::gravity_tag GravityTag>
struct conforming_interface<specfem::element::dimension_tag::dim2, InterfaceTag,
                            BoundaryTag, GravityTag>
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
   * @brief Gravity approximation of the self element.
   */
  static constexpr auto gravity_tag = GravityTag;

  /**
   * @brief Gravity data type of the point; empty in 2D.
   */
  using gravity_type =
      specfem::point::interface_gravity<dimension_tag, InterfaceTag,
                                        GravityTag>;

  /**
   * @brief Edge scaling factor for interface computations.
   */
  scalar_type<type_real> edge_factor;

  /**
   * @brief Edge normal vector (2D).
   */
  vector_type<type_real, 2> edge_normal;

  /**
   * @brief Gravity data of the point (see @c gravity_type).
   */
  gravity_type gravity;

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

/**
 * @brief 3D coupled interface point data structure
 *
 * Represents a point on a coupled interface between different physical
 * media in 3D spectral element simulations. Contains geometric data
 * (face factor and normal vector) needed for interface computations.
 *
 * @tparam InterfaceTag Type of interface (elastic-acoustic or acoustic-elastic)
 * @tparam BoundaryTag Boundary condition applied to the interface
 * @tparam GravityTag Gravity approximation of the self element; selects the
 *                    gravity data the point carries
 */
template <specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag,
          specfem::element::gravity_tag GravityTag>
struct conforming_interface<specfem::element::dimension_tag::dim3, InterfaceTag,
                            BoundaryTag, GravityTag>
    : public specfem::data_access::Accessor<
          specfem::datatype::AccessorType::point,
          specfem::data_access::DataClassType::conforming_interface,
          specfem::element::dimension_tag::dim3, false> {
private:
  /**
   * @brief Base accessor type alias.
   */
  using base_type = specfem::data_access::Accessor<
      specfem::datatype::AccessorType::point,
      specfem::data_access::DataClassType::conforming_interface,
      specfem::element::dimension_tag::dim3, false>;

public:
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
   * @brief Gravity approximation of the self element.
   */
  static constexpr auto gravity_tag = GravityTag;

  /**
   * @brief Gravity data type of the point; empty without gravity terms.
   */
  using gravity_type =
      specfem::point::interface_gravity<dimension_tag, InterfaceTag,
                                        GravityTag>;

  /**
   * @brief Product of the two tangential GLL weights (no surface Jacobian).
   */
  scalar_type<type_real> face_factor;

  /**
   * @brief Self-outward normal multiplied by the surface Jacobian (3D).
   */
  vector_type<type_real, 3> face_normal;

  /**
   * @brief Gravity data of the point (see @c gravity_type).
   */
  gravity_type gravity;

  /**
   * @brief Constructs coupled interface point with geometric data.
   *
   * @param face_factor_ Scaling factor for the interface face.
   * @param face_normal_ Normal vector at the interface face.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface(const scalar_type<type_real> &face_factor_,
                       const vector_type<type_real, 3> &face_normal_)
      : face_factor(face_factor_), face_normal(face_normal_) {}

  /**
   * @brief Constructs coupled interface point with geometric and gravity
   * data.
   *
   * @param face_factor_ Scaling factor for the interface face.
   * @param face_normal_ Normal vector at the interface face.
   * @param gravity_ Gravity data of the point.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface(const scalar_type<type_real> &face_factor_,
                       const vector_type<type_real, 3> &face_normal_,
                       const gravity_type &gravity_)
      : face_factor(face_factor_), face_normal(face_normal_),
        gravity(gravity_) {}

  /**
   * @brief Default constructor.
   */
  KOKKOS_INLINE_FUNCTION
  conforming_interface() = default;
};

} // namespace specfem::point
