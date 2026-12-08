#pragma once

#include "impl/adjacency_graph.hpp"
#include "impl/control_nodes.hpp"
#include "impl/coordinate_projection.hpp"
#include "impl/free_surface_geometry.hpp"
#include "impl/mesh_to_compute_mapping.hpp"
#include "impl/points.hpp"
#include "impl/shape_functions.hpp"

#include "specfem/assembly/mesh/impl/quadrature.hpp"
#include "specfem/mesh.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>
#include <vector>

namespace specfem::assembly {

/**
 * @brief 3D assembly mesh for spectral element computations.
 *
 * Combines mesh components (points, control nodes, shape functions, quadrature)
 * for efficient 3D hexahedral spectral element assembly operations.
 *
 * Inherits functionality from:
 * - points: Quadrature point coordinates and indexing
 * - quadrature: GLL quadrature points and weights
 * - control_nodes: Element control node data
 * - shape_functions: Shape function values and derivatives
 *
 * Also carries the coordinate @ref projection and the @ref free_surface
 * geometry, so source/receiver placement resolves without the raw mesh.
 *
 * @see specfem::mesh::mesh
 */
template <>
struct mesh<specfem::element::dimension_tag::dim3>
    : public specfem::assembly::mesh_impl::mesh_to_compute_mapping<
          specfem::element::dimension_tag::dim3>,
      public specfem::assembly::mesh_impl::points<
          specfem::element::dimension_tag::dim3>,
      public specfem::assembly::mesh_impl::quadrature<
          specfem::element::dimension_tag::dim3>,
      public specfem::assembly::mesh_impl::control_nodes<
          specfem::element::dimension_tag::dim3>,
      public specfem::assembly::mesh_impl::shape_functions<
          specfem::element::dimension_tag::dim3>,
      public specfem::assembly::mesh_impl::adjacency_graph<
          specfem::element::dimension_tag::dim3> {

public:
  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;
  constexpr static int ndim = 3;

  int nspec; ///< Number of spectral elements
  int ngnod; ///< Number of control nodes per element

  specfem::mesh_entity::element<dimension_tag> element_grid; ///< 3D GLL grid
                                                             ///< info

  specfem::assembly::mesh_impl::coordinate_projection
      projection; ///< Coordinate projection the mesh was built with (UTM,
                  ///< globe, or pass-through); drives source/receiver placement

  specfem::assembly::mesh_impl::free_surface_geometry
      free_surface; ///< Outer free surface as geometry, for depth placement

  /**
   * @brief Default constructor.
   */
  mesh() = default;

  /**
   * @brief Constructor from mesh components.
   *
   * Builds 3D assembly mesh from source mesh data.
   *
   * @param nspec Number of spectral elements
   * @param ngnod Number of control nodes per element
   * @param ngllz Number of GLL points in z direction
   * @param nglly Number of GLL points in y direction
   * @param ngllx Number of GLL points in x direction
   * @param adjacency_graph Element connectivity
   * @param control_nodes Element control node data
   * @param quadrature GLL quadrature information
   * @param reference_anchor_coordinates Optional reference (undeformed)
   * anchor coordinates indexed by global anchor node; when non-empty, the
   * reference GLL coordinates are built for model sampling, otherwise
   * `reference_coord` aliases the final coordinates
   */
  mesh(const int nspec, const int ngnod, const int ngllz, const int nglly,
       const int ngllx, const specfem::mesh::tags<dimension_tag> &tags,
       const specfem::mesh::adjacency_graph<dimension_tag> &adjacency_graph,
       const specfem::mesh::control_nodes<dimension_tag> &control_nodes,
       const specfem::quadrature::quadratures &quadrature,
       const specfem::mesh::control_nodes<dimension_tag>::CoordinatesViewType
           &reference_anchor_coordinates = {});

  /** @overload */
  mesh(const int nspec, const int ngnod, const int ngllz, const int nglly,
       const int ngllx, const specfem::mesh::tags<dimension_tag> &tags,
       const specfem::mesh::adjacency_graph<dimension_tag> &adjacency_graph,
       const specfem::mesh::control_nodes<dimension_tag> &control_nodes,
       const specfem::quadrature::GllRule<type_real> &quadrature,
       const specfem::mesh::control_nodes<dimension_tag>::CoordinatesViewType
           &reference_anchor_coordinates = {});

private:
  mesh(
      const int nspec, const int ngnod, const int ngllz, const int nglly,
      const int ngllx, const specfem::mesh::tags<dimension_tag> &tags,
      const specfem::mesh::adjacency_graph<dimension_tag> &adjacency_graph,
      const specfem::mesh::control_nodes<dimension_tag> &control_nodes,
      const specfem::assembly::mesh_impl::quadrature<dimension_tag> &quadrature,
      const specfem::mesh::control_nodes<dimension_tag>::CoordinatesViewType
          &reference_anchor_coordinates);
};

} // namespace specfem::assembly
