#pragma once

#include "specfem/assembly/assembly.hpp"

#include "specfem/mesh.hpp"

namespace specfem::assembly::dim3_impl {

/**
 * @brief Shift material-filled anisotropic properties to unrelaxed moduli.
 *
 * Isotropic materials already carry unrelaxed moduli. Anisotropic elastic
 * elements are shifted here, shear-only and with Cartesian z as the radial
 * axis, once the property container has been filled from the mesh materials.
 * Does nothing when attenuation is disabled or no anisotropic element
 * attenuates.
 *
 * @param mesh Raw Cartesian mesh
 * @param assembly 3-D assembly whose properties and attenuation state are
 * updated
 */
void apply_material_attenuation(
    const specfem::mesh::cartesian3d_mesh &mesh,
    specfem::assembly::assembly<specfem::element::dimension_tag::dim3>
        &assembly);

/**
 * @brief Build element types for a Cartesian mesh.
 *
 * @param mesh Raw Cartesian mesh
 * @param assembly_mesh Assembled mesh
 * @return Element types without globe element context
 */
specfem::assembly::element_types<specfem::element::dimension_tag::dim3>
make_element_types(
    const specfem::mesh::cartesian3d_mesh &mesh,
    const specfem::assembly::mesh<specfem::element::dimension_tag::dim3>
        &assembly_mesh);

/**
 * @brief Build element types for a globe mesh.
 *
 * @param mesh Raw Globe3D mesh
 * @param assembly_mesh Assembled mesh
 * @return Element types carrying the globe element context
 */
specfem::assembly::element_types<specfem::element::dimension_tag::dim3>
make_element_types(
    const specfem::mesh::globe3d_mesh &mesh,
    const specfem::assembly::mesh<specfem::element::dimension_tag::dim3>
        &assembly_mesh);

/**
 * @brief Reference anchor coordinates of a Cartesian mesh.
 *
 * @return An empty view: Cartesian meshes have no reference geometry.
 */
specfem::mesh::control_nodes<
    specfem::element::dimension_tag::dim3>::CoordinatesViewType
reference_anchor_coordinates(const specfem::mesh::cartesian3d_mesh &);

/**
 * @brief Reference anchor coordinates of a globe mesh.
 *
 * @param mesh Raw Globe3D mesh
 * @return The globe reference coordinates, or an empty view if the mesh has
 * no reference geometry
 */
specfem::mesh::control_nodes<
    specfem::element::dimension_tag::dim3>::CoordinatesViewType
reference_anchor_coordinates(const specfem::mesh::globe3d_mesh &mesh);

} // namespace specfem::assembly::dim3_impl
