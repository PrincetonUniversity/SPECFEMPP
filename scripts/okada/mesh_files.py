"""Mesh files: Gmsh for the SPECFEM++ exporter, legacy VTK for ParaView.

The Gmsh file carries the physical groups that ``scripts/export_gmsh3d.py``
reads. gmsh is imported inside ``write_gmsh`` so the rest of the package runs
without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .mesh import Mesh, element_quality

# Gmsh element types: 4-node quadrangle and 8-node hexahedron.
GMSH_QUADRANGLE = 3
GMSH_HEXAHEDRON = 5


def write_gmsh(mesh: Mesh, path: Path) -> None:
    """Write the mesh to a binary Gmsh file with one physical group per face.

    Nodes and elements are added directly to discrete entities, so the node
    coordinates are exactly those of the mesh.
    """
    import gmsh

    path = Path(path)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # ASCII rounds coordinates to 16 digits; binary keeps them exact.
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.add("okada")
        surface_tags = list(range(1, len(mesh.faces) + 1))
        for surface_tag in surface_tags:
            gmsh.model.addDiscreteEntity(2, surface_tag)
        volume_tag = gmsh.model.addDiscreteEntity(3, 1, surface_tags)
        gmsh.model.mesh.addNodes(
            3,
            volume_tag,
            np.arange(1, mesh.summary.node_count + 1, dtype=np.int64),
            mesh.coordinates.ravel(),
        )
        gmsh.model.mesh.addElementsByType(
            volume_tag, GMSH_HEXAHEDRON, [], mesh.hexahedra.ravel()
        )
        gmsh.model.addPhysicalGroup(3, [volume_tag], name="material_1")
        for surface_tag, (name, quadrangles) in zip(surface_tags, mesh.faces.items()):
            gmsh.model.mesh.addElementsByType(
                surface_tag, GMSH_QUADRANGLE, [], quadrangles.ravel()
            )
            gmsh.model.addPhysicalGroup(2, [surface_tag], name=name)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def write_vtk(mesh: Mesh, path: Path) -> None:
    """Write the hexahedra to a legacy ASCII VTK file with their quality."""
    aspect_ratios, scaled_jacobians = element_quality(mesh.coordinates, mesh.hexahedra)
    element_count = mesh.hexahedra.shape[0]
    with open(path, "w") as file:
        file.write("# vtk DataFile Version 3.0\n")
        file.write("Okada benchmark mesh\n")
        file.write("ASCII\n")
        file.write("DATASET UNSTRUCTURED_GRID\n")
        file.write(f"POINTS {mesh.coordinates.shape[0]} double\n")
        np.savetxt(file, mesh.coordinates, fmt="%.17g")
        file.write(f"CELLS {element_count} {9 * element_count}\n")
        cells = np.column_stack(
            (np.full(element_count, 8, dtype=np.int64), mesh.hexahedra - 1)
        )
        np.savetxt(file, cells, fmt="%d")
        file.write(f"CELL_TYPES {element_count}\n")
        np.savetxt(file, np.full(element_count, 12, dtype=np.int64), fmt="%d")
        file.write(f"CELL_DATA {element_count}\n")
        file.write("SCALARS aspect_ratio double 1\n")
        file.write("LOOKUP_TABLE default\n")
        np.savetxt(file, aspect_ratios, fmt="%.17g")
        file.write("SCALARS scaled_jacobian double 1\n")
        file.write("LOOKUP_TABLE default\n")
        np.savetxt(file, scaled_jacobians, fmt="%.17g")


def write_mesh(mesh: Mesh, path: Path) -> None:
    """Write the mesh as Gmsh (.msh) or legacy VTK (.vtk), chosen by the suffix."""
    path = Path(path)
    writers = {".msh": write_gmsh, ".vtk": write_vtk}
    if path.suffix not in writers:
        raise ValueError(f"mesh file suffix must be .msh or .vtk, got {path.name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    writers[path.suffix](mesh, path)
