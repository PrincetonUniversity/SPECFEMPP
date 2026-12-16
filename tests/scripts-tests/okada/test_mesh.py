import dataclasses

import numpy as np
import pytest

from okada.cli import build_parser, main
from okada.mesh import (
    HEXAHEDRON_FACES,
    build_mesh,
    check_scaled_jacobians,
    element_quality,
)
from okada.mesh_files import GMSH_HEXAHEDRON, write_mesh

BOUNDARY_NAMES = (
    "material_1",
    "abs_xmin",
    "abs_xmax",
    "abs_ymin",
    "abs_ymax",
    "abs_bottom",
    "free_or_abs_zmax",
)
PARAMETERS = dict(
    element_size=4000.0,
    reach=40000.0,
    depth=30000.0,
    growth=1.5,
    core_half_width=12000.0,
    core_depth=12000.0,
)
# Each boundary group's coordinate axis and the value it holds on its plane.
BOUNDARY_PLANES = {
    "abs_xmin": (0, -PARAMETERS["reach"]),
    "abs_xmax": (0, PARAMETERS["reach"]),
    "abs_ymin": (1, -PARAMETERS["reach"]),
    "abs_ymax": (1, PARAMETERS["reach"]),
    "abs_bottom": (2, -PARAMETERS["depth"]),
    "free_or_abs_zmax": (2, 0.0),
}


@pytest.fixture
def mesh(fault):
    return build_mesh(fault, **PARAMETERS)


@pytest.fixture
def box_mesh(fault):
    return build_mesh(fault, **PARAMETERS, shape="box")


def sorted_rows(quadrangles):
    return np.unique(np.sort(quadrangles, axis=1), axis=0, return_counts=True)


def test_hexahedra_are_positively_oriented(mesh):
    _, scaled_jacobians = element_quality(mesh.coordinates, mesh.hexahedra)
    assert np.all(scaled_jacobians > 0.0)


def test_every_node_is_used_once(mesh):
    assert np.unique(mesh.coordinates, axis=0).shape[0] == mesh.summary.node_count
    used = np.unique(mesh.hexahedra)
    np.testing.assert_array_equal(used, np.arange(1, mesh.summary.node_count + 1))


def test_mesh_is_watertight_and_conforming(mesh):
    element_faces = mesh.hexahedra[:, HEXAHEDRON_FACES].reshape(-1, 4)
    faces, counts = sorted_rows(element_faces)
    assert set(counts) == {1, 2}
    boundary, boundary_counts = sorted_rows(np.concatenate(list(mesh.faces.values())))
    assert np.all(boundary_counts == 1)
    np.testing.assert_array_equal(boundary, faces[counts == 1])


def mesh_volume(mesh):
    # Two-point Gauss integration of the trilinear Jacobian is exact.
    signs = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]
        + [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.float64,
    )
    corners = mesh.coordinates[mesh.hexahedra - 1]
    volume = 0.0
    for point in signs / np.sqrt(3.0):
        factors = 1.0 + signs * point
        derivatives = np.stack(
            [
                signs[:, axis] * np.prod(np.delete(factors, axis, axis=1), axis=1)
                for axis in range(3)
            ],
            axis=1,
        )
        jacobians = np.einsum("eci,cj->eij", corners, derivatives / 8.0)
        volume += np.linalg.det(jacobians).sum()
    return volume


def test_box_mesh_volume_is_the_box(box_mesh):
    box = (2.0 * PARAMETERS["reach"]) ** 2 * PARAMETERS["depth"]
    assert mesh_volume(box_mesh) == pytest.approx(box, rel=1e-12)


def test_box_mesh_boundary_faces_lie_on_their_planes_and_face_out(box_mesh):
    assert list(box_mesh.faces) == list(BOUNDARY_NAMES[1:])
    for name, (axis, value) in BOUNDARY_PLANES.items():
        points = box_mesh.coordinates[box_mesh.faces[name] - 1]
        np.testing.assert_array_equal(points[:, :, axis], value)
        normals = np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
        outward = 1.0 if value == 0.0 else np.sign(value)
        assert np.all(normals[:, axis] * outward > 0.0)


def test_box_mesh_core_is_uniform_and_layers_are_graded(box_mesh):
    mesh = box_mesh
    size = PARAMETERS["element_size"]
    x_count, y_count, z_count = mesh.summary.core_element_counts
    core_count = x_count * y_count * z_count
    corners = mesh.coordinates[mesh.hexahedra[:core_count] - 1]
    np.testing.assert_allclose(corners[:, 6] - corners[:, 0], size, rtol=1e-12)
    np.testing.assert_allclose(corners.max(axis=1) - corners.min(axis=1), size)

    x_coordinates, y_coordinates, z_coordinates = mesh.coordinates.T
    on_x_axis = (
        (y_coordinates == 0.0)
        & (z_coordinates == 0.0)
        & (x_coordinates >= PARAMETERS["core_half_width"])
    )
    shells = np.sort(x_coordinates[on_x_axis])
    assert shells.size == mesh.summary.layer_count + 1
    thicknesses = np.diff(shells)
    assert thicknesses[0] == pytest.approx(size, rel=1e-12)
    ratios = thicknesses[1:] / thicknesses[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-9)
    assert 1.0 < ratios[0] <= PARAMETERS["growth"]


@pytest.mark.parametrize("depth", [PARAMETERS["depth"], PARAMETERS["reach"]])
def test_outer_boundary_is_the_half_ellipsoid(fault, depth):
    mesh = build_mesh(fault, **{**PARAMETERS, "depth": depth})
    reach = PARAMETERS["reach"]
    outer = np.concatenate([mesh.faces[name] for name in BOUNDARY_NAMES[1:-1]]).ravel()
    x_coordinates, y_coordinates, z_coordinates = mesh.coordinates[outer - 1].T
    np.testing.assert_allclose(
        (x_coordinates / reach) ** 2
        + (y_coordinates / reach) ** 2
        + (z_coordinates / depth) ** 2,
        1.0,
        rtol=1e-12,
    )
    half_ellipsoid = 2.0 / 3.0 * np.pi * reach**2 * depth
    assert 0.9 * half_ellipsoid < mesh_volume(mesh) < half_ellipsoid


def test_free_surface_is_flat_and_everything_else_below(mesh):
    surface = np.unique(mesh.faces["free_or_abs_zmax"])
    z_coordinates = mesh.coordinates[:, 2]
    np.testing.assert_array_equal(z_coordinates[surface - 1], 0.0)
    assert not np.any(np.signbit(z_coordinates[surface - 1]))
    below = np.ones(mesh.summary.node_count, dtype=bool)
    below[surface - 1] = False
    assert np.all(z_coordinates[below] < 0.0)


@pytest.mark.parametrize("element_size", [4000.0, 2000.0])
def test_default_mesh_is_not_skewed(fault, element_size):
    defaults = build_parser().parse_args(["mesh"])
    mesh = build_mesh(
        fault,
        element_size=element_size,
        reach=defaults.reach,
        depth=defaults.depth,
        growth=defaults.growth,
        core_half_width=defaults.core_half_width,
        core_depth=defaults.core_depth,
    )
    # 0.717 at 4000 m and 0.721 at 2000 m; the box-shaped layers reach 0.558.
    assert mesh.summary.smallest_scaled_jacobian > 0.7


def test_fault_outside_the_rounded_core_is_rejected(fault):
    # Near the core's bottom corner: inside the box core, outside the rounded one.
    corner_fault = dataclasses.replace(fault, centre=(8500.0, 9000.0, -9000.0))
    build_mesh(corner_fault, **PARAMETERS, shape="box")
    with pytest.raises(ValueError, match="fault"):
        build_mesh(corner_fault, **PARAMETERS)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(core_half_width=1000.0), "fault"),
        (dict(core_depth=4000.0), "fault"),
        (dict(element_size=5000.0), "multiple"),
        (dict(reach=12000.0), "reach"),
        (dict(depth=12000.0), "depth"),
        (dict(growth=1.0), "growth"),
        (dict(element_size=-1.0), "positive"),
        (dict(reach=13000.0), "cannot start"),
        (dict(core_roundness=1.0), "roundness"),
        (dict(core_roundness=0.0), "roundness"),
        (dict(shape="box", core_roundness=0.5), "roundness"),
        (dict(shape="cylinder"), "shape"),
    ],
    ids=[
        "core narrower than the fault",
        "core above the fault bottom",
        "core not a multiple of the element size",
        "no layers sideways",
        "no layers below",
        "no growth",
        "negative element size",
        "stretch too short to grade",
        "fully round core",
        "square core",
        "roundness for the box",
        "unknown shape",
    ],
)
def test_invalid_parameters_are_rejected(fault, changes, message):
    with pytest.raises(ValueError, match=message):
        build_mesh(fault, **{**PARAMETERS, **changes})


def test_core_roundness_with_the_box_is_rejected_on_the_command_line(tmp_path):
    arguments = ["mesh", "--shape", "box", "--core-roundness", "0.5"]
    with pytest.raises(SystemExit, match="roundness"):
        main(arguments + ["--output", str(tmp_path / "okada.vtk")])


def test_inverted_mesh_is_rejected_on_the_command_line(tmp_path):
    path = tmp_path / "okada.msh"
    arguments = ["mesh", "--reach", "22000", "--depth", "22000"]
    with pytest.raises(SystemExit, match=r"\d+ of \d+ hexahedra.*increase the reach"):
        main(arguments + ["--output", str(path)])
    assert not path.exists()


@pytest.mark.parametrize("invalid", [0.0, -0.5, np.nan])
def test_invalid_scaled_jacobians_are_rejected(invalid):
    with pytest.raises(ValueError, match="1 of 3 hexahedra"):
        check_scaled_jacobians(np.array([0.9, invalid, 0.7]))


def test_written_vtk(mesh, tmp_path):
    path = tmp_path / "okada.vtk"
    write_mesh(mesh, path)
    lines = path.read_text().splitlines()
    summary = mesh.summary

    points = lines.index(f"POINTS {summary.node_count} double")
    cells = lines.index(f"CELLS {summary.element_count} {9 * summary.element_count}")
    assert cells == points + 1 + summary.node_count
    aspect = lines.index("SCALARS aspect_ratio double 1")
    scaled = lines.index("SCALARS scaled_jacobian double 1")
    aspect_ratios = np.array(lines[aspect + 2 : scaled], dtype=np.float64)
    scaled_jacobians = np.array(lines[scaled + 2 :], dtype=np.float64)
    assert aspect_ratios.size == scaled_jacobians.size == summary.element_count
    assert aspect_ratios.max() == summary.largest_aspect_ratio
    assert scaled_jacobians.min() == summary.smallest_scaled_jacobian


def test_unknown_mesh_suffix_is_rejected(mesh, tmp_path):
    with pytest.raises(ValueError, match=r"\.msh or \.vtk"):
        write_mesh(mesh, tmp_path / "okada.obj")


def test_written_mesh(mesh, tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "okada.msh"
    write_mesh(mesh, path)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))
        names = {
            gmsh.model.getPhysicalName(dimension, tag)
            for dimension, tag in gmsh.model.getPhysicalGroups()
        }
        element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    finally:
        gmsh.finalize()
    assert names == set(BOUNDARY_NAMES)
    assert list(element_types) == [GMSH_HEXAHEDRON]
    assert len(element_tags[0]) == mesh.summary.element_count
    order = np.argsort(node_tags)
    np.testing.assert_array_equal(coordinates.reshape(-1, 3)[order], mesh.coordinates)
