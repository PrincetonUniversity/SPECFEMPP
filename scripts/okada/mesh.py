"""Hexahedral mesh of the clamped domain for the static fault benchmark.

Around the fault sits a core of element_size elements. Layers of hexahedra
wrap the core's four sides and bottom like the skins of an onion and thicken
geometrically outward. For the half-sphere the core is uniform but partly
rounded, as the central cube of a cubed-sphere mesh is, and the layers finish
the rounding: the outermost one is the half-ellipsoid
(x / reach)^2 + (y / reach)^2 + (z / depth)^2 = 1, z <= 0, a half-sphere when
depth = reach. For the box nothing is rounded and the layers end on the box
x, y in [-reach, reach], z in [-depth, 0]. The free surface z = 0 stays flat.
Every layer has the same element count, so the mesh is conforming without
transition elements. ``build_mesh`` returns the mesh as arrays;
``mesh_files`` writes them.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .fault import Fault, fault_corners, whole_count
from .shapes import check_shape

RATIO_BISECTION_STEPS = 200
DEFAULT_CORE_ROUNDNESS = 0.5


@dataclasses.dataclass(frozen=True)
class MeshSummary:
    """Sizes and worst element quality of a mesh, as in ``element_quality``."""

    element_count: int
    node_count: int
    largest_aspect_ratio: float
    smallest_scaled_jacobian: float
    core_element_counts: tuple[int, int, int]
    layer_count: int


@dataclasses.dataclass(frozen=True)
class Mesh:
    """Node coordinates, 1-based Gmsh HEX8 hexahedra and outward boundary faces."""

    coordinates: np.ndarray
    hexahedra: np.ndarray
    faces: dict[str, np.ndarray]
    summary: MeshSummary


def check_spacing(element_size: float, growth: float) -> None:
    """Require a positive element size and a growth factor above one."""
    if not element_size > 0.0:
        raise ValueError(f"element size must be positive, got {element_size:g} m")
    if not growth > 1.0:
        raise ValueError(f"growth must exceed 1, got {growth:g}")


def layer_sum(ratio: float, layers: int) -> float:
    """1 + ratio + ... + ratio**(layers - 1)."""
    return float(np.sum(ratio ** np.arange(layers, dtype=np.float64)))


def graded_offsets(element_size: float, length: float, growth: float) -> np.ndarray:
    """Node distances from the core edge across a graded stretch of `length`.

    The fewest layers that reach `length` growing by at most `growth`; their
    common ratio is chosen so the first layer is element_size and the last
    node is exactly `length`. The core edge itself is not included.
    """
    check_spacing(element_size, growth)
    if length == 0.0:
        return np.empty(0, dtype=np.float64)
    if not length > 0.0:
        raise ValueError(f"graded length must not be negative, got {length:g} m")

    target = length / element_size
    layers = 1
    while layer_sum(growth, layers) < target:
        layers += 1
    if layers > target * (1.0 + 1e-12):
        raise ValueError(
            f"a graded stretch of {length:g} m cannot start at element size "
            f"{element_size:g} m: it needs {layers} layer(s) at growth "
            f"{growth:g}, and that many uniform layers already overshoot it"
        )

    lower, upper = 1.0, growth
    for _ in range(RATIO_BISECTION_STEPS):
        middle = 0.5 * (lower + upper)
        if layer_sum(middle, layers) < target:
            lower = middle
        else:
            upper = middle
    ratio = 0.5 * (lower + upper)

    offsets = element_size * np.cumsum(ratio ** np.arange(layers, dtype=np.float64))
    offsets[-1] = length
    return offsets


def check_roundness(core_roundness: float) -> None:
    """Require a core roundness strictly between 0 and 1.

    0 would leave a square core inside round layers; 1 collapses the core's
    corner elements.
    """
    if not 0.0 < core_roundness < 1.0:
        raise ValueError(
            f"core roundness must lie strictly between 0 and 1, got {core_roundness:g}"
        )


def check_core(fault: Fault, core_half_width: float, core_depth: float) -> None:
    """Require the box-shaped core to contain the fault strictly."""
    corners = fault_corners(fault)
    horizontal_extent = float(np.max(np.abs(corners[:, :2])))
    if not core_half_width > horizontal_extent:
        raise ValueError(
            f"core half-width {core_half_width:g} m must exceed the fault's "
            f"horizontal extent {horizontal_extent:g} m"
        )
    deepest = float(np.min(corners[:, 2]))
    if not -core_depth < deepest:
        raise ValueError(
            f"core depth {core_depth:g} m must lie below the fault bottom at "
            f"z = {deepest:g} m"
        )


def check_rounded_core(
    fault: Fault, core_half_width: float, core_depth: float, core_roundness: float
) -> None:
    """Require the rounded core to contain the fault strictly."""
    check_core(fault, core_half_width, core_depth)
    corners = fault_corners(fault)
    # On the core surface max|q| = 1 and |q|_2 <= sqrt(3), which bounds the rounding.
    inscribed = 1.0 - core_roundness * (1.0 - 1.0 / np.sqrt(3.0))
    normalised = corners / np.array([core_half_width, core_half_width, core_depth])
    farthest = float(np.max(np.abs(normalised)))
    if not farthest < inscribed:
        raise ValueError(
            f"the fault reaches {farthest:.3f} of the core's half-width or depth, "
            f"but the core rounded by {core_roundness:g} is only guaranteed to "
            f"contain {inscribed:.3f}"
        )


def shell_sizes(
    element_size: float,
    reach: float,
    depth: float,
    growth: float,
    core_half_width: float,
    core_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Half-widths and depths of the shells, from the core's surface to the box.

    The half-widths grow from core_half_width to reach in layers starting at
    element_size; each depth lies the same fraction of the way from
    core_depth to depth.
    """
    if not reach > core_half_width:
        raise ValueError(
            f"reach {reach:g} m must exceed the core half-width {core_half_width:g} m"
        )
    if not depth > core_depth:
        raise ValueError(
            f"depth {depth:g} m must exceed the core depth {core_depth:g} m"
        )
    offsets = graded_offsets(element_size, reach - core_half_width, growth)
    half_widths = core_half_width + np.concatenate(([0.0], offsets))
    half_widths[-1] = reach
    fractions = (half_widths - core_half_width) / (reach - core_half_width)
    depths = core_depth + fractions * (depth - core_depth)
    depths[-1] = depth
    return half_widths, depths


def round_toward_sphere(
    positions: np.ndarray, semi_axes: np.ndarray, blend: np.ndarray | float
) -> np.ndarray:
    """Move points from a box-shaped surface toward a sphere, in normalised terms.

    With q = positions / semi_axes, each point becomes
    q * ((1 - blend) + blend * max|q| / |q|_2) in normalised coordinates: blend 0
    keeps it, blend 1 puts it on the sphere of radius max|q|. The scaling is
    applied to the positions themselves, so blend 0 and z = 0 stay exact.
    """
    normalised = positions / semi_axes
    box_norm = np.max(np.abs(normalised), axis=-1)
    length = np.linalg.norm(normalised, axis=-1)
    at_origin = length == 0.0
    to_sphere = np.where(at_origin, 1.0, box_norm / np.where(at_origin, 1.0, length))
    multiplier = (1.0 - blend) + blend * to_sphere
    return positions * multiplier[..., np.newaxis]


# Corners of a Gmsh HEX8 element: 0 to 3 go round the bottom, counter-clockwise
# seen from above, and 4 to 7 lie above them in the same order.
HEXAHEDRON_EDGES = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ]
)
# The three neighbours of each corner, ordered so their edges are right-handed.
CORNER_NEIGHBOURS = np.array(
    [
        [1, 3, 4],
        [2, 0, 5],
        [3, 1, 6],
        [0, 2, 7],
        [7, 5, 0],
        [4, 6, 1],
        [5, 7, 2],
        [6, 4, 3],
    ]
)
# The six faces of a hexahedron, each with its normal pointing out.
HEXAHEDRON_FACES = np.array(
    [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
)


def element_quality(
    coordinates: np.ndarray, hexahedra: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Aspect ratio and scaled Jacobian of every hexahedron.

    The aspect ratio is the longest of the 12 edges over the shortest. The
    scaled Jacobian is the smallest over the 8 corners of the determinant of
    the three unit edge vectors leaving the corner; it is 1 for a brick and not
    positive when the element is inverted.
    """
    corners = coordinates[hexahedra - 1]
    edges = corners[:, HEXAHEDRON_EDGES[:, 1]] - corners[:, HEXAHEDRON_EDGES[:, 0]]
    edge_lengths = np.linalg.norm(edges, axis=-1)
    aspect_ratios = edge_lengths.max(axis=1) / edge_lengths.min(axis=1)
    corner_edges = corners[:, CORNER_NEIGHBOURS] - corners[:, :, np.newaxis]
    unit_edges = corner_edges / np.linalg.norm(corner_edges, axis=-1, keepdims=True)
    scaled_jacobians = np.linalg.det(unit_edges).min(axis=1)
    return aspect_ratios, scaled_jacobians


def check_scaled_jacobians(scaled_jacobians: np.ndarray) -> None:
    """Reject a mesh with inverted or degenerate hexahedra."""
    invalid_count = int(np.count_nonzero(~(scaled_jacobians > 0.0)))
    if invalid_count > 0:
        raise ValueError(
            f"{invalid_count} of {scaled_jacobians.size} hexahedra have a scaled "
            "Jacobian that is not positive or not finite; increase the reach "
            "and the depth"
        )


def face_quadrangles(face_tags: np.ndarray) -> np.ndarray:
    """Quadrangles of a grid of node tags indexed (u, v), shape (count, 4).

    Corners run (u, v), (u + 1, v), (u + 1, v + 1), (u, v + 1), so the normal
    is u cross v.
    """
    return np.stack(
        (
            face_tags[:-1, :-1],
            face_tags[1:, :-1],
            face_tags[1:, 1:],
            face_tags[:-1, 1:],
        ),
        axis=-1,
    ).reshape(-1, 4)


def build_mesh(
    fault: Fault,
    element_size: float,
    reach: float,
    depth: float,
    growth: float,
    core_half_width: float,
    core_depth: float,
    shape: str = "half-sphere",
    core_roundness: float | None = None,
) -> Mesh:
    """The core and layer mesh as arrays; row r of coordinates is node r + 1.

    Nodes of the core come first, x varying fastest. Shell k >= 1 repeats the
    core's side and bottom nodes, scaled by the shell's half-width and depth;
    the core's own surface is shell 0. For the box every shell stays
    box-shaped. For the half-sphere the core is rounded by core_roundness
    (default 0.5) at its surface and less toward its centre, and the shells
    round further until the last lies on the half-ellipsoid with semi-axes
    reach, reach and depth. core_roundness must not be given for the box.
    """
    check_spacing(element_size, growth)
    check_shape(shape)
    if shape == "box":
        if core_roundness is not None:
            raise ValueError(
                "core roundness applies only to the half-sphere, not to the box"
            )
        check_core(fault, core_half_width, core_depth)
    else:
        if core_roundness is None:
            core_roundness = DEFAULT_CORE_ROUNDNESS
        check_roundness(core_roundness)
        check_rounded_core(fault, core_half_width, core_depth, core_roundness)
    half_widths, depths = shell_sizes(
        element_size, reach, depth, growth, core_half_width, core_depth
    )
    layer_count = half_widths.size - 1
    half_width_count = whole_count(core_half_width, element_size, "core half-width")
    horizontal_count = 2 * half_width_count
    vertical_count = whole_count(core_depth, element_size, "core depth")

    horizontal = np.linspace(-core_half_width, core_half_width, horizontal_count + 1)
    vertical = np.linspace(-core_depth, 0.0, vertical_count + 1)
    z_grid, y_grid, x_grid = np.meshgrid(
        vertical, horizontal, horizontal, indexing="ij"
    )
    box_core_coordinates = np.column_stack(
        (x_grid.ravel(), y_grid.ravel(), z_grid.ravel())
    )
    core_semi_axes = np.array([core_half_width, core_half_width, core_depth])
    core_node_count = box_core_coordinates.shape[0]
    # Tags indexed (x, y, z); x varies fastest in the coordinate order above.
    tags = (
        np.arange(1, core_node_count + 1, dtype=np.int64)
        .reshape(vertical.size, horizontal.size, horizontal.size)
        .transpose(2, 1, 0)
    )
    core_hexahedra = np.stack(
        (
            tags[:-1, :-1, :-1],
            tags[1:, :-1, :-1],
            tags[1:, 1:, :-1],
            tags[:-1, 1:, :-1],
            tags[:-1, :-1, 1:],
            tags[1:, :-1, 1:],
            tags[1:, 1:, 1:],
            tags[:-1, 1:, 1:],
        ),
        axis=-1,
    ).reshape(-1, 8)

    on_surface = np.zeros(tags.shape, dtype=bool)
    on_surface[[0, -1], :, :] = True
    on_surface[:, [0, -1], :] = True
    on_surface[:, :, 0] = True
    surface_tags = np.sort(tags[on_surface])
    surface_node_count = surface_tags.size
    surface_index = np.full(core_node_count + 1, -1, dtype=np.int64)
    surface_index[surface_tags] = np.arange(surface_node_count)

    def shell_tags(core_tags: np.ndarray, shell: int) -> np.ndarray:
        if shell == 0:
            return core_tags
        return (
            core_node_count
            + (shell - 1) * surface_node_count
            + surface_index[core_tags]
            + 1
        )

    surface_coordinates = box_core_coordinates[surface_tags - 1]
    shell_semi_axes = np.column_stack((half_widths[1:], half_widths[1:], depths[1:]))
    box_shell_coordinates = (
        surface_coordinates[np.newaxis]
        * (shell_semi_axes / core_semi_axes)[:, np.newaxis]
    )
    if shape == "box":
        core_coordinates = box_core_coordinates
        shell_coordinates = box_shell_coordinates
    else:
        core_blend = core_roundness * np.max(
            np.abs(box_core_coordinates / core_semi_axes), axis=1
        )
        core_coordinates = round_toward_sphere(
            box_core_coordinates, core_semi_axes, core_blend
        )
        shell_fractions = np.arange(1, layer_count + 1) / layer_count
        shell_blends = core_roundness + (1.0 - core_roundness) * shell_fractions
        shell_coordinates = round_toward_sphere(
            box_shell_coordinates,
            shell_semi_axes[:, np.newaxis],
            shell_blends[:, np.newaxis],
        )
    coordinates = np.concatenate((core_coordinates, shell_coordinates.reshape(-1, 3)))

    # Each face grid is ordered so its quadrangles face out of the core.
    core_faces = {
        "abs_xmin": face_quadrangles(tags[0, :, :].T),
        "abs_xmax": face_quadrangles(tags[-1, :, :]),
        "abs_ymin": face_quadrangles(tags[:, 0, :]),
        "abs_ymax": face_quadrangles(tags[:, -1, :].T),
        "abs_bottom": face_quadrangles(tags[:, :, 0].T),
    }
    core_quadrangles = np.concatenate(list(core_faces.values()))
    # An outward quadrangle as the bottom of a hexahedron points into it.
    layer_hexahedra = np.concatenate(
        [
            np.concatenate(
                (
                    shell_tags(core_quadrangles, shell),
                    shell_tags(core_quadrangles, shell + 1),
                ),
                axis=1,
            )
            for shell in range(layer_count)
        ]
    )
    hexahedra = np.concatenate((core_hexahedra, layer_hexahedra))

    faces = {
        name: shell_tags(quadrangles, layer_count)
        for name, quadrangles in core_faces.items()
    }
    layer_faces = layer_hexahedra[:, HEXAHEDRON_FACES].reshape(-1, 4)
    at_surface = np.all(coordinates[layer_faces - 1, 2] == 0.0, axis=1)
    faces["free_or_abs_zmax"] = np.concatenate(
        (face_quadrangles(tags[:, :, -1]), layer_faces[at_surface])
    )

    aspect_ratios, scaled_jacobians = element_quality(coordinates, hexahedra)
    check_scaled_jacobians(scaled_jacobians)
    summary = MeshSummary(
        element_count=hexahedra.shape[0],
        node_count=coordinates.shape[0],
        largest_aspect_ratio=float(aspect_ratios.max()),
        smallest_scaled_jacobian=float(scaled_jacobians.min()),
        core_element_counts=(horizontal_count, horizontal_count, vertical_count),
        layer_count=layer_count,
    )
    return Mesh(
        coordinates=coordinates, hexahedra=hexahedra, faces=faces, summary=summary
    )
