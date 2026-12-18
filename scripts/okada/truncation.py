"""How much Okada displacement a clamped finite domain cuts off at its boundary.

A static solver clamps the displacement to zero on the boundary of its domain
below the free surface. The domain is either a half-ellipsoid
(x / reach)^2 + (y / reach)^2 + (z / depth)^2 <= 1, z <= 0 (a half-sphere when
depth = reach), or the box x, y in [-reach, reach], z in [-depth, 0]. The
indicator is the largest true half-space |U| on each boundary group (for the
half-sphere the surface rim and the curved boundary, for the box the surface
edge, the side faces and the bottom face) divided by the largest |U| on the
reference surface grid, per component Ux, Uy, Uz.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from .fault import Fault, fault_corners
from .reference import compute_reference, surface_points
from .shapes import check_shape

PEAK_GRID_HALF_WIDTH = 20000.0
PEAK_GRID_SPACING = 100.0


@dataclasses.dataclass(frozen=True)
class ReachTruncation:
    """Indicators for one reach; each group name maps to Ux, Uy, Uz over the peak."""

    reach: float
    depth: float
    groups: dict[str, np.ndarray]


@dataclasses.dataclass(frozen=True)
class Truncation:
    """Indicators per reach and the peak surface |U| (3,) in metres they divide by."""

    peak_displacement: np.ndarray
    reaches: tuple[ReachTruncation, ...]


def square_perimeter_points(half_width: float, samples: int) -> np.ndarray:
    """Points on the edge of the square of half-width half_width at z = 0.

    Each side has `samples` points with its ends included; corners appear once,
    so there are 4 * (samples - 1) points.
    """
    side = np.linspace(-half_width, half_width, samples, dtype=np.float64)
    without_end = side[:-1]
    reversed_without_end = side[:0:-1]
    x = np.concatenate(
        (
            without_end,
            np.full(samples - 1, half_width),
            reversed_without_end,
            np.full(samples - 1, -half_width),
        )
    )
    y = np.concatenate(
        (
            np.full(samples - 1, -half_width),
            without_end,
            np.full(samples - 1, half_width),
            reversed_without_end,
        )
    )
    return np.column_stack((x, y, np.zeros_like(x)))


def side_face_points(half_width: float, depth: float, samples: int) -> np.ndarray:
    """Points on the faces x = +-half_width and y = +-half_width, z in [-depth, 0].

    The perimeter of `square_perimeter_points` repeated at `samples` depths,
    the top one exactly at z = 0.
    """
    ring = square_perimeter_points(half_width, samples)
    heights = np.linspace(-depth, 0.0, samples, dtype=np.float64)
    layers = [
        np.column_stack((ring[:, :2], np.full(ring.shape[0], height)))
        for height in heights
    ]
    return np.concatenate(layers)


def bottom_face_points(half_width: float, depth: float, samples: int) -> np.ndarray:
    """Square grid of samples x samples points at z = -depth, edges included."""
    side = np.linspace(-half_width, half_width, samples, dtype=np.float64)
    x = np.tile(side, samples)
    y = np.repeat(side, samples)
    return np.column_stack((x, y, np.full_like(x, -depth)))


def surface_rim_points(reach: float, samples: int) -> np.ndarray:
    """Points on the circle of radius reach at z = 0.

    There are 4 * (samples - 1) points equally spaced in azimuth.
    """
    azimuth = np.linspace(0.0, 2.0 * np.pi, 4 * (samples - 1), endpoint=False)
    x = reach * np.cos(azimuth)
    y = reach * np.sin(azimuth)
    return np.column_stack((x, y, np.zeros_like(x)))


def curved_boundary_points(reach: float, depth: float, samples: int) -> np.ndarray:
    """Points on the half-ellipsoid with semi-axes reach, reach, depth and z <= 0.

    The azimuths of `surface_rim_points` repeated at `samples` polar angles from
    0 (the rim, z = 0) to pi / 2 (the pole at z = -depth, which then repeats).
    """
    azimuth = np.linspace(0.0, 2.0 * np.pi, 4 * (samples - 1), endpoint=False)
    polar = np.linspace(0.0, 0.5 * np.pi, samples)
    azimuth_grid, polar_grid = np.meshgrid(azimuth, polar)
    x = reach * np.cos(polar_grid) * np.cos(azimuth_grid)
    y = reach * np.cos(polar_grid) * np.sin(azimuth_grid)
    z = 0.0 - depth * np.sin(polar_grid)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


def boundary_groups(
    shape: str, reach: float, depth: float, samples: int
) -> dict[str, np.ndarray]:
    """Named point sets making up the clamped boundary of the given shape."""
    check_shape(shape)
    if shape == "half-sphere":
        return {
            "surface rim": surface_rim_points(reach, samples),
            "curved boundary": curved_boundary_points(reach, depth, samples),
        }
    return {
        "surface edge": square_perimeter_points(reach, samples),
        "side faces": side_face_points(reach, depth, samples),
        "bottom face": bottom_face_points(reach, depth, samples),
    }


def check_half_ellipsoid(fault: Fault, reach: float, depth: float) -> None:
    """Require every fault corner strictly inside the half-ellipsoid."""
    corners = fault_corners(fault)
    radial = (
        (corners[:, 0] / reach) ** 2
        + (corners[:, 1] / reach) ** 2
        + (corners[:, 2] / depth) ** 2
    )
    if not np.all(radial < 1.0):
        raise ValueError(
            f"the fault must lie strictly inside the half-ellipsoid of reach "
            f"{reach:g} m and depth {depth:g} m"
        )


def check_box(fault: Fault, reach: float, depth: float) -> None:
    """Require the box to contain the fault strictly, horizontally and below."""
    corners = fault_corners(fault)
    horizontal_extent = float(np.max(np.abs(corners[:, :2])))
    if not reach > horizontal_extent:
        raise ValueError(
            f"reach {reach:g} m must exceed the fault's horizontal extent "
            f"{horizontal_extent:g} m"
        )
    deepest = float(np.min(corners[:, 2]))
    if not -depth < deepest:
        raise ValueError(
            f"box depth {depth:g} m must lie below the fault bottom at "
            f"z = {deepest:g} m"
        )


def compute_truncation(
    fault: Fault,
    reaches: Sequence[float],
    depth_ratio: float,
    samples: int,
    shape: str = "half-sphere",
) -> Truncation:
    """Indicators per reach, depth = depth_ratio * reach; one okada92 call per reach."""
    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}")
    if not depth_ratio > 0.0:
        raise ValueError(f"depth ratio must be positive, got {depth_ratio:g}")
    check_shape(shape)
    domains = [(float(reach), depth_ratio * float(reach)) for reach in reaches]
    check = check_half_ellipsoid if shape == "half-sphere" else check_box
    for reach, depth in domains:
        check(fault, reach, depth)

    peak_grid = surface_points(PEAK_GRID_HALF_WIDTH, PEAK_GRID_SPACING)
    peak_displacement = np.max(
        np.abs(compute_reference(fault, peak_grid).displacement), axis=0
    )

    results = []
    for reach, depth in domains:
        point_groups = boundary_groups(shape, reach, depth, samples)
        displacement = compute_reference(
            fault, np.concatenate(list(point_groups.values()))
        ).displacement
        boundaries = np.cumsum([points.shape[0] for points in point_groups.values()])
        indicators = {
            name: np.max(np.abs(part), axis=0) / peak_displacement
            for name, part in zip(point_groups, np.split(displacement, boundaries[:-1]))
        }
        results.append(ReachTruncation(reach=reach, depth=depth, groups=indicators))
    return Truncation(peak_displacement=peak_displacement, reaches=tuple(results))
