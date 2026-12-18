"""Okada (1992) reference displacements and stresses, and their text files.

The only module that uses ``okada4py``; it is imported inside
``compute_reference`` so the rest of the tool runs without it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .fault import Fault, slip_components, whole_count

METRES_PER_KILOMETRE = 1000.0


@dataclasses.dataclass(frozen=True)
class StationTable:
    """Okada displacement at the benchmark stations; (N, 3) arrays in metres."""

    points: np.ndarray
    displacement: np.ndarray

    @classmethod
    def load(cls, path: Path) -> StationTable:
        """Read a text file with columns x y z Ux Uy Uz."""
        table = np.loadtxt(path, ndmin=2)
        if table.shape[1] != 6:
            raise ValueError(
                f"{path}: expected 6 columns (x y z Ux Uy Uz), got {table.shape[1]}"
            )
        return cls(points=table[:, :3], displacement=table[:, 3:])

    def save(self, path: Path) -> None:
        """Write the text file read by `load`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            path,
            np.column_stack((self.points, self.displacement)),
            header="x y z Ux Uy Uz",
        )

    def surface(self) -> StationTable:
        """The stations at z = 0, in order."""
        at_surface = self.points[:, 2] == 0.0
        return StationTable(
            points=self.points[at_surface], displacement=self.displacement[at_surface]
        )

    def names(self) -> list[str]:
        """Station names S001, S002, ... by row."""
        width = max(3, len(str(self.points.shape[0])))
        return [f"S{index:0{width}d}" for index in range(1, self.points.shape[0] + 1)]


@dataclasses.dataclass(frozen=True)
class Reference:
    """Okada solution at receivers given in metres, shape (N, 3).

    ``displacement`` is in metres; ``stress`` is (N, 6) in pascals, columns
    Sxx Sxy Sxz Syy Syz Szz.
    """

    points: np.ndarray
    displacement: np.ndarray
    stress: np.ndarray


def surface_points(half_width: float, spacing: float) -> np.ndarray:
    """Square grid at z = 0 in metres, y the outer loop and x varying fastest.

    x and y span [-half_width, half_width), the upper end excluded.
    """
    count = whole_count(half_width, spacing, "surface half-width")
    axis = np.arange(-count, count) * spacing
    x = np.tile(axis, axis.size)
    y = np.repeat(axis, axis.size)
    return np.column_stack((x, y, np.zeros_like(x)))


def station_points(
    half_width: float, spacing: float, depths: Sequence[float]
) -> np.ndarray:
    """Square grid in metres at each depth (positive down), ends included.

    Ordered by depth, then y, with x varying fastest.
    """
    count = whole_count(half_width, spacing, "station half-width")
    axis = np.arange(-count, count + 1) * spacing
    x = np.tile(axis, axis.size)
    y = np.repeat(axis, axis.size)
    layers = [np.column_stack((x, y, np.full_like(x, 0.0 - depth))) for depth in depths]
    return np.concatenate(layers)


def compute_reference(fault: Fault, points: np.ndarray) -> Reference:
    """Evaluate okada92 at points in metres; the only conversion to kilometres."""
    try:
        import okada4py
    except ImportError:
        raise RuntimeError(
            "okada4py is not installed; run `uv sync --group okada`."
        ) from None

    # okada4py silently miscomputes on integer-dtype arrays: pass float64 only.
    strike_slip, dip_slip = slip_components(fault)
    opening = 0.0
    centre_x, centre_y, centre_z = fault.centre
    receivers = np.asarray(points, dtype=float) / METRES_PER_KILOMETRE
    displacement, _, stress, flags_displacement, flags_stress = okada4py.okada92(
        receivers[:, 0].copy(),
        receivers[:, 1].copy(),
        receivers[:, 2].copy(),
        np.array([centre_x / METRES_PER_KILOMETRE], dtype=float),
        np.array([centre_y / METRES_PER_KILOMETRE], dtype=float),
        np.array([-centre_z / METRES_PER_KILOMETRE], dtype=float),
        np.array([fault.length / METRES_PER_KILOMETRE], dtype=float),
        np.array([fault.width / METRES_PER_KILOMETRE], dtype=float),
        np.array([fault.dip], dtype=float),
        np.array([fault.strike], dtype=float),
        np.array([strike_slip], dtype=float),
        np.array([dip_slip], dtype=float),
        np.array([opening], dtype=float),
        float(fault.shear_modulus),
        float(fault.poisson_ratio),
    )
    count = points.shape[0]
    rejected = (np.asarray(flags_displacement).reshape(count) != 0) | (
        np.asarray(flags_stress).reshape(count) != 0
    )
    if rejected.any():
        first = points[np.argmax(rejected)]
        raise ValueError(
            f"okada92 rejected {int(rejected.sum())} receiver(s) (e.g. above the "
            f"surface); first at (x, y, z) = "
            f"({first[0]:g}, {first[1]:g}, {first[2]:g}) m"
        )
    return Reference(
        points=points,
        displacement=np.asarray(displacement).reshape((count, 3)),
        # okada4py's strain is per kilometre, so its stress is 1000 times too large.
        stress=np.asarray(stress).reshape((count, 6)) / METRES_PER_KILOMETRE,
    )


def write_surface(reference: Reference, output_directory: Path) -> list[Path]:
    """Write the surface points, displacement and stress text files."""
    output_directory.mkdir(parents=True, exist_ok=True)
    points_path = output_directory / "points_surface.txt"
    displacement_path = output_directory / "displacement_surface.txt"
    stress_path = output_directory / "stress_surface.txt"

    np.savetxt(points_path, reference.points, header="x y z")
    np.savetxt(displacement_path, reference.displacement, header="Ux Uy Uz")
    np.savetxt(stress_path, reference.stress, header="Sxx Sxy Sxz Syy Syz Szz (Pa)")
    return [points_path, displacement_path, stress_path]
