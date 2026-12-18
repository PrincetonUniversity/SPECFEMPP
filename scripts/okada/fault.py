"""The fault description: the rectangular fault loaded from YAML, with its
geometry and slip."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import yaml


@dataclasses.dataclass(frozen=True)
class Fault:
    """Rectangular fault in SI units; angles in degrees, z up."""

    strike: float
    dip: float
    rake: float
    length: float
    width: float
    centre: tuple[float, float, float]
    slip: float
    shear_modulus: float
    poisson_ratio: float
    patch_size: float

    def __post_init__(self) -> None:
        if not 0.0 < self.dip <= 90.0:
            raise ValueError(f"fault dip must satisfy 0 < dip <= 90, got {self.dip!r}")
        for name in ("length", "width", "patch_size", "shear_modulus"):
            value = getattr(self, name)
            if not value > 0.0:
                raise ValueError(f"fault {name} must be positive, got {value!r}")
        if not (math.isfinite(self.slip) and self.slip >= 0.0):
            raise ValueError(f"fault slip must be finite and >= 0, got {self.slip!r}")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError(
                f"fault poisson_ratio must satisfy -1 < nu < 0.5, "
                f"got {self.poisson_ratio!r}"
            )
        if len(self.centre) != 3 or not all(
            math.isfinite(component) for component in self.centre
        ):
            raise ValueError(
                f"fault centre must have three finite components, got {self.centre!r}"
            )
        top_edge_z = self.centre[2] + 0.5 * self.width * math.sin(
            math.radians(self.dip)
        )
        if not top_edge_z < 0.0:
            raise ValueError(
                f"fault top edge must lie below the free surface, "
                f"got z = {top_edge_z:g} m"
            )


def load_fault(path: Path) -> Fault:
    """Read a fault description, requiring exactly the fields of `Fault`."""
    with open(path) as stream:
        entries = yaml.safe_load(stream)
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: expected a mapping of fault parameters")

    fields = {field.name for field in dataclasses.fields(Fault)}
    values = {str(key).replace("-", "_"): value for key, value in entries.items()}
    unknown = sorted(
        str(key) for key in entries if str(key).replace("-", "_") not in fields
    )
    missing = sorted(fields - set(values))
    if unknown:
        raise ValueError(f"{path}: unknown key(s): {', '.join(unknown)}")
    if missing:
        names = ", ".join(name.replace("_", "-") for name in missing)
        raise ValueError(f"{path}: missing key(s): {names}")

    try:
        centre = tuple(float(component) for component in values.pop("centre"))
    except (TypeError, ValueError):
        raise ValueError(f"{path}: centre must be three numbers") from None
    if len(centre) != 3:
        raise ValueError(f"{path}: centre must have three components")
    numbers = {}
    for name, value in values.items():
        try:
            numbers[name] = float(value)
        except (TypeError, ValueError):
            key = name.replace("_", "-")
            raise ValueError(f"{path}: {key} must be a number, got {value!r}") from None
    return Fault(centre=centre, **numbers)


def slip_components(fault: Fault) -> tuple[float, float]:
    """Return (strike-slip, dip-slip) slip in metres."""
    quarter_turns, remainder = divmod(fault.rake, 90.0)
    if remainder == 0.0:
        # Exact for multiples of 90 degrees, so a pure dip-slip fault has no
        # round-off strike-slip component.
        cosine, sine = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[
            int(quarter_turns) % 4
        ]
    else:
        cosine = math.cos(math.radians(fault.rake))
        sine = math.sin(math.radians(fault.rake))
    return fault.slip * cosine, fault.slip * sine


def fault_basis(fault: Fault) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors along strike, down dip and normal to the fault (z up).

    Follows okada92: strike is clockwise from north and the fault dips to the
    right of the strike direction. The normal points into the hanging wall,
    the side above the fault.
    """
    strike = math.radians(fault.strike)
    dip = math.radians(fault.dip)
    along_strike = np.array([math.sin(strike), math.cos(strike), 0.0])
    down_dip = np.array(
        [
            math.cos(dip) * math.cos(strike),
            -math.cos(dip) * math.sin(strike),
            -math.sin(dip),
        ]
    )
    return along_strike, down_dip, np.cross(down_dip, along_strike)


def fault_corners(fault: Fault) -> np.ndarray:
    """Corners of the fault rectangle in metres (z up), shape (4, 3).

    The centre is the rectangle's centroid, as in okada92. Ordered top start,
    top end, bottom end, bottom start, where start and end are along strike and
    top is the shallow edge.
    """
    along_strike, down_dip, _ = fault_basis(fault)
    half_length = 0.5 * fault.length * along_strike
    half_width = 0.5 * fault.width * down_dip
    centre = np.array(fault.centre)
    return np.array(
        [
            centre - half_length - half_width,
            centre + half_length - half_width,
            centre + half_length + half_width,
            centre - half_length + half_width,
        ]
    )


def whole_count(extent: float, cell_size: float, what: str) -> int:
    """Number of cells of cell_size along an extent, which must divide evenly."""
    count = round(extent / cell_size)
    if count < 1 or abs(count * cell_size - extent) > 1e-9 * extent:
        raise ValueError(f"{what} {extent:g} m is not a multiple of {cell_size:g} m")
    return count
