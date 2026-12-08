"""Point sources of the fault: one moment tensor per square patch, and moments
converted to magnitudes."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from .fault import Fault, fault_basis, fault_corners, slip_components, whole_count


@dataclasses.dataclass(frozen=True)
class PointSource:
    """Point moment tensor: position (3,) in m, tensor (3, 3) in N m, z up."""

    position: np.ndarray
    moment_tensor: np.ndarray


def fault_point_sources(fault: Fault) -> list[PointSource]:
    """One point moment tensor at the centre of each square patch of the fault.

    The tensor is ``mu A (s n^T + n s^T)`` with ``n`` the normal into the
    hanging wall and ``s`` the slip of the hanging wall relative to the
    footwall: positive strike-slip moves it along strike (left-lateral) and
    positive dip-slip up dip (thrust), as in okada92. Ordered down dip in the
    outer loop and along strike in the inner one, from the top start corner.
    """
    strike_slip, dip_slip = slip_components(fault)
    along_strike, down_dip, normal = fault_basis(fault)
    slip = strike_slip * along_strike - dip_slip * down_dip
    patch_area = fault.patch_size**2
    moment_tensor = (
        fault.shear_modulus
        * patch_area
        * (np.outer(slip, normal) + np.outer(normal, slip))
    )
    moment_tensor.flags.writeable = False

    top_start = fault_corners(fault)[0]
    strike_count = whole_count(fault.length, fault.patch_size, "fault length")
    dip_count = whole_count(fault.width, fault.patch_size, "fault width")
    sources = []
    for dip_index in range(dip_count):
        for strike_index in range(strike_count):
            position = top_start + fault.patch_size * (
                (strike_index + 0.5) * along_strike + (dip_index + 0.5) * down_dip
            )
            position.flags.writeable = False
            sources.append(PointSource(position=position, moment_tensor=moment_tensor))
    return sources


def scalar_moment(sources: Sequence[PointSource]) -> float:
    """Sum of the scalar moments ``|M|_F / sqrt(2)`` in N m, mu A |s| per patch."""
    return float(
        sum(np.linalg.norm(source.moment_tensor) for source in sources) / math.sqrt(2.0)
    )


def moment_magnitude(moment: float) -> float:
    """Moment magnitude Mw of a scalar moment in N m (IASPEI standard)."""
    return (2.0 / 3.0) * (math.log10(moment) - 9.1)
