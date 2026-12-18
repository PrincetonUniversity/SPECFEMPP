"""Check of the point moment tensors against the Okada surface stations."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from .fault import Fault
from .halfspace_point_source import surface_displacement
from .point_sources import PointSource, scalar_moment
from .reference import StationTable

# Measured 6.2e-4 at 250 m patches (2.5e-3 at 500 m); a mirrored dip gives 1.4e-1.
TENSOR_CHECK_TOLERANCE = 2.0e-3
# Measured 1.1e-6, the equilibrium defect from central differences of the stress.
CLOSED_FORM_TOLERANCE = 1.0e-5


@dataclasses.dataclass(frozen=True)
class TensorCheck:
    """Half-space displacement of the point sources against Okada at the surface.

    Errors are relative to the largest Okada displacement component over all
    stations, per component Ux, Uy, Uz.
    """

    points: np.ndarray
    check: np.ndarray
    okada: np.ndarray
    scalar_moment: float

    @property
    def scale(self) -> float:
        return float(np.max(np.abs(self.okada)))

    @property
    def worst_relative_error(self) -> np.ndarray:
        return np.max(np.abs(self.check - self.okada), axis=0) / self.scale

    @property
    def rms_relative_error(self) -> np.ndarray:
        return np.sqrt(np.mean((self.check - self.okada) ** 2, axis=0)) / self.scale

    @property
    def passed(self) -> bool:
        return bool(np.max(self.worst_relative_error) <= TENSOR_CHECK_TOLERANCE)


def check_moment_tensor(
    fault: Fault, sources: Sequence[PointSource], stations: StationTable
) -> TensorCheck:
    """Compare the half-space response of sources with the Okada stations.

    Uses the surface stations (z = 0) and the elastic constants of fault.
    Okada is taken as correct; the test is of the sources, that is, of the
    conversion from the fault description to moment tensors.
    """
    surface = stations.surface()
    if surface.points.shape[0] == 0:
        raise ValueError("the station table has no surface rows (z = 0)")
    return TensorCheck(
        points=surface.points,
        check=surface_displacement(
            sources, surface.points, fault.shear_modulus, fault.poisson_ratio
        ),
        okada=surface.displacement,
        scalar_moment=scalar_moment(sources),
    )
