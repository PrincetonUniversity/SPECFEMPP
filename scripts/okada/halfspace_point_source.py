"""Measuring instrument for the benchmark's moment tensors (half-space, surface only).

Purpose. The benchmark gives SPECFEM++ the fault as point moment tensors, one
per patch (``python -m okada sources``). The Okada reference cannot check
them: Okada takes strike, dip, rake and slip and never sees a moment tensor.
This module takes moment tensors and returns the static displacement they
cause on the free surface, so ``python -m okada tensor-check`` can compare
that with the Okada stations. Okada is taken as correct; what is tested is our
conversion from the fault description to moment tensors (normal direction,
slip sense, frame, size).

Limits. Stations must lie on the free surface (z = 0). A pass says nothing
about how SPECFEM++ reads the tensors; only a solver run tests that.

Method. (1) Boussinesq and Cerruti give, in closed form, the displacement
inside a half-space caused by a point force on its surface (normal and
tangential force). (2) By reciprocity the same formulas give the displacement
at the surface caused by a force buried inside. (3) A moment tensor is a pair
of opposite forces a small distance apart, so its displacement is the
derivative of (2) with respect to the source position, contracted with the
tensor.

Units. SI, with x east, y north, z up at the interface. The formulas inside
use z down, as published (Johnson 1985, Contact Mechanics, chapter 3).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np

UP_TO_DOWN = np.array([1.0, 1.0, -1.0])


class MomentTensorSource(Protocol):
    """A point source as ``surface_displacement`` needs it.

    ``position`` is (3,) in metres (x east, y north, z up, negative below the
    surface); ``moment_tensor`` is (3, 3) in N m in the same frame.
    """

    position: np.ndarray
    moment_tensor: np.ndarray


def surface_force_green(
    offset: np.ndarray, poisson_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    """Step 1: displacement of a half-space under a point force on its surface.

    The force acts at the origin of the half-space z >= 0 (z down; a normal
    force pushes into the body). ``offset`` (..., 3) is the point relative to
    the force, in metres. Returns ``green[..., i, j]``, the displacement
    component i for a force along j, and ``gradient[..., i, j, k]``, its
    derivative with respect to offset component k. Both are multiplied by
    4 pi mu, which the caller divides out. Needs z > 0 or (x, y) nonzero.
    """
    x = offset[..., 0]
    y = offset[..., 1]
    z = offset[..., 2]
    R = np.sqrt(x * x + y * y + z * z)
    S = R + z
    a = 1.0 - 2.0 * poisson_ratio
    identity = np.eye(3)
    horizontal_mask = np.array([1.0, 1.0, 0.0])
    horizontal = np.diag(horizontal_mask)
    vertical = np.array([0.0, 0.0, 1.0])

    outer = np.einsum("...i,...j->...ij", offset, offset)
    # d(x_i x_j)/dx_k = delta_ik x_j + delta_jk x_i
    outer_gradient = np.einsum("ik,...j->...ijk", identity, offset) + np.einsum(
        "jk,...i->...ijk", identity, offset
    )
    R_gradient = offset / R[..., None]
    S_gradient = R_gradient + vertical

    def expand(values: np.ndarray, rank: int) -> np.ndarray:
        """Append ``rank`` unit axes so ``values`` broadcasts against tensors."""
        return values.reshape(values.shape + (1,) * rank)

    green = outer / expand(R**3, 2)
    gradient = outer_gradient / expand(R**3, 3) - 3.0 * np.einsum(
        "...ij,...k->...ijk", outer, offset / expand(R**5, 1)
    )

    # Tangential force, horizontal displacement:
    # delta_ij/R + a (delta_ij/S - x_i x_j/(R S^2)).
    green += np.einsum("ij,...->...ij", horizontal, 1.0 / R + a / S)
    gradient += np.einsum(
        "ij,...k->...ijk",
        horizontal,
        -offset / expand(R**3, 1) - a * S_gradient / expand(S**2, 1),
    )
    tangential = outer * horizontal_mask[:, None] * horizontal_mask[None, :]
    tangential_gradient = (
        outer_gradient * horizontal_mask[:, None, None] * horizontal_mask[None, :, None]
    )
    green -= a * tangential / expand(R * S**2, 2)
    gradient -= a * (
        tangential_gradient / expand(R * S**2, 3)
        - np.einsum(
            "...ij,...k->...ijk",
            tangential,
            offset / expand(R**3 * S**2, 1) + 2.0 * S_gradient / expand(R * S**3, 1),
        )
    )

    # Vertical displacement of a tangential force: +a x_j/(R S); horizontal
    # displacement of the normal force: -a x_i/(R S).
    ratio = offset[..., :2] / expand(R * S, 1)
    ratio_gradient = np.einsum(
        "jk,...->...jk", identity[:2], 1.0 / (R * S)
    ) - np.einsum(
        "...j,...k->...jk",
        offset[..., :2],
        offset / expand(R**3 * S, 1) + S_gradient / expand(R * S**2, 1),
    )
    green[..., 2, :2] += a * ratio
    green[..., :2, 2] -= a * ratio
    gradient[..., 2, :2, :] += a * ratio_gradient
    gradient[..., :2, 2, :] -= a * ratio_gradient

    # Normal force, vertical displacement: 2 (1 - nu)/R.
    green[..., 2, 2] += 2.0 * (1.0 - poisson_ratio) / R
    gradient[..., 2, 2, :] -= 2.0 * (1.0 - poisson_ratio) * offset / expand(R**3, 1)
    return green, gradient


def surface_displacement(
    sources: Sequence[MomentTensorSource],
    surface_points: np.ndarray,
    shear_modulus: float,
    poisson_ratio: float,
) -> np.ndarray:
    """Steps 2 and 3: surface displacement caused by buried moment tensors.

    ``surface_points`` is (N, 3) in metres with z = 0. Returns (N, 3) in
    metres, summed over ``sources``, which must lie below the surface (z < 0).
    By reciprocity, the displacement u_i at surface point x for a unit force
    along j at the source position xi equals the displacement along j at xi
    for a unit surface force along i at x. A moment tensor M therefore gives
    ``u_i(x) = M_jk d G_ji(xi - x) / d xi_k``, using the closed-form gradient.
    """
    points = np.asarray(surface_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"surface points must have shape (N, 3), not {points.shape}")
    if np.any(points[:, 2] != 0.0):
        raise ValueError("surface points must lie on the free surface z = 0")

    displacement = np.zeros_like(points)
    for source in sources:
        position = np.asarray(source.position, dtype=float)
        if position[2] >= 0.0:
            raise ValueError(f"source at z = {position[2]:g} m is not buried")
        offset = (position - points) * UP_TO_DOWN
        _, gradient = surface_force_green(offset, poisson_ratio)
        tensor = UP_TO_DOWN[:, None] * source.moment_tensor * UP_TO_DOWN[None, :]
        displacement += UP_TO_DOWN * np.einsum("jk,njik->ni", tensor, gradient)
    return displacement / (4.0 * math.pi * shear_modulus)


def surface_force_stress(
    offset: np.ndarray, shear_modulus: float, poisson_ratio: float
) -> np.ndarray:
    """Stress of a unit surface force, indexed ``[..., force, i, k]``, z down.

    Used only by ``verify_closed_forms``.
    """
    _, gradient = surface_force_green(offset, poisson_ratio)
    strain = 0.5 * (gradient + np.swapaxes(gradient, -3, -1))
    strain = np.moveaxis(strain, -2, -3) / (4.0 * math.pi * shear_modulus)
    lame = 2.0 * shear_modulus * poisson_ratio / (1.0 - 2.0 * poisson_ratio)
    volumetric = np.trace(strain, axis1=-2, axis2=-1)
    return lame * volumetric[..., None, None] * np.eye(3) + 2.0 * shear_modulus * strain


def verify_closed_forms(shear_modulus: float, poisson_ratio: float) -> dict[str, float]:
    """Self-check of the closed forms. It does not involve Okada.

    Returns four relative errors; a small number (about 1e-5 or less) is good.
    ``gradient``: the closed-form gradient against finite differences of the
    displacement.
    ``equilibrium``: the stress should have zero divergence inside the body;
    this is that divergence, by finite differences, against the stress scale.
    ``surface_traction``: the stress on z = 0 should give no traction there;
    this is the traction against the stress size.
    ``resultant_force``: the stress integrated over the plane z = 1 km should
    carry exactly the applied unit force; this is the mismatch.
    """
    generator = np.random.default_rng(0)
    points = generator.uniform([-5e3, -5e3, 2e3], [5e3, 5e3, 8e3], size=(20, 3))
    step = 1.0
    steps = step * np.eye(3)

    green, gradient = surface_force_green(points, poisson_ratio)
    difference = np.stack(
        [
            surface_force_green(points + steps[k], poisson_ratio)[0]
            - surface_force_green(points - steps[k], poisson_ratio)[0]
            for k in range(3)
        ],
        axis=-1,
    ) / (2.0 * step)
    gradient_defect = float(
        np.max(np.abs(difference - gradient)) / np.max(np.abs(gradient))
    )

    stress = surface_force_stress(points, shear_modulus, poisson_ratio)
    divergence = sum(
        (
            surface_force_stress(points + steps[k], shear_modulus, poisson_ratio)[
                ..., :, k
            ]
            - surface_force_stress(points - steps[k], shear_modulus, poisson_ratio)[
                ..., :, k
            ]
        )
        / (2.0 * step)
        for k in range(3)
    )
    scale = (
        np.max(np.abs(stress), axis=(-2, -1)) / np.linalg.norm(points, axis=-1)[:, None]
    )
    equilibrium_defect = float(np.max(np.max(np.abs(divergence), axis=-1) / scale))

    surface = points.copy()
    surface[:, 2] = 0.0
    surface_stress = surface_force_stress(surface, shear_modulus, poisson_ratio)
    traction_defect = float(
        np.max(
            np.max(np.abs(surface_stress[..., :, 2]), axis=-1)
            / np.max(np.abs(surface_stress), axis=(-2, -1))
        )
    )

    depth = 1000.0
    nodes, weights = np.polynomial.legendre.leggauss(400)
    # Radius depth * tan(angle), angle in (0, pi/2), maps the plane to a finite interval.
    angle = 0.25 * math.pi * (nodes + 1.0)
    angle_weights = 0.25 * math.pi * weights
    azimuth_count = 64
    azimuth = (np.arange(azimuth_count) + 0.5) * 2.0 * math.pi / azimuth_count
    angle_grid, azimuth_grid = np.meshgrid(angle, azimuth, indexing="ij")
    radius = depth * np.tan(angle_grid)
    plane = np.stack(
        [
            radius * np.cos(azimuth_grid),
            radius * np.sin(azimuth_grid),
            np.full_like(radius, depth),
        ],
        axis=-1,
    )
    area = (
        angle_weights[:, None]
        * radius
        * depth
        / np.cos(angle_grid) ** 2
        * (2.0 * math.pi / azimuth_count)
    )
    plane_stress = surface_force_stress(plane, shear_modulus, poisson_ratio)
    force = np.einsum("ab,abfi->fi", area, plane_stress[..., :, 2])
    resultant_defect = float(np.max(np.abs(force + np.eye(3))))

    return {
        "gradient": gradient_defect,
        "equilibrium": equilibrium_defect,
        "surface_traction": traction_defect,
        "resultant_force": resultant_defect,
    }
