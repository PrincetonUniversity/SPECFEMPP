import numpy as np
import pytest

from okada.truncation import (
    bottom_face_points,
    check_box,
    check_half_ellipsoid,
    compute_truncation,
    curved_boundary_points,
    side_face_points,
    square_perimeter_points,
    surface_rim_points,
)

HALF_WIDTH = 30000.0
DEPTH = 25000.0
SAMPLES = 7


def test_perimeter_points_lie_on_the_square_edge():
    points = square_perimeter_points(HALF_WIDTH, SAMPLES)
    assert points.dtype == np.float64
    assert points.shape == (4 * (SAMPLES - 1), 3)
    assert np.all(points[:, 2] == 0.0)
    assert np.all(np.max(np.abs(points[:, :2]), axis=1) == HALF_WIDTH)
    assert np.unique(points, axis=0).shape[0] == points.shape[0]


def test_side_face_points_lie_on_the_four_planes():
    points = side_face_points(HALF_WIDTH, DEPTH, SAMPLES)
    assert points.dtype == np.float64
    assert points.shape == (4 * (SAMPLES - 1) * SAMPLES, 3)
    assert np.all(np.max(np.abs(points[:, :2]), axis=1) == HALF_WIDTH)
    assert np.all((points[:, 2] >= -DEPTH) & (points[:, 2] <= 0.0))
    assert points[:, 2].min() == -DEPTH and points[:, 2].max() == 0.0


def test_bottom_face_points_lie_at_the_box_bottom():
    points = bottom_face_points(HALF_WIDTH, DEPTH, SAMPLES)
    assert points.dtype == np.float64
    assert points.shape == (SAMPLES * SAMPLES, 3)
    assert np.all(points[:, 2] == -DEPTH)
    assert np.all(np.abs(points[:, :2]) <= HALF_WIDTH)
    assert np.abs(points[:, :2]).max() == HALF_WIDTH


@pytest.mark.parametrize(
    ("reach", "depth"),
    [(1500.0, 20000.0), (20000.0, 7000.0)],
    ids=["reach inside the fault", "depth above the fault bottom"],
)
def test_box_not_containing_the_fault_is_rejected(fault, reach, depth):
    with pytest.raises(ValueError):
        check_box(fault, reach, depth)


@pytest.mark.parametrize(
    ("depth_ratio", "samples"), [(1.0, 1), (0.0, 101)], ids=["samples", "ratio"]
)
def test_invalid_options_are_rejected(fault, depth_ratio, samples):
    with pytest.raises(ValueError):
        compute_truncation(fault, [20000.0], depth_ratio, samples)


def test_unknown_shape_is_rejected(fault):
    with pytest.raises(ValueError, match="shape"):
        compute_truncation(fault, [20000.0], 1.0, 101, "cylinder")


def test_surface_rim_points_lie_on_the_circle_at_zero_height():
    points = surface_rim_points(HALF_WIDTH, SAMPLES)
    assert points.dtype == np.float64
    assert points.shape == (4 * (SAMPLES - 1), 3)
    assert np.all(points[:, 2] == 0.0)
    np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1]), HALF_WIDTH)


@pytest.mark.parametrize("depth", [HALF_WIDTH, DEPTH], ids=["sphere", "ellipsoid"])
def test_curved_boundary_points_lie_on_the_half_ellipsoid(depth):
    points = curved_boundary_points(HALF_WIDTH, depth, SAMPLES)
    assert points.dtype == np.float64
    assert points.shape == (4 * (SAMPLES - 1) * SAMPLES, 3)
    assert np.all(points[:, 2] <= 0.0)
    assert points[:, 2].min() == -depth
    assert np.all(points[: 4 * (SAMPLES - 1), 2] == 0.0)
    radial = (
        (points[:, 0] / HALF_WIDTH) ** 2
        + (points[:, 1] / HALF_WIDTH) ** 2
        + (points[:, 2] / depth) ** 2
    )
    np.testing.assert_allclose(radial, 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("reach", "depth"),
    [(1500.0, 1500.0), (20000.0, 7000.0)],
    ids=["reach inside the fault", "depth above the fault bottom"],
)
def test_half_ellipsoid_not_containing_the_fault_is_rejected(fault, reach, depth):
    with pytest.raises(ValueError, match="half-ellipsoid"):
        check_half_ellipsoid(fault, reach, depth)
