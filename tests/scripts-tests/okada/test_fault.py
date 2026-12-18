import dataclasses

import pytest

from okada.reference import station_points, surface_points


@pytest.mark.parametrize(
    "changes",
    [
        {"dip": 0.0},
        {"dip": 120.0},
        {"width": -1.0},
        {"poisson_ratio": 0.5},
        {"centre": (0.0, 0.0, -1000.0)},
    ],
)
def test_invalid_fault_is_rejected(fault, changes):
    with pytest.raises(ValueError):
        dataclasses.replace(fault, **changes)


def test_grid_half_width_must_be_a_multiple_of_the_spacing():
    with pytest.raises(ValueError, match="multiple"):
        surface_points(1000.0, 300.0)
    with pytest.raises(ValueError, match="multiple"):
        station_points(1000.0, 300.0, [0.0])
