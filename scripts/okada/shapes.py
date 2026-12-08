"""Shapes of the clamped domain."""

from __future__ import annotations

SHAPES = ("half-sphere", "box")


def check_shape(shape: str) -> None:
    """Require one of the known domain shapes."""
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
