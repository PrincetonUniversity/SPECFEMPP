"""Figures of the Okada surface reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .fault import Fault, fault_corners
from .reference import METRES_PER_KILOMETRE, Reference, StationTable


def plot_reference(
    surface: Reference,
    stations: StationTable,
    fault: Fault,
    output_directory: Path,
) -> list[Path]:
    """Save the surface displacement and Sxy maps; return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_count = np.unique(surface.points[:, 1]).size
    grid_shape = (row_count, surface.points.shape[0] // row_count)
    x_grid = surface.points[:, 0].reshape(grid_shape) / METRES_PER_KILOMETRE
    y_grid = surface.points[:, 1].reshape(grid_shape) / METRES_PER_KILOMETRE

    corners = fault_corners(fault) / METRES_PER_KILOMETRE
    station_x, station_y = stations.surface().points[:, :2].T / METRES_PER_KILOMETRE
    title = (
        f"Okada (1992) at z = 0: dip {fault.dip:g}°, strike {fault.strike:g}°, "
        f"rake {fault.rake:g}°, slip {fault.slip:g} m"
    )

    def draw_map(
        axis: matplotlib.axes.Axes,
        values: np.ndarray,
        colorbar_label: str,
        location: str,
    ) -> None:
        limit = float(np.max(np.abs(values)))
        mesh = axis.pcolormesh(
            x_grid,
            y_grid,
            values.reshape(grid_shape),
            shading="nearest",
            cmap="seismic",
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        outline = np.vstack((corners, corners[:1]))
        axis.plot(outline[:, 0], outline[:, 1], color="black", linewidth=0.8)
        axis.plot(
            corners[:2, 0],
            corners[:2, 1],
            color="black",
            linewidth=2.5,
            label="fault, top edge thick",
        )
        axis.plot(
            station_x,
            station_y,
            linestyle="none",
            marker="^",
            markersize=3.0,
            color="black",
            label="surface stations",
        )
        axis.set_aspect("equal")
        axis.set_xlabel("x (km)")
        axis.set_ylabel("y (km)")
        colorbar = axis.figure.colorbar(
            mesh, ax=axis, location=location, label=colorbar_label, shrink=0.9
        )
        colorbar.ax.locator_params(nbins=5)

    displacement_figure, axes = plt.subplots(
        1, 3, figsize=(15.0, 6.0), layout="constrained"
    )
    displacement_figure.suptitle(f"Surface displacement, {title}")
    for column, (axis, component) in enumerate(zip(axes, ("Ux", "Uy", "Uz"))):
        draw_map(
            axis,
            surface.displacement[:, column],
            f"{component} (m)",
            "bottom",
        )
        axis.set_title(component)
    handles, labels = axes[0].get_legend_handles_labels()
    displacement_figure.legend(
        handles, labels, loc="outside lower center", ncols=2, frameon=False
    )
    displacement_path = output_directory / "displacement_surface.png"
    displacement_figure.savefig(displacement_path, dpi=150)
    plt.close(displacement_figure)

    stress_figure, axis = plt.subplots(figsize=(7.5, 7.0), layout="constrained")
    stress_figure.suptitle(f"Surface stress, {title}")
    draw_map(
        axis,
        surface.stress[:, 1],
        "Sxy (Pa)",
        "right",
    )
    axis.set_title("Sxy")
    handles, labels = axis.get_legend_handles_labels()
    stress_figure.legend(
        handles, labels, loc="outside lower center", ncols=2, frameon=False
    )
    stress_path = output_directory / "stress_surface.png"
    stress_figure.savefig(stress_path, dpi=150)
    plt.close(stress_figure)
    return [displacement_path, stress_path]
