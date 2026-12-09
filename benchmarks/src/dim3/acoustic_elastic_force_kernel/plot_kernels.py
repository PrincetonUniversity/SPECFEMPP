"""
Plot sensitivity kernels on the vertical plane through the source and the station.

Usage:
    python plot_kernels.py <kernels_dir> <benchmark_dir> <output_png> [--percentile P]

The plane contains the source and the station; if they share the same horizontal
position it is the x-z plane through them. Each medium is interpolated separately
onto a grid finer than the mesh's smallest GLL spacing, restricted to its own
z-range, so nothing is interpolated across the fluid-solid interface. Each kernel
has one symmetric colour scale shared by both media: the PERCENTILE of |kernel|
taken over fluid and solid together. The default of 96 saturates the core of the
water kernel, which is about an order of magnitude stronger, so that the kernel in
the solid stays visible. The kernels are multiplied by a taper that
is zero in the elements within half an element of the source and returns to one over half an
element outside them, because they are singular there; the
kernel files are not modified.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.interpolate import LinearNDInterpolator

COORDINATE_NAMES = ("X", "Y", "Z")
PANELS = ("kappa", "alpha", "rhop", "rho", "mu", "beta")
SOLID_ONLY_PANELS = ("mu", "beta")
FLUID_GROUP = "acoustic_isotropic"
SOLID_GROUP = "elastic_isotropic"
SAME_POSITION_TOLERANCE = 1.0
MINIMUM_SPACING = 1.0e-3
# Plane grid points per smallest GLL spacing; only smooths the rendering.
GRID_REFINEMENT = 4


def read_source_position(source_path):
    """Return (x, y, z) in metres of the first source in a source YAML file."""
    with open(source_path) as source_file:
        source = yaml.safe_load(source_file)["sources"][0]
    properties = next(iter(source.values()))
    return properties["x"], properties["y"], properties["z"]


def read_station_position(stations_path):
    """Return (x, y, z) in metres of the first station in a STATIONS file."""
    with open(stations_path) as stations_file:
        for line in stations_file:
            fields = line.split()
            if fields:
                y, x, elevation, burial = (float(value) for value in fields[2:6])
                return x, y, elevation + burial
    raise ValueError(f"No station found in {stations_path}")


def load_kernel_groups(kernels_dir):
    """Load every group under Kernels/ as {group: {dataset: array}}."""
    root = os.path.join(kernels_dir, "Kernels")
    groups = {}
    for group in sorted(os.listdir(root)):
        group_dir = os.path.join(root, group)
        if not os.path.isdir(group_dir):
            continue
        groups[group] = {
            os.path.splitext(filename)[0]: np.load(os.path.join(group_dir, filename))
            for filename in sorted(os.listdir(group_dir))
            if filename.endswith(".npy")
        }
    if not groups:
        raise FileNotFoundError(f"No kernel groups found in {root}")
    return groups


def plane_geometry(source_position, station_position):
    """Return the plane origin (x, y) and the unit horizontal direction."""
    delta = np.array(station_position[:2]) - np.array(source_position[:2])
    length = np.linalg.norm(delta)
    if length < SAME_POSITION_TOLERANCE:
        return np.array(source_position[:2]), np.array([1.0, 0.0])
    return np.array(source_position[:2]), delta / length


def smallest_gll_spacing(groups):
    """Return the smallest distance between neighbouring GLL points in an element."""
    spacing = np.inf
    for group in groups.values():
        for axis in (1, 2, 3):
            step = np.sqrt(
                sum(np.diff(group[name], axis=axis) ** 2 for name in COORDINATE_NAMES)
            )
            spacing = min(spacing, step[step > MINIMUM_SPACING].min())
    return spacing


def build_plane(groups, origin, direction):
    """Return distance axis, z axis and the 3D point of each plane node."""
    grid_spacing = smallest_gll_spacing(groups) / GRID_REFINEMENT
    horizontal = np.concatenate([group["X"].ravel() for group in groups.values()])
    other = np.concatenate([group["Y"].ravel() for group in groups.values()])
    corners = np.array(
        [
            [x, y]
            for x in (horizontal.min(), horizontal.max())
            for y in (other.min(), other.max())
        ]
    )
    distances = (corners - origin) @ direction
    distance = np.arange(distances.min(), distances.max() + grid_spacing, grid_spacing)
    z_min = min(group["Z"].min() for group in groups.values())
    z_max = max(group["Z"].max() for group in groups.values())
    depth = np.arange(z_min, z_max + grid_spacing, grid_spacing)
    distance_grid, depth_grid = np.meshgrid(distance, depth)
    points = np.stack(
        [
            origin[0] + distance_grid * direction[0],
            origin[1] + distance_grid * direction[1],
            depth_grid,
        ],
        axis=-1,
    )
    return distance, depth, points


def element_horizontal_size(group):
    """Return the largest horizontal extent of one element of a group."""
    x_extent = group["X"].max(axis=(1, 2, 3)) - group["X"].min(axis=(1, 2, 3))
    y_extent = group["Y"].max(axis=(1, 2, 3)) - group["Y"].min(axis=(1, 2, 3))
    return max(x_extent.max(), y_extent.max())


def interpolate_group_on_plane(group, names, plane_points, origin, direction):
    """Interpolate the named kernels of one medium onto the plane nodes inside it."""
    normal = np.array([-direction[1], direction[0]])
    offset = (group["X"] - origin[0]) * normal[0] + (group["Y"] - origin[1]) * normal[1]
    in_slab = np.abs(offset) <= element_horizontal_size(group)
    source_points = np.column_stack([group[name][in_slab] for name in COORDINATE_NAMES])
    source_values = np.column_stack([group[name][in_slab] for name in names])
    _, unique_index = np.unique(np.round(source_points, 1), axis=0, return_index=True)

    inside_medium = (plane_points[..., 2] >= group["Z"].min()) & (
        plane_points[..., 2] <= group["Z"].max()
    )
    interpolator = LinearNDInterpolator(
        source_points[unique_index], source_values[unique_index]
    )
    values = interpolator(plane_points[inside_medium])
    interpolated = {}
    for column, name in enumerate(names):
        field = np.full(plane_points.shape[:2], np.nan)
        field[inside_medium] = values[:, column]
        interpolated[name] = field
    return interpolated


def source_element_box(groups, source_position, reach):
    """Return (lower, upper) corners of the box spanned by the elements within reach of the source."""
    source = np.array(source_position)
    lower, upper = [], []
    for group in groups.values():
        element_lower = np.stack(
            [group[name].min(axis=(1, 2, 3)) for name in COORDINATE_NAMES], axis=-1
        )
        element_upper = np.stack(
            [group[name].max(axis=(1, 2, 3)) for name in COORDINATE_NAMES], axis=-1
        )
        touching = np.all(
            (element_lower - reach <= source) & (source <= element_upper + reach),
            axis=-1,
        )
        if touching.any():
            lower.append(element_lower[touching].min(axis=0))
            upper.append(element_upper[touching].max(axis=0))
    if not lower:
        raise ValueError("The source is outside every element.")
    return np.min(lower, axis=0), np.max(upper, axis=0)


def source_taper(plane_points, box_lower, box_upper, width):
    """Return 0 inside the box, rising as 1 - exp(-(d / width)^2) with distance d from it."""
    outside = np.maximum(box_lower - plane_points, 0.0) + np.maximum(
        plane_points - box_upper, 0.0
    )
    squared_distance = np.sum(outside**2, axis=-1)
    return 1.0 - np.exp(-squared_distance / width**2)


def shared_amplitudes(fields_by_group, percentile):
    """Return {name: percentile of |value| over all media together}."""
    amplitudes = {}
    for name in PANELS:
        values = [
            np.abs(fields[name][np.isfinite(fields[name])])
            for fields in fields_by_group.values()
            if name in fields
        ]
        pooled = np.concatenate(values) if values else np.zeros(0)
        amplitudes[name] = np.percentile(pooled, percentile) if pooled.size else 0.0
    return amplitudes


def draw_panel(
    axes,
    name,
    distance,
    depth,
    fields_by_group,
    amplitude,
    interface_z,
    source_position,
    station_position,
    origin,
    direction,
):
    """Draw one kernel panel with both media where available."""
    combined = np.full((depth.size, distance.size), np.nan)
    for group in (FLUID_GROUP, SOLID_GROUP):
        if name in fields_by_group.get(group, {}):
            field = fields_by_group[group][name]
            combined = np.where(np.isfinite(field), field, combined)

    distance_km, depth_km = distance / 1000.0, depth / 1000.0
    image = axes.pcolormesh(
        distance_km,
        depth_km,
        np.ma.masked_invalid(combined),
        cmap="RdBu_r",
        vmin=-amplitude,
        vmax=amplitude,
        shading="gouraud",
    )

    if name in SOLID_ONLY_PANELS:
        axes.fill_between(
            distance_km, interface_z / 1000.0, depth_km[-1], color="0.85", zorder=2
        )
        axes.text(
            0.5 * (distance_km[0] + distance_km[-1]),
            0.5 * (interface_z + depth[-1]) / 1000.0,
            "fluid (no shear kernel)",
            ha="center",
            va="center",
            color="0.3",
            zorder=3,
        )

    axes.axhline(interface_z / 1000.0, color="k", linewidth=0.6, zorder=4)
    for position, marker, color, label in (
        (source_position, "*", "gold", "source"),
        (station_position, "v", "limegreen", "station"),
    ):
        position_distance = (np.array(position[:2]) - origin) @ direction
        axes.plot(
            position_distance / 1000.0,
            position[2] / 1000.0,
            marker,
            color=color,
            markeredgecolor="k",
            markersize=12 if marker == "*" else 8,
            zorder=6,
            label=label,
        )

    axes.set_title(f"{name}  (scale +/- {amplitude:.2e})", fontsize=9)
    axes.set_xlim(distance_km[0], distance_km[-1])
    axes.set_ylim(depth_km[0], depth_km[-1])
    axes.set_aspect("equal")
    axes.set_xlabel("distance along plane (km)")
    axes.set_ylabel("z (km)")
    return image


def plot_kernels(kernels_dir, benchmark_dir, output_png, percentile):
    """Build the full figure and write it to output_png."""
    source_position = read_source_position(os.path.join(benchmark_dir, "source.yaml"))
    station_position = read_station_position(
        os.path.join(benchmark_dir, "DATA", "STATIONS")
    )
    groups = load_kernel_groups(kernels_dir)
    origin, direction = plane_geometry(source_position, station_position)
    distance, depth, plane_points = build_plane(groups, origin, direction)
    interface_z = groups[SOLID_GROUP]["Z"].max()
    print(
        f"interface z from elastic top: {interface_z:.1f} m; "
        f"acoustic bottom: {groups[FLUID_GROUP]['Z'].min():.1f} m"
    )

    fields_by_group = {}
    for group_name, group in groups.items():
        names = [name for name in PANELS if name in group]
        fields_by_group[group_name] = interpolate_group_on_plane(
            group, names, plane_points, origin, direction
        )
    # The kernel is singular in the elements at or next to the point source.
    taper_width = 0.5 * element_horizontal_size(groups[SOLID_GROUP])
    box_lower, box_upper = source_element_box(groups, source_position, taper_width)
    taper = source_taper(plane_points, box_lower, box_upper, taper_width)
    for fields in fields_by_group.values():
        for name in fields:
            fields[name] = fields[name] * taper
    amplitudes = shared_amplitudes(fields_by_group, percentile)

    figure, axes_grid = plt.subplots(2, 3, figsize=(20, 9), constrained_layout=True)
    for axes, name in zip(axes_grid.ravel(), PANELS):
        image = draw_panel(
            axes,
            name,
            distance,
            depth,
            fields_by_group,
            amplitudes[name],
            interface_z,
            source_position,
            station_position,
            origin,
            direction,
        )
        figure.colorbar(image, ax=axes, shrink=0.8, label=r"kernel (s m$^{-3}$)")
    axes_grid[0, 0].legend(loc="upper right", fontsize=8)
    figure.suptitle(
        f"Traveltime kernels, plane direction ({direction[0]:.2f}, {direction[1]:.2f}); "
        f"one colour scale per kernel for both media, clipped at the {percentile:g}th "
        "percentile of |kernel| over both media;\n"
        "zeroed in the elements within half an element of the source, with a "
        f"{taper_width / 1000.0:.2f} km Gaussian edge"
    )
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Written: {output_png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kernels_dir")
    parser.add_argument("benchmark_dir")
    parser.add_argument("output_png")
    parser.add_argument("--percentile", type=float, default=96.0)
    arguments = parser.parse_args()
    plot_kernels(
        arguments.kernels_dir,
        arguments.benchmark_dir,
        arguments.output_png,
        arguments.percentile,
    )


if __name__ == "__main__":
    main()
