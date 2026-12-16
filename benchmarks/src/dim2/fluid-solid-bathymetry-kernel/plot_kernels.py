"""
Plot the 2D sensitivity kernels of both media at GLL resolution.

Usage:
    python plot_kernels.py <kernels_dir> <benchmark_dir> <output_png> [--percentile P]

Every element is drawn from its own GLL points (triangles between neighbouring
points, Gouraud-shaded), so nothing is regridded or interpolated across the
fluid-solid interface. Each kernel has one symmetric colour scale shared by both
media: the PERCENTILE of |kernel| over fluid and solid together (default 99.5).
mu and beta exist in the solid only.

The kernels are singular at point sources. For display only, each kernel is
multiplied by a taper that is zero in the elements within half an element of a
source point and returns to one over a half-element Gaussian edge outside them;
the kernel files are not modified.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import yaml

PANELS = ("kappa", "alpha", "rho", "rhop", "mu", "beta")
SOLID_ONLY_PANELS = ("mu", "beta")
FLUID_GROUP = "acoustic_isotropic"
SOLID_GROUP = "elastic_psv_isotropic"
GLL_POINTS = 5


def read_source_positions(line_source_path):
    """Return the (x, z) positions in metres of all sources, shape (n, 2)."""
    with open(line_source_path) as handle:
        sources = yaml.load(handle, Loader=yaml.CSafeLoader)["sources"]
    return np.array(
        [[next(iter(s.values()))["x"], next(iter(s.values()))["z"]] for s in sources],
        dtype=float,
    )


def read_station_position(stations_path):
    """Return (x, z) in metres of the first station in a STATIONS file."""
    with open(stations_path) as handle:
        for line in handle:
            fields = line.split()
            if fields:
                return float(fields[2]), float(fields[3])
    raise ValueError(f"No station found in {stations_path}")


def read_seafloor(topography_path):
    """Return (x, z) of the fluid-solid interface, the second interface of the file."""
    with open(topography_path) as handle:
        tokens = [
            line.split() for line in handle if line.strip() and not line.startswith("#")
        ]
    row = 1
    interfaces = []
    for _ in range(int(tokens[0][0])):
        count = int(tokens[row][0])
        interfaces.append(np.array(tokens[row + 1 : row + 1 + count], dtype=float))
        row += 1 + count
    return interfaces[1][:, 0], interfaces[1][:, 1]


def load_kernel_groups(kernels_dir):
    """Load every group under Kernels/ as {group: {dataset: array}}."""
    root = os.path.join(kernels_dir, "Kernels")
    groups = {}
    for group in sorted(os.listdir(root)):
        group_dir = os.path.join(root, group)
        if os.path.isdir(group_dir):
            groups[group] = {
                os.path.splitext(name)[0]: np.load(os.path.join(group_dir, name))
                for name in sorted(os.listdir(group_dir))
                if name.endswith(".npy")
            }
    return groups


def element_triangulation(group):
    """Triangulate the GLL points of each element of a group, shape (n_tri, 3)."""
    count = group["X"].shape[0]
    index = np.arange(count * GLL_POINTS**2).reshape(count, GLL_POINTS, GLL_POINTS)
    lower_left = index[:, :-1, :-1].ravel()
    lower_right = index[:, :-1, 1:].ravel()
    upper_right = index[:, 1:, 1:].ravel()
    upper_left = index[:, 1:, :-1].ravel()
    triangles = np.concatenate(
        [
            np.stack([lower_left, lower_right, upper_right], axis=-1),
            np.stack([lower_left, upper_right, upper_left], axis=-1),
        ]
    )
    return mtri.Triangulation(group["X"].ravel(), group["Z"].ravel(), triangles)


def element_boxes(groups):
    """Return (lower, upper, size) arrays over all elements of all groups."""
    lower, upper = [], []
    for group in groups.values():
        lower.append(
            np.stack(
                [group["X"].min(axis=(1, 2)), group["Z"].min(axis=(1, 2))], axis=-1
            )
        )
        upper.append(
            np.stack(
                [group["X"].max(axis=(1, 2)), group["Z"].max(axis=(1, 2))], axis=-1
            )
        )
    lower, upper = np.concatenate(lower), np.concatenate(upper)
    return lower, upper, (upper - lower).max(axis=-1)


def source_boxes(sources, lower, upper, size):
    """Per source, the box spanned by the elements within half an element of it."""
    boxes = []
    for source in sources:
        gap = np.maximum(lower - source, 0.0) + np.maximum(source - upper, 0.0)
        touching = np.hypot(gap[:, 0], gap[:, 1]) <= 0.5 * size
        if not touching.any():
            raise ValueError(f"Source {source} is outside every element.")
        boxes.append((lower[touching].min(axis=0), upper[touching].max(axis=0)))
    return boxes


def source_taper(points_x, points_z, boxes, width):
    """0 inside the nearest source box, 1 - exp(-(d / width)^2) at distance d from it."""
    squared_distance = np.full(points_x.shape, np.inf)
    for box_lower, box_upper in boxes:
        gap_x = np.maximum(box_lower[0] - points_x, 0.0) + np.maximum(
            points_x - box_upper[0], 0.0
        )
        gap_z = np.maximum(box_lower[1] - points_z, 0.0) + np.maximum(
            points_z - box_upper[1], 0.0
        )
        np.minimum(squared_distance, gap_x**2 + gap_z**2, out=squared_distance)
    return 1.0 - np.exp(-squared_distance / width**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kernels_dir")
    parser.add_argument("benchmark_dir")
    parser.add_argument("output_png")
    parser.add_argument("--percentile", type=float, default=99.5)
    arguments = parser.parse_args()

    groups = load_kernel_groups(arguments.kernels_dir)
    sources = read_source_positions(
        os.path.join(arguments.benchmark_dir, "line_source.yaml")
    )
    station = read_station_position(
        os.path.join(arguments.benchmark_dir, "OUTPUT_FILES", "STATIONS")
    )
    seafloor_x, seafloor_z = read_seafloor(
        os.path.join(arguments.benchmark_dir, "topography.dat")
    )

    lower, upper, size = element_boxes(groups)
    width = 0.5 * np.median(size)
    boxes = source_boxes(sources, lower, upper, size)

    triangulations, tapered = {}, {}
    for name, group in groups.items():
        triangulations[name] = element_triangulation(group)
        taper = source_taper(group["X"].ravel(), group["Z"].ravel(), boxes, width)
        tapered[name] = {
            kernel: group[kernel].ravel() * taper
            for kernel in PANELS
            if kernel in group
        }

    amplitudes = {}
    for kernel in PANELS:
        pooled = np.concatenate(
            [np.abs(values[kernel]) for values in tapered.values() if kernel in values]
        )
        amplitudes[kernel] = np.percentile(pooled, arguments.percentile)
        per_medium = ", ".join(
            f"{name} {np.abs(values[kernel]).max():.2e}"
            for name, values in tapered.items()
            if kernel in values
        )
        print(
            f"{kernel}: scale {amplitudes[kernel]:.3e}; max |K| after taper: {per_medium}"
        )

    figure, axes_grid = plt.subplots(3, 2, figsize=(18, 14), constrained_layout=True)
    top = max(group["Z"].max() for group in groups.values())
    for axes, kernel in zip(axes_grid.ravel(), PANELS):
        for name, triangulation in triangulations.items():
            if kernel not in tapered[name]:
                continue
            image = axes.tripcolor(
                triangulation,
                tapered[name][kernel],
                cmap="RdBu_r",
                vmin=-amplitudes[kernel],
                vmax=amplitudes[kernel],
                shading="gouraud",
            )
        if kernel in SOLID_ONLY_PANELS:
            axes.fill_between(seafloor_x, seafloor_z, top, color="0.85", zorder=2)
            axes.text(
                0.5 * (seafloor_x[0] + seafloor_x[-1]),
                0.5 * (seafloor_z.max() + top),
                "fluid (no shear kernel)",
                ha="center",
                va="center",
                color="0.3",
                zorder=3,
            )
        axes.plot(
            seafloor_x, seafloor_z, "k", linewidth=0.8, zorder=4, label="interface"
        )
        axes.plot(
            sources[:, 0],
            sources[:, 1],
            ".",
            color="gold",
            markeredgecolor="k",
            markersize=2.5,
            markeredgewidth=0.3,
            zorder=5,
            label="source line",
        )
        axes.plot(
            *station,
            "v",
            color="limegreen",
            markeredgecolor="k",
            markersize=9,
            zorder=6,
            label="hydrophone",
        )
        axes.set_title(f"{kernel}  (scale +/- {amplitudes[kernel]:.2e})", fontsize=10)
        axes.set_aspect("equal")
        axes.set_xlim(0, groups[SOLID_GROUP]["X"].max())
        axes.set_ylim(0, top)
        axes.set_xlabel("x (m)")
        axes.set_ylabel("z (m)")
        figure.colorbar(image, ax=axes, shrink=0.85, label=r"kernel (s m$^{-3}$)")
    axes_grid[0, 0].legend(loc="lower left", fontsize=8)
    figure.suptitle(
        "Traveltime kernels at GLL resolution; one colour scale per kernel for both "
        f"media, clipped at the {arguments.percentile:g}th percentile of |kernel| over "
        "both media;\nzeroed in the elements within half an element of the source "
        f"points, with a {width:.0f} m Gaussian edge (display only)"
    )
    figure.savefig(arguments.output_png, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Written: {arguments.output_png}")


if __name__ == "__main__":
    main()
