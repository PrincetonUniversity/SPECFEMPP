"""
Tabulate the kappa and rho kernels on both sides of the fluid-solid interface.

Usage:
    python interface_table.py <kernels_dir> <benchmark_dir> <output_txt> [--count N]

GLL points that the water and the solid elements share on the seafloor are found
by matching coordinates. Kernels are stored per element, so a point on an element
edge appears several times on each side; the copies are averaged. The table lists
N consecutive interface points around the station's x with the water/solid ratio,
and the median ratio and sign agreement where the water kernel is significant.
"""

import argparse
import os

import numpy as np
from scipy.spatial import cKDTree

from plot_kernels import (
    FLUID_GROUP,
    SOLID_GROUP,
    load_kernel_groups,
    read_station_position,
)

MATCH_TOLERANCE = 0.05
KERNELS = ("kappa", "rho")
SIGNIFICANCE_FRACTION = 0.05


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kernels_dir")
    parser.add_argument("benchmark_dir")
    parser.add_argument("output_txt")
    parser.add_argument("--count", type=int, default=17)
    arguments = parser.parse_args(argv)

    groups = load_kernel_groups(arguments.kernels_dir)
    fluid, solid = groups[FLUID_GROUP], groups[SOLID_GROUP]
    station_x, _ = read_station_position(
        os.path.join(arguments.benchmark_dir, "OUTPUT_FILES", "STATIONS")
    )

    fluid_points = np.column_stack([fluid["X"].ravel(), fluid["Z"].ravel()])
    solid_points = np.column_stack([solid["X"].ravel(), solid["Z"].ravel()])
    distance, solid_index = cKDTree(solid_points).query(fluid_points)
    shared = np.where(distance < MATCH_TOLERANCE)[0]

    # Group duplicates of the same physical point by rounded coordinates.
    keys = np.round(fluid_points[shared], 2)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = unique_keys.shape[0]
    values = {}
    for name in KERNELS:
        fluid_sum = np.bincount(inverse, fluid[name].ravel()[shared], count)
        solid_sum = np.bincount(
            inverse, solid[name].ravel()[solid_index[shared]], count
        )
        copies = np.bincount(inverse, minlength=count)
        values[name] = (fluid_sum / copies, solid_sum / copies)

    order = np.argsort(unique_keys[:, 0])
    centre = np.argmin(np.abs(unique_keys[order, 0] - station_x))
    first = max(0, centre - arguments.count // 2)
    rows = order[first : first + arguments.count]

    lines = [
        f"shared interface points: {count} unique ({shared.size} on the water side)",
        f"station x = {station_x:.1f} m; kernels averaged over element copies of a point",
        "",
        "      x (m)     z (m)  | kappa water   kappa solid   ratio    | "
        "rho water     rho solid     ratio",
    ]
    for row in rows:
        kappa_water, kappa_solid = values["kappa"][0][row], values["kappa"][1][row]
        rho_water, rho_solid = values["rho"][0][row], values["rho"][1][row]
        lines.append(
            f"{unique_keys[row, 0]:10.2f} {unique_keys[row, 1]:9.2f}  | "
            f"{kappa_water:+.3e}  {kappa_solid:+.3e}  {kappa_water / kappa_solid:+.2e} | "
            f"{rho_water:+.3e}  {rho_solid:+.3e}  {rho_water / rho_solid:+.2e}"
        )
    lines.append("")
    for name in KERNELS:
        water, solid_values = values[name]
        significant = np.abs(water) > SIGNIFICANCE_FRACTION * np.abs(water).max()
        ratio = water[significant] / solid_values[significant]
        agreement = np.sign(water[significant]) == np.sign(solid_values[significant])
        lines.append(
            f"{name}: where |water| > {SIGNIFICANCE_FRACTION:.0%} of its interface "
            f"maximum ({np.count_nonzero(significant)} of {count} points): "
            f"median water/solid {np.median(ratio):+.3e}, "
            f"sign agreement {np.mean(agreement):.1%}"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    with open(arguments.output_txt, "w") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
