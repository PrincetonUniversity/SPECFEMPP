"""
Tabulate the kappa and rho kernels on both sides of the fluid-solid interface.

Usage:
    python interface_table.py <kernels_dir> <benchmark_dir> <output_txt>
        [--seafloor-z Z] [--maximum-x X]

GLL points that the water and the solid elements share on the seafloor are found
by matching coordinates. Kernels are stored per element, so a point on an element
edge or corner appears several times on each side; the copies are averaged. The
table lists the points on the x axis (y = 0) from x = 0 to MAXIMUM_X with the
water/solid ratio of each kernel. The median ratio and the sign agreement are
taken over all shared points where the water kappa exceeds a fraction of its
interface maximum.
"""

import argparse

import numpy as np
from scipy.spatial import cKDTree

from plot_kernels import FLUID_GROUP, SOLID_GROUP, load_kernel_groups

MATCH_TOLERANCE = 0.05
KERNELS = ("kappa", "rho")
SIGNIFICANCE_FRACTION = 0.05
COORDINATE_TOLERANCE = 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kernels_dir")
    parser.add_argument("benchmark_dir")
    parser.add_argument("output_txt")
    parser.add_argument("--seafloor-z", type=float, default=-4000.0)
    parser.add_argument("--maximum-x", type=float, default=3000.0)
    arguments = parser.parse_args()

    groups = load_kernel_groups(arguments.kernels_dir)
    fluid, solid = groups[FLUID_GROUP], groups[SOLID_GROUP]

    on_seafloor = (
        np.abs(fluid["Z"].ravel() - arguments.seafloor_z) < COORDINATE_TOLERANCE
    )
    fluid_points = np.column_stack(
        [fluid[axis].ravel()[on_seafloor] for axis in ("X", "Y", "Z")]
    )
    solid_points = np.column_stack([solid[axis].ravel() for axis in ("X", "Y", "Z")])
    distance, solid_index = cKDTree(solid_points).query(fluid_points)
    matched = distance < MATCH_TOLERANCE
    fluid_points, solid_index = fluid_points[matched], solid_index[matched]
    fluid_copy_index = np.flatnonzero(on_seafloor)[matched]

    keys = np.round(fluid_points, 1)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = unique_keys.shape[0]
    copies = np.bincount(inverse, minlength=count)
    values = {}
    for name in KERNELS:
        fluid_sum = np.bincount(inverse, fluid[name].ravel()[fluid_copy_index], count)
        solid_sum = np.bincount(inverse, solid[name].ravel()[solid_index], count)
        values[name] = (fluid_sum / copies, solid_sum / copies)

    on_axis = np.flatnonzero(
        (np.abs(unique_keys[:, 1]) < COORDINATE_TOLERANCE)
        & (unique_keys[:, 0] >= -COORDINATE_TOLERANCE)
        & (unique_keys[:, 0] <= arguments.maximum_x)
    )
    rows = on_axis[np.argsort(unique_keys[on_axis, 0])]

    lines = [
        f"shared interface points: {count} unique "
        f"({fluid_points.shape[0]} element copies on the water side)",
        f"seafloor z = {arguments.seafloor_z:.1f} m; points on the x axis (y = 0); "
        "kernels averaged over element copies of a point",
        "",
        "      x (m)  | kappa water   kappa solid   ratio     | "
        "rho water     rho solid     ratio",
    ]
    for row in rows:
        kappa_water, kappa_solid = values["kappa"][0][row], values["kappa"][1][row]
        rho_water, rho_solid = values["rho"][0][row], values["rho"][1][row]
        lines.append(
            f"{unique_keys[row, 0]:10.2f}  | "
            f"{kappa_water:+.3e}  {kappa_solid:+.3e}  "
            f"{kappa_water / kappa_solid:+.2e}  | "
            f"{rho_water:+.3e}  {rho_solid:+.3e}  {rho_water / rho_solid:+.2e}"
        )
    lines.append("")
    significant = (
        np.abs(values["kappa"][0])
        > SIGNIFICANCE_FRACTION * np.abs(values["kappa"][0]).max()
    )
    lines.append(
        f"points with |water kappa| > {SIGNIFICANCE_FRACTION:.0%} of its interface "
        f"maximum: {np.count_nonzero(significant)} of {count}"
    )
    for name in KERNELS:
        water, solid_values = values[name]
        ratio = water[significant] / solid_values[significant]
        agreement = np.sign(water[significant]) == np.sign(solid_values[significant])
        lines.append(
            f"{name}: median water/solid {np.median(ratio):+.3e}, "
            f"sign agreement {np.mean(agreement):.1%}"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    with open(arguments.output_txt, "w") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
