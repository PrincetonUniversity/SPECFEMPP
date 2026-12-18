"""Command line of the Okada (1992) reference for the static fault problem.

Every subcommand reads the single fault description in ``fault.yaml`` and works
in SI units.

- ``reference`` evaluates the analytic Okada solution at the stations
  (``stations.txt``) and, unless ``--no-surface``, on a surface grid with
  figures.
- ``tensor-check`` compares the half-space displacement of the fault's point
  moment-tensor sources with the Okada stations and checks the closed forms of
  that half-space solution.
- ``sources`` writes the point sources as a static SPECFEM++ ``sources.yaml``
  and the stations as ``DATA/STATIONS``.
- ``truncation`` reports the largest Okada displacement on the boundary of a
  clamped half-sphere or box relative to the largest one on the surface.
- ``mesh`` writes a hexahedral mesh of such a domain: a uniform core around the
  fault wrapped in layers that thicken outward, under a flat free surface.

Modules of this package:

- ``fault``: the fault description.
- ``reference``: Okada solution; the only user of ``okada4py``.
- ``plots``: figures.
- ``point_sources``: moment tensors of the fault.
- ``halfspace_point_source``: closed-form half-space point-source solution.
- ``tensor_check``: source check.
- ``specfem_files``: SPECFEM++ inputs.
- ``shapes``: domain shapes.
- ``truncation``: boundary displacement.
- ``mesh``: hexahedral mesh.
- ``mesh_files``: mesh writers; the only user of ``gmsh``.

Run from ``scripts/``: python -m okada <subcommand> [fault.yaml].
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .fault import load_fault
from .halfspace_point_source import verify_closed_forms
from .mesh import DEFAULT_CORE_ROUNDNESS, build_mesh
from .mesh_files import write_mesh
from .plots import plot_reference
from .point_sources import fault_point_sources, moment_magnitude
from .reference import (
    METRES_PER_KILOMETRE,
    StationTable,
    compute_reference,
    station_points,
    surface_points,
    write_surface,
)
from .specfem_files import write_sources, write_stations_file
from .tensor_check import (
    CLOSED_FORM_TOLERANCE,
    TENSOR_CHECK_TOLERANCE,
    check_moment_tensor,
)
from .shapes import SHAPES
from .truncation import compute_truncation

PACKAGE_DIRECTORY = Path(__file__).resolve().parent


def run_reference(arguments: argparse.Namespace) -> int:
    fault = load_fault(arguments.fault)
    output_directory = arguments.output_directory
    written = []

    station_reference = compute_reference(
        fault,
        station_points(
            arguments.station_half_width,
            arguments.station_spacing,
            arguments.station_depths,
        ),
    )
    stations = StationTable(station_reference.points, station_reference.displacement)
    stations_path = output_directory / "stations.txt"
    stations.save(stations_path)
    written.append(stations_path)

    if not arguments.no_surface:
        surface = compute_reference(
            fault,
            surface_points(arguments.surface_half_width, arguments.surface_spacing),
        )
        written += write_surface(surface, output_directory)
        if not arguments.no_plots:
            written += plot_reference(surface, stations, fault, output_directory)

    for path in written:
        print(f"wrote {path}")
    return 0


def run_tensor_check(arguments: argparse.Namespace) -> int:
    fault = load_fault(arguments.fault)
    defects = verify_closed_forms(fault.shear_modulus, fault.poisson_ratio)
    closed_forms_hold = max(defects.values()) <= CLOSED_FORM_TOLERANCE
    print(f"closed-form defects (tolerance {CLOSED_FORM_TOLERANCE:.1e}):")
    for name, defect in defects.items():
        print(f"  {name:<18} {defect:.1e}")

    sources = fault_point_sources(fault)
    result = check_moment_tensor(fault, sources, StationTable.load(arguments.stations))
    print(
        f"{len(sources)} point sources of {fault.patch_size:g} m patches, scalar "
        f"moment {result.scalar_moment:.4e} N m (Mw "
        f"{moment_magnitude(result.scalar_moment):.2f})"
    )
    print(
        f"{result.points.shape[0]} surface stations, errors relative to "
        f"max |U| = {result.scale:.4e} m (tolerance {TENSOR_CHECK_TOLERANCE:.1e}):"
    )
    print(f"  {'':<6} {'Ux':>9} {'Uy':>9} {'Uz':>9}")
    for label, errors in (
        ("worst", result.worst_relative_error),
        ("rms", result.rms_relative_error),
    ):
        print(f"  {label:<6} " + " ".join(f"{error:9.2e}" for error in errors))

    passed = closed_forms_hold and result.passed
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def run_sources(arguments: argparse.Namespace) -> int:
    fault = load_fault(arguments.fault)
    sources = fault_point_sources(fault)
    stations = StationTable.load(arguments.stations)
    written = [
        write_sources(sources, arguments.output_directory),
        write_stations_file(stations, arguments.output_directory),
    ]
    for path in written:
        print(f"wrote {path}")
    return 0


def run_truncation(arguments: argparse.Namespace) -> int:
    fault = load_fault(arguments.fault)
    truncation = compute_truncation(
        fault,
        arguments.reaches,
        arguments.depth_ratio,
        arguments.samples,
        arguments.shape,
    )
    peak = truncation.peak_displacement
    if arguments.shape == "box":
        face, sampling = "clamped face", "samples per face edge"
    else:
        domain = "half-sphere" if arguments.depth_ratio == 1.0 else "half-ellipsoid"
        face = f"clamped boundary of the {domain}"
        sampling = "samples per polar angle"
    print(
        f"max |U| on each {face} over max |U| on the surface grid (Ux "
        f"{peak[0]:.4e}, Uy {peak[1]:.4e}, Uz {peak[2]:.4e} m), "
        f"{arguments.samples} {sampling}:"
    )
    groups = tuple(truncation.reaches[0].groups)
    header = f"  {'':<9} {'':<9}" + "".join(f" {group:^26}" for group in groups)
    print(header.rstrip())
    print(
        f"  {'reach km':>9} {'depth km':>9}"
        + f" {'Ux':>8} {'Uy':>8} {'Uz':>8}" * len(groups)
    )
    for result in truncation.reaches:
        indicators = np.concatenate(list(result.groups.values()))
        print(
            f"  {result.reach / METRES_PER_KILOMETRE:9.0f} "
            f"{result.depth / METRES_PER_KILOMETRE:9.0f}"
            + "".join(f" {indicator:8.1e}" for indicator in indicators)
        )
    return 0


def run_mesh(arguments: argparse.Namespace) -> int:
    fault = load_fault(arguments.fault)
    mesh = build_mesh(
        fault,
        element_size=arguments.element_size,
        reach=arguments.reach,
        depth=arguments.depth,
        growth=arguments.growth,
        core_half_width=arguments.core_half_width,
        core_depth=arguments.core_depth,
        shape=arguments.shape,
        core_roundness=arguments.core_roundness,
    )
    write_mesh(mesh, arguments.output)
    summary = mesh.summary
    x_count, y_count, z_count = summary.core_element_counts
    print(
        f"{summary.element_count} hexahedra (core {x_count} x {y_count} x "
        f"{z_count} along x, y, z, then {summary.layer_count} layers), "
        f"{summary.node_count} nodes"
    )
    print(f"largest aspect ratio {summary.largest_aspect_ratio:.2f}")
    print(f"smallest scaled Jacobian {summary.smallest_scaled_jacobian:.3f}")
    print(f"wrote {arguments.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m okada", description=__doc__.splitlines()[0]
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    reference = subcommands.add_parser(
        "reference", help="evaluate the Okada solution at the receiver sets"
    )
    reference.add_argument(
        "fault",
        type=Path,
        nargs="?",
        default=PACKAGE_DIRECTORY / "fault.yaml",
        help="fault description (YAML); defaults to the package's fault.yaml",
    )
    reference.add_argument(
        "--output-directory",
        type=Path,
        default=PACKAGE_DIRECTORY / "reference",
        help="directory for the output files",
    )
    reference.add_argument(
        "--no-surface",
        action="store_true",
        help="write only the station reference",
    )
    reference.add_argument(
        "--no-plots", action="store_true", help="skip the surface figures"
    )
    reference.add_argument(
        "--surface-half-width",
        type=float,
        default=20000.0,
        help="surface grid half-width in metres (upper end excluded)",
    )
    reference.add_argument(
        "--surface-spacing",
        type=float,
        default=100.0,
        help="surface grid spacing in metres",
    )
    reference.add_argument(
        "--station-half-width",
        type=float,
        default=16000.0,
        help="station grid half-width in metres (both ends included)",
    )
    reference.add_argument(
        "--station-spacing",
        type=float,
        default=4000.0,
        help="station grid spacing in metres",
    )
    reference.add_argument(
        "--station-depths",
        type=float,
        nargs="+",
        default=(0.0, 2000.0, 10000.0),
        help="station depths in metres, positive down",
    )
    reference.set_defaults(handler=run_reference)

    tensor_check = subcommands.add_parser(
        "tensor-check",
        help="check the fault-to-moment-tensor conversion against the Okada stations",
    )
    tensor_check.add_argument(
        "fault",
        type=Path,
        nargs="?",
        default=PACKAGE_DIRECTORY / "fault.yaml",
        help="fault description (YAML); defaults to the package's fault.yaml",
    )
    tensor_check.add_argument(
        "--stations",
        type=Path,
        default=PACKAGE_DIRECTORY / "reference" / "stations.txt",
        help="station table x y z Ux Uy Uz written by `reference`",
    )
    tensor_check.set_defaults(handler=run_tensor_check)

    sources = subcommands.add_parser(
        "sources", help="write the point sources and stations for SPECFEM++"
    )
    sources.add_argument(
        "fault",
        type=Path,
        nargs="?",
        default=PACKAGE_DIRECTORY / "fault.yaml",
        help="fault description (YAML); defaults to the package's fault.yaml",
    )
    sources.add_argument(
        "--stations",
        type=Path,
        default=PACKAGE_DIRECTORY / "reference" / "stations.txt",
        help="station table x y z Ux Uy Uz written by `reference`",
    )
    sources.add_argument(
        "--output-directory",
        type=Path,
        default=PACKAGE_DIRECTORY,
        help="directory for sources.yaml and DATA/STATIONS",
    )
    sources.set_defaults(handler=run_sources)

    truncation = subcommands.add_parser(
        "truncation",
        help="report the Okada displacement left on the boundary of a clamped domain",
    )
    truncation.add_argument(
        "fault",
        type=Path,
        nargs="?",
        default=PACKAGE_DIRECTORY / "fault.yaml",
        help="fault description (YAML); defaults to the package's fault.yaml",
    )
    truncation.add_argument(
        "--shape",
        choices=SHAPES,
        default="half-sphere",
        help="clamped domain: half-sphere (half-ellipsoid) or box",
    )
    truncation.add_argument(
        "--reaches",
        type=float,
        nargs="+",
        default=(20000.0, 50000.0, 100000.0, 150000.0, 300000.0),
        help="radii of the half-sphere or half-widths of the box in metres",
    )
    truncation.add_argument(
        "--depth-ratio",
        type=float,
        default=1.0,
        help="domain depth as a multiple of the reach",
    )
    truncation.add_argument(
        "--samples",
        type=int,
        default=101,
        help="samples per box face edge or per polar angle, ends included",
    )
    truncation.set_defaults(handler=run_truncation)

    mesh = subcommands.add_parser(
        "mesh",
        help="write a hexahedral mesh of the clamped domain: a uniform core "
        "around the fault wrapped in layers that thicken outward into a "
        "half-sphere or a box",
    )
    mesh.add_argument(
        "fault",
        type=Path,
        nargs="?",
        default=PACKAGE_DIRECTORY / "fault.yaml",
        help="fault description (YAML); defaults to the package's fault.yaml",
    )
    mesh.add_argument(
        "--shape",
        choices=SHAPES,
        default="half-sphere",
        help="clamped domain: half-sphere (half-ellipsoid) or box",
    )
    mesh.add_argument(
        "--element-size",
        type=float,
        default=2000.0,
        help="element size in the core in metres, also the thickness of the "
        "first layer around it",
    )
    mesh.add_argument(
        "--reach",
        type=float,
        default=100000.0,
        help="horizontal radius of the domain (box half-width) in metres",
    )
    mesh.add_argument(
        "--depth", type=float, default=100000.0, help="domain depth in metres"
    )
    mesh.add_argument(
        "--growth",
        type=float,
        default=1.3,
        help="largest thickness ratio of neighbouring layers outside the core",
    )
    mesh.add_argument(
        "--core-half-width",
        type=float,
        default=20000.0,
        help="half-width in metres of the uniform core around the fault; less "
        "than the reach",
    )
    mesh.add_argument(
        "--core-depth",
        type=float,
        default=12000.0,
        help="depth in metres of the uniform core below the surface; less than "
        "the depth",
    )
    mesh.add_argument(
        "--core-roundness",
        type=float,
        default=None,
        help="half-sphere only: how far the core is rounded, strictly between 0 "
        f"and 1; default {DEFAULT_CORE_ROUNDNESS:g}",
    )
    mesh.add_argument(
        "--output",
        type=Path,
        default=Path("okada.msh"),
        help="mesh file to write; the suffix chooses the format (.msh for the "
        "SPECFEM++ exporter, .vtk for ParaView)",
    )
    mesh.set_defaults(handler=run_mesh)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
