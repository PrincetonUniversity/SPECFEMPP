"""Command line of the Okada (1992) reference for the static fault problem.

Every subcommand reads the single fault description in ``fault.yaml`` and works
in SI units.

- ``reference`` evaluates the analytic Okada solution at the stations
  (``stations.txt``) and, unless ``--no-surface``, on a surface grid with
  figures.

Modules of this package:

- ``fault``: the fault description.
- ``reference``: Okada solution; the only user of ``okada4py``.
- ``plots``: figures.

Run from ``scripts/``: python -m okada <subcommand> [fault.yaml].
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .fault import load_fault
from .plots import plot_reference
from .reference import (
    StationTable,
    compute_reference,
    station_points,
    surface_points,
    write_surface,
)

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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
