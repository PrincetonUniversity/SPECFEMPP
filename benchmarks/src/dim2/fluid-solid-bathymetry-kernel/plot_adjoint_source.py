"""
Plot the forward pressure, the measurement window, the traveltime signal and the injected adjoint source.

Usage:
    python plot_adjoint_source.py <forward_trace> <adjoint_source> <output_png> <source_yaml>
        --window TMIN TMAX [--taper FRACTION]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compute_adjoint_sources import (
    read_source_frequency,
    traveltime_signal,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("forward_trace")
    parser.add_argument("adjoint_source")
    parser.add_argument("output_png")
    parser.add_argument("source_yaml")
    parser.add_argument("--window", type=float, nargs=2, required=True)
    parser.add_argument("--taper", type=float, default=0.2)
    arguments = parser.parse_args(argv)

    time, pressure = np.loadtxt(arguments.forward_trace)[:, :2].T
    adjoint_time, adjoint_source = np.loadtxt(arguments.adjoint_source)[:, :2].T
    if not np.allclose(adjoint_time, time):
        raise ValueError("Adjoint source time column differs from the forward trace.")
    signal, window, _ = traveltime_signal(
        time,
        pressure,
        read_source_frequency(arguments.source_yaml),
        tuple(arguments.window),
        arguments.taper,
    )

    figure, (axes_pressure, axes_window, axes_signal, axes_adjoint) = plt.subplots(
        4, 1, figsize=(9, 10), sharex=True, constrained_layout=True
    )
    axes_pressure.plot(time, pressure, "k")
    axes_pressure.axvspan(
        *arguments.window, color="tab:orange", alpha=0.25, label="window"
    )
    axes_pressure.set_ylabel("pressure at hydrophone")
    axes_pressure.legend(loc="upper right")
    axes_pressure.set_title(
        "forward pressure, window, traveltime signal and injected adjoint source"
    )

    axes_window.plot(time, window, "tab:orange")
    axes_window.set_ylabel("window function")
    axes_window.set_ylim(-0.05, 1.05)

    axes_signal.plot(time, signal, "tab:blue")
    axes_signal.set_ylabel("traveltime signal g(t)")
    axes_signal.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    axes_adjoint.plot(time, adjoint_source, "tab:red")
    axes_adjoint.set_ylabel("injected source w d³p/dt³ / N")
    axes_adjoint.set_xlabel("forward time (s)")
    axes_adjoint.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    figure.savefig(arguments.output_png, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Written: {arguments.output_png}")


if __name__ == "__main__":
    main()
