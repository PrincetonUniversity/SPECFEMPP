"""
Compute the adjoint source of a cross-correlation traveltime misfit for a pressure trace.

Usage:
    python compute_adjoint_sources.py <results_dir> <adjoint_dir> <trace_filename>
        [--window TMIN TMAX] [--taper FRACTION]

The traveltime adjoint signal (Tromp et al. 2005) of the windowed pressure p_w(t) is
    g(t) = -dp_w/dt / ∫(dp_w/dt)² dt
with p_w tapered inside the window and zero outside. For a pressure measurement in a
fluid the source of the adjoint potential equation is minus the second time
derivative of that signal (Luo et al. 2013, Geophysics 78(4), eq. A-13),
    s(t) = -d²g/dt²,
which is what is written. The solver injects the file as it is.
"""

import argparse
import os

import numpy as np


def cosine_taper(sample_count, taper_fraction):
    """Return a window that is 1 in the middle and cosine-tapered at both ends."""
    taper = np.ones(sample_count)
    taper_samples = int(round(taper_fraction * sample_count))
    if taper_samples > 0:
        ramp = 0.5 * (
            1.0 - np.cos(np.pi * (np.arange(taper_samples) + 0.5) / taper_samples)
        )
        taper[:taper_samples] = ramp
        taper[-taper_samples:] = ramp[::-1]
    return taper


def window_function(time, window, taper_fraction):
    """Return the window on the full time axis: tapered inside, zero outside."""
    if window is None:
        return np.ones_like(time)
    window_start, window_end = window
    if not window_start < window_end:
        raise ValueError(f"Window ({window_start}, {window_end}) is empty.")
    if window_end <= time[0] or window_start >= time[-1]:
        raise ValueError(
            f"Window ({window_start}, {window_end}) lies outside the trace "
            f"({time[0]}, {time[-1]})."
        )
    inside = (time >= window_start) & (time <= window_end)
    if np.count_nonzero(inside) < 3:
        raise ValueError(
            f"Window ({window_start}, {window_end}) contains fewer than 3 samples."
        )
    function = np.zeros_like(time)
    function[inside] = cosine_taper(np.count_nonzero(inside), taper_fraction)
    return function


def traveltime_signal(time, pressure, window=None, taper_fraction=0.2):
    """Traveltime adjoint signal g(t) of the windowed trace on the full time axis."""
    windowed = pressure * window_function(time, window, taper_fraction)
    pressure_rate = np.gradient(windowed, time[1] - time[0])
    norm = np.trapezoid(pressure_rate**2, time)
    if norm == 0.0:
        raise ValueError("Windowed trace has zero energy; check the window.")
    return -pressure_rate / norm


def second_derivative(time, signal):
    """Second derivative by repeated centred differences (zero where the signal is)."""
    time_step = time[1] - time[0]
    return np.gradient(np.gradient(signal, time_step), time_step)


def compute_adjoint_source(time, pressure, window=None, taper_fraction=0.2):
    """Adjoint source s(t) = -d²g/dt² injected for a pressure receiver."""
    return -second_derivative(
        time, traveltime_signal(time, pressure, window, taper_fraction)
    )


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir")
    parser.add_argument("adjoint_dir")
    parser.add_argument("trace_filename")
    parser.add_argument(
        "--window",
        type=float,
        nargs=2,
        default=None,
        metavar=("TMIN", "TMAX"),
        help="Measurement window in seconds on the trace's time axis.",
    )
    parser.add_argument(
        "--taper",
        type=float,
        default=0.2,
        help="Fraction of the window cosine-tapered at each end.",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    if not 0.0 <= arguments.taper <= 0.5:
        raise ValueError("--taper must be in [0, 0.5].")

    data = np.loadtxt(os.path.join(arguments.results_dir, arguments.trace_filename))
    time, pressure = data[:, 0], data[:, 1]
    window = None if arguments.window is None else tuple(arguments.window)
    adjoint_source = compute_adjoint_source(time, pressure, window, arguments.taper)

    adjoint_path = os.path.join(
        arguments.adjoint_dir, arguments.trace_filename.replace(".semp", ".adj")
    )
    np.savetxt(adjoint_path, np.column_stack([time, adjoint_source]))
    print(f"Written: {adjoint_path}")


if __name__ == "__main__":
    main()
