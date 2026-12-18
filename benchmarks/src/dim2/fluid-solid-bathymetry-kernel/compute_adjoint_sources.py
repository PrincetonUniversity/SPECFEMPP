"""
Compute the adjoint source of a cross-correlation traveltime misfit for a pressure trace.

Usage:
    python compute_adjoint_sources.py <results_dir> <adjoint_dir> <trace_filename>
        <source_yaml> [--window TMIN TMAX] [--taper FRACTION]

The traveltime adjoint signal (Tromp et al. 2005) of the windowed pressure is
    g(t) = -w(t) dp/dt / N,    N = ∫(w dp/dt)² dt,
with w(t) the tapered window (zero outside). For a pressure measurement in a fluid
the source of the adjoint potential equation is minus the second time derivative of
that signal (Luo et al. 2013, Geophysics 78(4), eq. A-13),
    s(t) = -d²g/dt² ≈ w(t) d³p/dt³ / N,
which is what is written; the solver injects the file as it is. The time derivatives
are taken of the unwindowed trace and the window is applied last, so the window's
own derivatives are dropped (differentiating the taper would put spikes where it
meets the flat top and the zero part). The derivatives are spectral, with a cosine
low-pass that passes up to 2.5 f0 and cuts off at 3.5 f0 of the source's Ricker
wavelet, so that round-off in the stored trace is not amplified.
"""

import argparse
import os

import numpy as np
import yaml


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


PASS_FACTOR = 2.5
STOP_FACTOR = 3.5
EDGE_TAPER_FRACTION = 0.02


def read_source_frequency(source_path):
    """Return the Ricker dominant frequency f0 of the first source."""
    with open(source_path) as source_file:
        source = yaml.safe_load(source_file)["sources"][0]
    return float(next(iter(source.values()))["Ricker"]["f0"])


def low_pass(frequency, source_frequency):
    """Cosine roll-off: 1 up to PASS_FACTOR f0, 0 from STOP_FACTOR f0."""
    start, end = PASS_FACTOR * source_frequency, STOP_FACTOR * source_frequency
    ramp = np.clip((frequency - start) / (end - start), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * ramp))


def spectral_derivative(time, trace, order, source_frequency):
    """Band-limited time derivative of the given order of the full trace.

    The trace ends are tapered lightly and the trace is zero-padded to twice its
    length, so that the FFT does not wrap around.
    """
    time_step = time[1] - time[0]
    sample_count = trace.size
    edge = cosine_taper(sample_count, EDGE_TAPER_FRACTION)
    padded_count = 1 << int(np.ceil(np.log2(2 * sample_count)))
    padded = np.zeros(padded_count)
    padded[:sample_count] = trace * edge
    frequency = np.fft.rfftfreq(padded_count, time_step)
    spectrum = (
        fourier_multiplier(frequency, order) * low_pass(frequency, source_frequency)
    ) * np.fft.rfft(padded)
    return np.fft.irfft(spectrum, padded_count)[:sample_count]


def fourier_multiplier(frequency, order):
    """Fourier multiplier (2 pi i f)^order of the time derivative."""
    return (2j * np.pi * frequency) ** order


def traveltime_signal(
    time, pressure, source_frequency, window=None, taper_fraction=0.2
):
    """Traveltime adjoint signal g(t) = -w dp/dt / N and the window w on the full axis."""
    window_values = window_function(time, window, taper_fraction)
    weighted_rate = window_values * spectral_derivative(
        time, pressure, 1, source_frequency
    )
    norm = np.trapezoid(weighted_rate**2, time)
    if norm == 0.0:
        raise ValueError("Windowed trace has zero energy; check the window.")
    return -weighted_rate / norm, window_values, norm


def compute_adjoint_source(
    time, pressure, source_frequency, window=None, taper_fraction=0.2
):
    """Adjoint source s(t) = w d³p/dt³ / N injected for a pressure receiver."""
    _, window_values, norm = traveltime_signal(
        time, pressure, source_frequency, window, taper_fraction
    )
    return (
        window_values * spectral_derivative(time, pressure, 3, source_frequency) / norm
    )


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir")
    parser.add_argument("adjoint_dir")
    parser.add_argument("trace_filename")
    parser.add_argument("source_yaml")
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
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(argv)
    if not 0.0 <= arguments.taper <= 0.5:
        raise ValueError("--taper must be in [0, 0.5].")

    data = np.loadtxt(os.path.join(arguments.results_dir, arguments.trace_filename))
    time, pressure = data[:, 0], data[:, 1]
    window = None if arguments.window is None else tuple(arguments.window)
    adjoint_source = compute_adjoint_source(
        time,
        pressure,
        read_source_frequency(arguments.source_yaml),
        window,
        arguments.taper,
    )

    adjoint_path = os.path.join(
        arguments.adjoint_dir, arguments.trace_filename.replace(".semp", ".adj")
    )
    np.savetxt(adjoint_path, np.column_stack([time, adjoint_source]))
    print(f"Written: {adjoint_path}")


if __name__ == "__main__":
    main()
