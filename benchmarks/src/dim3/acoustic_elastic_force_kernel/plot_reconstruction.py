"""
Compare the forward pressure trace with the one recorded from the reconstructed field.

Usage:
    python plot_reconstruction.py <forward_trace> <backward_trace> <output_png>

The combined run records the backward field in reverse time order while its time
column still runs forward. Both fields are sampled after their step, and
a backward step undoes one forward step, so backward sample i holds the field
that forward sample nstep-2-i holds. The backward samples are flipped and shifted by
one sample before comparison; the last forward sample has no counterpart.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_trace(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def misfit_and_correlation(forward, backward):
    """Return the normalised L2 misfit and the correlation coefficient."""
    misfit = np.linalg.norm(backward - forward) / np.linalg.norm(forward)
    correlation = np.corrcoef(forward, backward)[0, 1]
    return misfit, correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("forward_trace")
    parser.add_argument("backward_trace")
    parser.add_argument("output_png")
    arguments = parser.parse_args()

    time, forward = read_trace(arguments.forward_trace)
    backward_time, backward = read_trace(arguments.backward_trace)
    if backward.size != forward.size:
        raise ValueError(
            f"Trace lengths differ: forward {forward.size}, backward {backward.size}."
        )
    if not np.allclose(backward_time, time):
        raise ValueError("Backward trace time column differs from the forward one.")
    backward = backward[::-1][1:]
    forward = forward[:-1]
    time = time[:-1]

    misfit, correlation = misfit_and_correlation(forward, backward)
    print(f"normalised L2 misfit: {misfit:.6e}")
    print(f"correlation coefficient: {correlation:.6f}")

    figure, (axes_traces, axes_difference) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, constrained_layout=True
    )
    axes_traces.plot(time, forward, "k", label="forward")
    axes_traces.plot(time, backward, "r--", label="reconstructed (backward)")
    axes_traces.set_ylabel("pressure")
    axes_traces.legend()
    axes_traces.set_title(
        f"station F: L2 misfit {misfit:.3e}, correlation {correlation:.4f}"
    )
    axes_difference.plot(time, backward - forward, "b")
    axes_difference.set_ylabel("backward - forward")
    axes_difference.set_xlabel("time (s)")
    figure.savefig(arguments.output_png, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Written: {arguments.output_png}")


if __name__ == "__main__":
    main()
