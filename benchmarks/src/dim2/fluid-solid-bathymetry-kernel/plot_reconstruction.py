"""
Compare the forward pressure trace with the one recorded from the reconstructed field.

Usage:
    python plot_reconstruction.py <forward_trace> <backward_trace> <output_png>

The combined run records the backward field in reverse time order while its time
column still runs forward, so the backward samples are flipped first. A backward
step undoes one forward step, which can leave the two recordings offset by whole
samples. The offset is not assumed: the misfit is evaluated for shifts -2..2 and
the best one is plotted. Shift s pairs flipped-backward sample k with forward
sample k + s. The misfit table is written next to the figure.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHIFTS = range(-2, 3)


def read_trace(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def shifted_pair(forward, backward_flipped, shift):
    """Overlapping parts of the flipped backward trace and the forward trace."""
    count = forward.size
    first = max(0, -shift)
    last = min(count, count - shift)
    return (
        slice(first + shift, last + shift),
        backward_flipped[first:last],
        slice(first, last),
    )


def misfit_and_correlation(reference, trace):
    misfit = np.linalg.norm(trace - reference) / np.linalg.norm(reference)
    return misfit, np.corrcoef(reference, trace)[0, 1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("forward_trace")
    parser.add_argument("backward_trace")
    parser.add_argument("output_png")
    arguments = parser.parse_args(argv)

    time, forward = read_trace(arguments.forward_trace)
    backward_time, backward = read_trace(arguments.backward_trace)
    if backward.size != forward.size:
        raise ValueError(
            f"Trace lengths differ: forward {forward.size}, backward {backward.size}."
        )
    if not np.allclose(backward_time, time):
        raise ValueError("Backward trace time column differs from the forward one.")
    backward_flipped = backward[::-1]

    rows = []
    for shift in SHIFTS:
        forward_slice, backward_part, _ = shifted_pair(forward, backward_flipped, shift)
        misfit, correlation = misfit_and_correlation(
            forward[forward_slice], backward_part
        )
        rows.append((shift, misfit, correlation))
    table = ["shift  L2 misfit     correlation"] + [
        f"{shift:5d}  {misfit:.6e}  {correlation:.6f}"
        for shift, misfit, correlation in rows
    ]
    print("\n".join(table))
    with open(os.path.splitext(arguments.output_png)[0] + "_shifts.txt", "w") as handle:
        handle.write("\n".join(table) + "\n")

    best_shift, best_misfit, best_correlation = min(rows, key=lambda row: row[1])
    forward_slice, backward_part, _ = shifted_pair(
        forward, backward_flipped, best_shift
    )
    forward_part = forward[forward_slice]
    time_part = time[forward_slice]

    figure, (axes_traces, axes_difference) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, constrained_layout=True
    )
    axes_traces.plot(time_part, forward_part, "k", label="forward")
    axes_traces.plot(time_part, backward_part, "r--", label="reconstructed (backward)")
    axes_traces.set_ylabel("pressure")
    axes_traces.legend()
    axes_traces.set_title(
        f"hydrophone, best shift {best_shift}: L2 misfit {best_misfit:.3e}, "
        f"correlation {best_correlation:.4f}"
    )
    axes_difference.plot(time_part, backward_part - forward_part, "b")
    axes_difference.set_ylabel("backward - forward")
    axes_difference.set_xlabel("time (s)")
    figure.savefig(arguments.output_png, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Written: {arguments.output_png}")


if __name__ == "__main__":
    main()
