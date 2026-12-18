import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import yaml

# Receivers closer than this to the source are left out: their amplitude dwarfs
# the others.
MINIMUM_SOURCE_DISTANCE = 100.0


def read_source_x(sources_file):
    """Return the x position (m) of the first source."""
    with open(sources_file) as file:
        source = yaml.safe_load(file)["sources"][0]
    return float(next(iter(source.values()))["x"])


def read_receiver_x(stations_file):
    """Return {station name: x position (m)} from a STATIONS file."""
    receiver_x = {}
    with open(stations_file) as file:
        for line in file:
            columns = line.split()
            if len(columns) >= 4:
                receiver_x[columns[0]] = float(columns[2])
    return receiver_x


def read_traces(directory, component, receiver_x, source_x):
    """Return (x in km, time, displacement) lists for one component."""
    positions, times, displacements = [], [], []
    pattern = os.path.join(directory, f"*.{component}.semd")
    for filename in sorted(glob.glob(pattern)):
        station = os.path.basename(filename).split(".")[1]
        if abs(receiver_x[station] - source_x) < MINIMUM_SOURCE_DISTANCE:
            continue
        data = np.loadtxt(filename)
        positions.append(receiver_x[station] / 1000.0)
        times.append(data[:, 0])
        displacements.append(data[:, 1])
    return positions, times, displacements


def plot_component(positions, times, displacements, title, output):
    """Record section with one shared amplitude scale for all traces."""
    spacing = np.min(np.diff(sorted(positions)))
    largest = max(np.abs(trace).max() for trace in displacements)
    scale = 0.9 * spacing / (largest if largest > 0 else 1.0)

    figure, axes = plt.subplots(figsize=(8, 6))
    for position, time, trace in zip(positions, times, displacements):
        axes.plot(time, position + scale * trace, color="black", linewidth=0.8)
    axes.set_yticks(positions)
    axes.set_xlabel("Time (s)", fontsize=13)
    axes.set_ylabel("Receiver x (km)", fontsize=13)
    axes.set_title(title, fontsize=14)
    axes.tick_params(labelsize=12)
    axes.set_xlim(times[0][0], times[0][-1])
    figure.tight_layout()
    figure.savefig(output, dpi=200)
    plt.close(figure)


def plot_traces(
    directory,
    output_x,
    output_z,
    stations_file="OUTPUT_FILES/STATIONS",
    sources_file="sources.yaml",
):
    """Plot the X and Z components of all receivers away from the source."""
    source_x = read_source_x(sources_file)
    receiver_x = read_receiver_x(stations_file)
    for component, title, output in [
        ("FXX", "X component", output_x),
        ("FXZ", "Z component", output_z),
    ]:
        positions, times, displacements = read_traces(
            directory, component, receiver_x, source_x
        )
        plot_component(positions, times, displacements, title, output)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_traces(
        "OUTPUT_FILES/seismograms",
        "OUTPUT_FILES/figures/traces_X.png",
        "OUTPUT_FILES/figures/traces_Z.png",
    )
