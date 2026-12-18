import os

import matplotlib.pyplot as plt
import numpy as np

STATION = "S0001"


def plot_component(directory, component, output):
    trace = np.loadtxt(
        os.path.join(directory, f"AA.{STATION}.S2.FX{component}.semd"), delimiter=" "
    )

    fig, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    axis.plot(trace[:, 0], trace[:, 1], "k", lw=0.8)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Displacement (m)")
    axis.set_title(f"{STATION}, {component} component displacement")
    fig.savefig(output)
    plt.close(fig)


def plot_traces(directory, output_x, output_z):
    plot_component(directory, "X", output_x)
    plot_component(directory, "Z", output_z)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_traces(
        "OUTPUT_FILES/seismograms",
        "OUTPUT_FILES/figures/traces_X.png",
        "OUTPUT_FILES/figures/traces_Z.png",
    )
