"""Plot reference-frequency sweep: rainbow colormap, center frequency in black."""

import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import obspy

from generate_configs import CENTER_FREQUENCY, FREQUENCY_TAGS, REFERENCE_FREQUENCIES

CENTER_INDEX = int(np.argmin(np.abs(REFERENCE_FREQUENCIES - CENTER_FREQUENCY)))

colormap = matplotlib.colormaps["rainbow"]
COLORS = [
    colormap(index / (len(FREQUENCY_TAGS) - 1)) for index in range(len(FREQUENCY_TAGS))
]
COLORS[CENTER_INDEX] = "black"


def get_traces(directory):
    traces = []
    files = sorted(glob.glob(os.path.join(directory, "*.sem*")))
    for filename in files:
        station_id = os.path.splitext(os.path.basename(filename))[0]
        network, station, location, channel = station_id.split(".")
        trace = np.loadtxt(filename, delimiter=" ")
        starttime = trace[0, 0]
        dt = trace[1, 0] - trace[0, 0]
        traces.append(
            obspy.Trace(
                trace[:, 1],
                {
                    "network": network,
                    "station": station,
                    "location": location,
                    "channel": channel,
                    "starttime": starttime,
                    "delta": dt,
                },
            )
        )
    return obspy.Stream(traces)


def plot_sweep(streams, component, output):
    stations = sorted(
        {
            trace.stats.station
            for stream in streams
            for trace in stream.select(component=component)
        }
    )

    fig, axes = plt.subplots(
        len(stations), 1, figsize=(10, 2 * len(stations)), sharex=True
    )
    if len(stations) == 1:
        axes = [axes]

    # Center frequency last so that it is drawn on top.
    plot_order = [
        index for index in range(len(FREQUENCY_TAGS)) if index != CENTER_INDEX
    ]
    plot_order.append(CENTER_INDEX)

    for axis, station in zip(axes, stations):
        for index in plot_order:
            selection = streams[index].select(component=component, station=station)
            if not selection:
                continue
            trace = selection[0]
            is_center = index == CENTER_INDEX
            label = f"{REFERENCE_FREQUENCIES[index]:.3g} Hz"
            if is_center:
                label += " (f₀)"
            axis.plot(
                trace.times() + trace.stats.starttime.timestamp,
                trace.data,
                color=COLORS[index],
                linewidth=2.0 if is_center else 0.8,
                label=label,
            )
        axis.set_ylabel(station)
        axis.yaxis.set_major_formatter("{x:.1e}")

    axes[-1].set_xlabel("Time (s)")

    handles, labels = axes[0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: float(labels[k].split()[0]))
    fig.legend(
        [handles[k] for k in order],
        [labels[k] for k in order],
        loc="upper right",
        fontsize=6,
        ncol=2,
        fancybox=False,
        framealpha=1.0,
    )
    fig.suptitle(f"Component {component}: reference-frequency sweep")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_traces(output_x, output_z):
    """Plot the X and Z components of all frequency variants."""
    streams = [
        get_traces(f"OUTPUT_FILES/freq_{tag}/seismograms") for tag in FREQUENCY_TAGS
    ]
    plot_sweep(streams, "X", output_x)
    plot_sweep(streams, "Z", output_z)


if __name__ == "__main__":
    matplotlib.use("Agg")
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_traces(
        "OUTPUT_FILES/figures/traces_X.png",
        "OUTPUT_FILES/figures/traces_Z.png",
    )
