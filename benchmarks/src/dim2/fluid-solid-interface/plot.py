import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import obspy


def get_traces(directory):
    traces = []

    files = glob.glob(os.path.join(directory, "AA.S00??.S2.FX?.semd"))
    files.sort()

    ## iterate over all seismograms
    for filename in files:
        station_id = os.path.splitext(filename)[0]
        station_id = os.path.basename(station_id)
        network, station, location, channel = station_id.split(".")[:4]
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

    stream = obspy.Stream(traces)

    return stream


def plot_component(stream, component, output):
    traces = stream.select(component=component)
    limit = max(abs(trace.data).max() for trace in traces)

    fig, axes = plt.subplots(
        len(traces), 1, figsize=(10, 12), sharex=True, constrained_layout=True
    )
    for axis, trace in zip(axes, traces):
        axis.plot(
            trace.times() + trace.stats.starttime.timestamp, trace.data, "k", lw=0.8
        )
        axis.set_ylim(-limit, limit)
        axis.set_yticks([-limit, 0, limit])
        axis.yaxis.set_major_formatter("{x:.1e}")
        axis.set_ylabel(trace.stats.station, rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"{component} component displacement")
    fig.savefig(output)
    plt.close(fig)


def plot_seismograms(directory, output_x, output_z):
    stream = get_traces(directory)
    plot_component(stream, "X", output_x)
    plot_component(stream, "Z", output_z)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_seismograms(
        "OUTPUT_FILES/seismograms",
        "OUTPUT_FILES/figures/seismograms_X.png",
        "OUTPUT_FILES/figures/seismograms_Z.png",
    )
