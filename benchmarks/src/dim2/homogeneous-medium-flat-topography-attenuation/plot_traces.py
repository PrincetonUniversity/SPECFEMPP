import glob
import os

import matplotlib
import numpy as np
import obspy

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_traces(directory):
    """Read the seismograms in a directory into an obspy Stream."""
    traces = []
    for filename in sorted(glob.glob(os.path.join(directory, "*.sem*"))):
        station_id = os.path.splitext(os.path.basename(filename))[0]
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
    return obspy.Stream(traces)


def plot_comparison(stream_elastic, stream_attenuating, component, output):
    """Overlay one component of both runs, one panel per station."""
    elastic = stream_elastic.select(component=component)
    attenuating = stream_attenuating.select(component=component)
    stations = sorted(set(trace.stats.station for trace in elastic))
    figure, axes = plt.subplots(
        len(stations), 1, figsize=(10, 2 * len(stations)), sharex=True
    )
    axes = np.atleast_1d(axes)
    reference_time = obspy.UTCDateTime(0)
    for axis, station in zip(axes, stations):
        trace = elastic.select(station=station)[0]
        trace_attenuating = attenuating.select(station=station)[0]
        axis.plot(
            trace.times(reftime=reference_time),
            trace.data,
            label="attenuation off",
            color="black",
        )
        axis.plot(
            trace_attenuating.times(reftime=reference_time),
            trace_attenuating.data,
            label="attenuation on",
            color="red",
            linestyle="--",
        )
        axis.set_ylabel(station)
        axis.legend(loc="upper right", fontsize=6)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle(f"Component {component}: attenuation on vs. off")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_traces(directory_off, directory_on, output_x, output_z):
    """Plot the X and Z components of the runs without and with attenuation."""
    stream_elastic = get_traces(directory_off)
    stream_attenuating = get_traces(directory_on)
    plot_comparison(stream_elastic, stream_attenuating, "X", output_x)
    plot_comparison(stream_elastic, stream_attenuating, "Z", output_z)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_traces(
        "OUTPUT_FILES/seismograms_attenuation_off",
        "OUTPUT_FILES/seismograms_attenuation_on",
        "OUTPUT_FILES/figures/traces_X.png",
        "OUTPUT_FILES/figures/traces_Z.png",
    )
