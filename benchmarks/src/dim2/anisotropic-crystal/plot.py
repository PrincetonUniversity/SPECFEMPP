import glob
import os

import numpy as np
import obspy

STATIONS = ["S0010", "S0020", "S0030", "S0040", "S0050"]


def get_traces(directory):
    """Read the seismograms of the selected stations into an obspy Stream."""
    files = []
    for station in STATIONS:
        files += sorted(glob.glob(os.path.join(directory, f"??.{station}.S2.FX?.semd")))

    traces = []
    for filename in files:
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


def plot_traces(directory, output):
    """Plot the Z component of the selected stations."""
    stream = get_traces(directory)
    stream.select(component="Z").plot(size=(800, 1000)).savefig(output)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    stream = get_traces("OUTPUT_FILES/seismograms")
    stream.select(component="X").plot(size=(1000, 750))
    stream.select(component="Z").plot(size=(1000, 750))
    plt.show()
