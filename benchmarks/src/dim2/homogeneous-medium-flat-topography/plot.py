import glob
import os

import numpy as np
import obspy


def get_traces(directory):
    traces = []
    ## iterate over all seismograms
    for filename in sorted(glob.glob(os.path.join(directory, "*.sem*"))):
        network, station, location, channel = os.path.basename(filename).split(".")[:4]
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


def plot_traces(directory, output_x, output_z):
    stream = get_traces(directory)
    stream.select(component="X").plot(size=(800, 1000)).savefig(output_x)
    stream.select(component="Z").plot(size=(800, 1000)).savefig(output_z)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")

    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_traces(
        "OUTPUT_FILES/seismograms",
        "OUTPUT_FILES/figures/traces_X.png",
        "OUTPUT_FILES/figures/traces_Z.png",
    )
