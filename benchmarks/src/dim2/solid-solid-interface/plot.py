import glob
import os

import matplotlib
import numpy as np
import obspy

matplotlib.use("Agg")


def get_traces(directory):
    traces = []
    files = glob.glob(os.path.join(directory, "*.sem*"))
    ## iterate over all seismograms
    for filename in files:
        station_name = os.path.splitext(os.path.basename(filename))[0]
        network, station, location, channel = station_name.split(".")[:4]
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


def plot_seismograms(directory, output, height):
    stream = get_traces(directory)
    stream.plot(size=(1000, height)).savefig(output, dpi=300)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_seismograms(
        "OUTPUT_FILES/seismograms_psv", "OUTPUT_FILES/figures/seismograms_psv.png", 750
    )
    plot_seismograms(
        "OUTPUT_FILES/seismograms_sh", "OUTPUT_FILES/figures/seismograms_sh.png", 400
    )
