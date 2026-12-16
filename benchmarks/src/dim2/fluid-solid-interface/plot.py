import glob
import os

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


def plot_seismograms(directory, output_x, output_z):
    stream = get_traces(directory)
    stream.select(component="X").plot(size=(1000, 750)).savefig(output_x)
    stream.select(component="Z").plot(size=(1000, 750)).savefig(output_z)


if __name__ == "__main__":
    os.makedirs("OUTPUT_FILES/figures", exist_ok=True)
    plot_seismograms(
        "OUTPUT_FILES/seismograms",
        "OUTPUT_FILES/figures/seismograms_X.png",
        "OUTPUT_FILES/figures/seismograms_Z.png",
    )
