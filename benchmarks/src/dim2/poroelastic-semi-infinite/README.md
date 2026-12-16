# Wave propagation through a poroelastic medium

In this example we simulate wave propagation from a force source through a
homogeneous 2-dimensional poroelastic medium with free surfaces on all edges.

## Running the examples

To run the examples, you first need to install uv following these
[instructions](https://docs.astral.sh/uv/getting-started/installation). Once you've done
so, you can install the dependencies for the examples by running the following
command in the current directory:

```bash
# verify uv is installed
uv --version

# install dependencies
uv sync --group examples

```

After installing the dependencies, you can run the examples by running the following command within the example directory you want to run:

```bash

# run the example
uv run snakemake -j 1

# or to run the example on a slurm cluster
uv run snakemake --executor slurm -j 1

```

## Outputs

All outputs are written to `OUTPUT_FILES`:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: displacement seismograms of station
  `S0001`.
- `OUTPUT_FILES/seismograms/AA.S0001.S2.FX{X,Z}.semd`: the displacement
  seismograms.
- `OUTPUT_FILES/display/wavefield*.png`: wavefield snapshots every 3 steps, only
  if the `display` writer is uncommented in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

The executables are taken from the `PATH`, or from the `bin_dir` entry of an
optional `benchmark_config.yaml` next to the `Snakefile`.

The reference results are in `reference/`: `traces_X.png`, `traces_Z.png`, the
snapshot `wavefield000600.png` and the video `wavefield.mp4`.

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
