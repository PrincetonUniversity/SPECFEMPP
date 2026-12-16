# Wave propagation through homogeneous medium with no interfaces

In this example we simulate wave propagation through a 2-dimensional homogeneous medium. For a step-by-step guide on this example, please refer to the [documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/cookbooks/dim2/homogeneous-medium/index.html).

## Files

- `Par_file`, `topography_file.dat`: mesh parameters and interfaces for `xmeshfem2D`.
- `single_source.yaml`, `specfem_config.yaml`: source and solver configuration.
- `plot.py`: plots the seismograms into `OUTPUT_FILES/figures`.
- `reference/`: figures, wavefield snapshot and video this benchmark produces.

Outputs:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: plots of the seismograms.
- `OUTPUT_FILES/seismograms/AA.S000{1..6}.S2.CX{X,Z}.semv`: velocity seismograms.
- `OUTPUT_FILES/display/wavefield*.png`: wavefield snapshots every 5 steps, only
  if the `display` writer is uncommented in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

Everything the workflow generates is written to `OUTPUT_FILES`.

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

cd <example directory>

# run the example
uv run snakemake -j 1

# or to run the example on a slurm cluster
uv run snakemake --executor slurm -j 1

```

The workflow can be started from any directory: all of its paths are relative to
the directory of the `Snakefile`.

```bash
snakemake -s <path>/Snakefile -j 1
```

The executables are taken from the `PATH`, or from the `bin_dir` entry of an
optional `benchmark_config.yaml` next to the `Snakefile`.

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
