# Wave propagation through homogeneous medium with/without attenuation

This is the exact same mesh as in the homogeneous elastic medium with flat
topography example, but now we simulate wave propagation through the medium
both with and without attenuation. For a step-by-step guide on this example,
please refer to the
[documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/sections/cookbooks/wavepropagation/dim2/homogeneous-medium-flat-topography-attenuation/index.html).

## Files

- `Par_File_attenuation_{off,on}`, `topography.dat`: mesh parameters and
  interfaces for `xmeshfem2D`. The two parameter files differ only in the
  quality factors and the output directory.
- `source.yaml`, `specfem_config_attenuation_{off,on}.yaml`: source and solver
  configurations.
- `plot_traces.py`: plots both runs on top of each other into
  `OUTPUT_FILES/figures`.
- `extras/plot_geometry.py`: plots the domain, source and stations into
  `OUTPUT_FILES/figures/geometry.png` (run `python extras/plot_geometry.py`
  after the mesher).
- `reference/`: figures, wavefield snapshot and videos this benchmark produces.

Outputs:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: seismograms with and without
  attenuation.
- `OUTPUT_FILES/seismograms_attenuation_{off,on}/AA.S000{1..6}.S2.CX{X,Z}.semv`:
  velocity seismograms.
- `OUTPUT_FILES/display_attenuation_{off,on}/wavefield*.png`: wavefield
  snapshots every 5 steps, only if the `display` writers are uncommented in the
  two configuration files. `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield_attenuation_{off,on}.mp4`.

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

# run the example
uv run snakemake -j 1

# or to run the example on a slurm cluster
uv run snakemake --executor slurm -j 2

```

Set `-j` to 2 to run the simulations with and without attenuation in
parallel.

The workflow can be started from any directory with
`snakemake -s <path>/Snakefile -j 1`: all of its paths are relative to the
directory of the `Snakefile`. The executables are taken from the `PATH`, or
from the `bin_dir` entry of an optional `benchmark_config.yaml` next to the
`Snakefile`.

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash
# clean up the example
uv run snakemake clean -j 1
```
