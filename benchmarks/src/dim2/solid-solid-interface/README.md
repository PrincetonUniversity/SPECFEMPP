# Wave propagration through solid-solid interface

This example is for a solid-solid simulation that is often used in Jeroen
Tromp's Computational Seismology course at Princeton University.

For a step-by-step guide on this example, please refer to the
[documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/sections/cookbooks/wavepropagation/dim2/solid-solid-interface/index.html).

The workflow runs the mesher once and then two simulations, P-SV and SH, with
`specfem_config_psv.yaml` and `specfem_config_sh.yaml`. Seismograms are written
to `OUTPUT_FILES/seismograms_psv` and `OUTPUT_FILES/seismograms_sh`, and the plots
(`plot_psv.py`, `plot_sh.py`) to `OUTPUT_FILES/figures/seismograms_{psv,sh}.png`.

Wavefield snapshots are written every 25 steps to `OUTPUT_FILES/display_psv` and
`OUTPUT_FILES/display_sh`, only if the `display` writers are uncommented in
the two configuration files. `uv run snakemake -j 1 video` combines them into
`OUTPUT_FILES/figures/wavefield_{psv,sh}.mp4`.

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

After installing the dependencies, you can run the examples by running the
following command within the example directory you want to run:

```bash

# run the example
uv run snakemake -j 1

# or to run the example on a slurm cluster
uv run snakemake --executor slurm -j 1

```

The workflow can be started from any directory: all of its paths are relative to
the directory of the `Snakefile`, and everything it generates is written to
`OUTPUT_FILES` there.

```bash
snakemake -s <path>/Snakefile -j 1
```

The executables are taken from the `PATH`, or from the `bin_dir` entry of an
optional `benchmark_config.yaml` next to the `Snakefile`.

## Cleaning up

To clean up the example directory, you can run the following command in the
directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
