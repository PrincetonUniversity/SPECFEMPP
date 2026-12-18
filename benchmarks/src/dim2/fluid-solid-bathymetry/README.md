# Wave propagation through fluid-solid interface with bathymetry

This example simulates a tele-seismic plane wave within a fluid-solid domain.
This example is contributed by Sirawich Pipatprathanporn and is part of the
publication [Pipatprathanporn et al.
(2024)](https://doi.org/10.1093/gji/ggae238)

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


## Sources

`line_source.yaml` holds the 234 moment-tensor sources that form the plane wave.
It is written by `python generate_line_source.py`.

## Output

All generated files are written to `OUTPUT_FILES/`:

- `OUTPUT_FILES/figures/pressure_seismograms.png`: plot of the 2 pressure
  seismograms.
- `OUTPUT_FILES/seismograms/AA.S000{1,2}.S2.CXP.semp`: pressure seismograms for
  the 2 stations.
- `OUTPUT_FILES/display/wavefield*.png`: wavefield snapshots every 72 steps,
  only if the `display` writer is uncommented in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

## Cleaning up

To clean up the example directory, you can run the following command in the
directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
