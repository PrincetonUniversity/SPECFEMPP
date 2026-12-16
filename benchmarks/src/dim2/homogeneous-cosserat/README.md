# Homogeneous Cosserat medium

This example simulates wave propagation in a 2-dimensional homogeneous
Cosserat medium with a point force source, and records displacement, rotation,
intrinsic rotation and the curl of the displacement.

```bash
# install the dependencies, see the instructions in the benchmarks README.
cd path/to/benchmarks/src/dim2/homogeneous-cosserat
uv run snakemake -j 1
```

The workflow can be started from any directory with
`snakemake -s <path>/Snakefile -j 1`: all of its paths are relative to the
directory of the `Snakefile`. The executables are taken from the `PATH`, or from
the `bin_dir` entry of an optional `benchmark_config.yaml` next to the
`Snakefile`.

The mesher generates the stations from `Par_file` into `OUTPUT_FILES/STATIONS`
(the committed `STATIONS` file is a copy for reference). The output files are:

- `OUTPUT_FILES/figures/unified_traces.png`: displacement, rotation, curl and
  intrinsic rotation seismograms of the 8 stations.
- `OUTPUT_FILES/figures/geometry.png`: source and station geometry.
- `OUTPUT_FILES/figures/reference_comparison.png`: comparison with the
  finite-difference reference traces in `reference/traces_fd`.
- `OUTPUT_FILES/seismograms/AA.S000{1..8}.S2.*`: seismograms (`FXX.semd`,
  `FXZ.semd`, `FXY.semr`, `FXY.semir`, `FXY.semc`).
- `OUTPUT_FILES/display/wavefield*.png`: snapshots of the out-of-plane rotation
  (`y` component) every 3 steps, only if the `display` writer is uncommented
  in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

The reference results are in `reference/`: the three figures above,
`wavefield000600.png` and `wavefield.mp4` (both show the rotation field).

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
