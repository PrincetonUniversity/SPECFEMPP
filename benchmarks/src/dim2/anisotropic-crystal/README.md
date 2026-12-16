# Anisotropic Crystal example

This example demonstrates how to run wave prpagation simulations in an
anisotropic crystal.

```bash
# install the dependencies, see the instructions in the benchmarks README.
cd path/to/benchmarks/src/dim2/anisotropic-crystal
```

Then, run the example

```bash
uv run snakemake -j 1
```

The workflow can be started from any directory with
`snakemake -s <path>/Snakefile -j 1`: all of its paths are relative to the
directory of the `Snakefile`. The executables are taken from the `PATH`, or from
the `bin_dir` entry of an optional `benchmark_config.yaml` next to the
`Snakefile`.

This will run the mesher, then the simulation and generate the output files in
the `OUTPUT_FILES` directory. The output files are:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: plots of 5 selected traces.
- `OUTPUT_FILES/seismograms/AA.S00{01..50}.S2.FX{X,Z}.semd`: displacement
  seismograms for the 50 stations.
- `OUTPUT_FILES/display/wavefield*.png`: wavefield snapshots every 2 steps, only
  if the `display` writer is uncommented in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

Run `uv run snakemake clean -j 1` to remove `OUTPUT_FILES`.

The reference figures are in `reference/traces_cookbook.png` and `reference/wavefield1400.png`; the larger
`reference/` images are the same results at a higher resolution.

## Auxiliary plotting

Some plotting for presentations and reports can be done with the following
additions.

### Source-Station geometry

To plot the station for this example, please use

```bash
python extras/plot_geometry.py
```

which produces `OUTPUT_FILES/figures/geometry.png`.


### The wavefield

The `display` writer in `specfem_config.yaml` saves wavefield snapshots to
`OUTPUT_FILES/display`. To get more snapshots, lower its `time-interval`
(for example to 25), then run `snakemake clean` and `snakemake` again.

If you have `ImageMagick` installed, you can first crop the images to remove
most of the white border (smaller disk footprint) with the following command:

```bash
mkdir output_cropped
for file in $(ls OUTPUT_FILES/display/wavefield*.png);
  do bname=$(basename $file);
  magick $file -crop 1760x1760+400+400 output_cropped/$bname;
done;
```

And then, use the following command to create an animated gif:

```bash
convert -coalesce -delay 1 -loop 0 output_cropped/wavefield*.png anisotropic-crystal.gif
```

This will create a file `anisotropic-crystal.gif` that shows the wavefield
propagation during the simulation.
