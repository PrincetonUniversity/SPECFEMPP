# Reference-Frequency Sensitivity Benchmark

This benchmark demonstrates the effect of the `reference-frequency` parameter on
viscoelastic attenuation in SPECFEM++. Nine simulations are run on the same
homogeneous attenuating medium (QKappa=100, Qmu=50), varying only the
reference frequency logarithmically from F0/10 to F0*10 (3–300 Hz for F0=30 Hz,
the default from the attenuation benchmark). The 9 log-spaced points give 4
frequencies below, the exact center (30 Hz), and 4 above. The resulting
seismograms are compared in a rainbow colormap plot, with the central frequency
(30 Hz) highlighted in black.

```bash
# install the dependencies, see the instructions in the benchmarks README.
cd path/to/benchmarks/src/dim2/homogeneous-medium-flat-topography-reference-frequency
uv run snakemake -j 1
```

The workflow can be started from any directory with
`snakemake -s <path>/Snakefile -j 1`: all of its paths are relative to the
directory of the `Snakefile`. The executables are taken from the `PATH`, or from
the `bin_dir` entry of an optional `benchmark_config.yaml` next to the
`Snakefile`.

The workflow meshes once, writes one solver configuration per reference
frequency from `specfem_config.yaml.in` with `generate_configs.py`, runs the
nine simulations and plots them with `plot_traces.py`. The output files are:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: the nine runs overlaid per station.
- `OUTPUT_FILES/mesh/{database.bin,STATIONS}`: the shared mesh.
- `OUTPUT_FILES/freq_{00..08}/specfem_config.yaml`: the generated solver
  configurations.
- `OUTPUT_FILES/freq_{00..08}/seismograms/AA.S000{1..6}.S2.CX{X,Z}.semv`:
  velocity seismograms of each run.
- `OUTPUT_FILES/freq_{00..08}/display/wavefield*.png`: wavefield snapshots every
  5 steps, only if the `display` writer is uncommented in
  `specfem_config.yaml.in`. `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield_freq_{00..08}.mp4`.

Run `uv run snakemake clean -j 1` to remove `OUTPUT_FILES`.

The reference figures are in `reference/`; the snapshot and video show the
30 Hz run (`freq_04`).
