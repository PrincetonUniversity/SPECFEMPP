# Marmousi2 Benchmark

This benchmark uses the Marmousi2 model with an externally generated mesh from CUBIT.
The mesh files are included in the `MESH-default` directory.

The Marmousi2 model is a complex synthetic velocity model commonly used for testing
seismic wave propagation codes. This benchmark uses the default CUBIT-generated mesh.

## Running the benchmark

Install the dependencies following the instructions in the benchmarks README,
then, from this directory, run

```bash
uv run snakemake -j 1
```

The workflow can be started from any directory with
`snakemake -s <path>/Snakefile -j 1`: all of its paths are relative to the
directory of the `Snakefile`. The executables are taken from the `PATH`, or from
the `bin_dir` entry of an optional `benchmark_config.yaml` next to the
`Snakefile`. The simulation is long (100000 time steps); a GPU build is
recommended.

This runs the mesher, then the simulation, and writes the output to
`OUTPUT_FILES`:

- `OUTPUT_FILES/figures/traces_{X,Z}.png`: record sections of the 10 receivers away
  from the source.
- `OUTPUT_FILES/seismograms/AA.S00{01..11}.S2.FX{X,Z}.semd`: displacement
  seismograms.
- `OUTPUT_FILES/display/wavefield*.png`: wavefield snapshots, only if the
  `display` writer is uncommented in `specfem_config.yaml`.
  `uv run snakemake -j 1 video` combines them into
  `OUTPUT_FILES/figures/wavefield.mp4`.

The reference results are in `reference/`: `traces_X.png` and `traces_Z.png`
and `wavefield.mp4`, from a GPU run of 1000000 steps (5 s), ten times longer than
the committed configuration (0.5 s).

Run `uv run snakemake clean -j 1` to remove `OUTPUT_FILES`.

## Details

- **Mesh**: External mesh from CUBIT (4-node quadrilateral elements)
- **Source**: Ricker wavelet force source in the water layer (it acts as a pressure source) at (5000.0, 3450.0) meters with f0=5.0 Hz
- **Receivers**: 11 receivers distributed along a horizontal line from x=1000m to x=11000m at z=3450m
- **Time stepping**: Newmark scheme with dt=5.0e-6s for 100000 steps (0.5s total)
- **Boundary conditions**: Stacey absorbing conditions on bottom, left, and right edges

## Additional Resources

This benchmark includes several directories for mesh generation and alternative meshes:

- **CUBIT_meshing/** - Scripts and files for generating the mesh using CUBIT/Trelis
  - Python scripts for creating, meshing, smoothing, and exporting the mesh
  - CUBIT journal files
  - Pre-generated CUBIT mesh files (.cub format)

- **MESH-default/** - Default mesh used by the benchmark
  - Contains all mesh files needed to run the simulation

- **DATA/** - Legacy SPECFEM2D parameter files for different mesh configurations
  - `Par_file` - Default parameter file
  - `Par_file.mesh-improved` - Parameter file for improved meshes
  - `SOURCE` and `SOURCE.mesh-improved` - Source files for different configurations

- **improved_mesh_from_Hom_Nath_Gharti_2016_using_CUBIT_higher_resolution/** - Higher resolution improved mesh from 2016

- **improved_mesh_from_Hom_Nath_Gharti_2016_using_CUBIT_lower_resolution/** - Lower resolution improved mesh from 2016

- **improved_mesh_from_Hom_Nath_Gharti_2023_using_CUBIT_higher_resolution/** - Latest higher resolution improved mesh from 2023

- **original_mesh_from_Yann_Capdeville_2009_using_Gmsh/** - Original mesh generated using Gmsh

These directories are provided for reference and manual mesh generation but are not required to run the benchmark.
