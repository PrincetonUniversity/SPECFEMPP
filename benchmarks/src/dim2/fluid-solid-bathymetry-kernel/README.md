# Fluid-solid bathymetry kernel

Traveltime kernels for a hydrophone in the water above a bathymetric fluid-solid
interface, for a teleseismic plane P wave entering from below. The model, mesh and
source are those of `../fluid-solid-bathymetry`, contributed by Sirawich
Pipatprathanporn and part of [Pipatprathanporn et al.
(2024)](https://doi.org/10.1093/gji/ggae238); the kernel workflow follows
`../Tromp_2005`. For a step-by-step guide, see `index.rst` in this directory, which
is the cookbook page of the
[documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/sections/cookbooks/kernels/dim2/fluid-solid-bathymetry-kernel/index.html).

## Outputs

The workflow writes to `OUTPUT_FILES`:

- `figures/adjoint_source.png`: forward pressure with the window, the window
  function, the traveltime signal and the injected adjoint source.
- `figures/reconstruction.png` and `figures/reconstruction_shifts.txt`: forward
  pressure against the pressure from the reconstructed field, misfit per sample
  shift.
- `figures/kernels.png`: the six kernels of both media, each divided by its
  scale (99.5th percentile of the absolute value, printed in the panel) so one
  colour bar covers all panels, zeroed near the sources for display
  only; the water shows the zero colour in the shear kernels.
- `interface_table.txt`: kappa and rho kernels of the water and the solid at the
  GLL points both share on the seafloor near the hydrophone, with their ratio.

`reference/` holds the three figures of a run of this workflow.

## Technical notes

- The forward run stores the wavefield and the absorbing-boundary values in
  `OUTPUT_FILES/ForwardWavefield` (about 0.3 GB).
- `dt = 1.5e-3 s`, `nstep = 3070` (-0.2 to 4.4 s); the direct pulse arrives at
  about 3.5 s, the sea-surface reflection (2 x 1.518 / 1.5 = 2.02 s later) is not
  simulated. The original benchmark runs 32500 steps.
- The adjoint source (Luo et al. 2013, Geophysics 78(4), eq. A-13) is read as a
  scalar `P-component` of an `adjoint-source`, which an acoustic receiver needs;
  its time axis must match the simulation's (start time and `dt`), hence one
  seismogram sample per step.
- The seismogram file name carries a band code that depends on `dt`
  (`AA.S0001.S2.CXP`); change `TRACE` in the `Snakefile` and the file name in
  `adjoint_source.yaml` if `dt` changes.
- `line_source.yaml` lists the 234 plane-wave sources explicitly, so that the
  directory is self-contained. It is written by
  `../fluid-solid-bathymetry/generate_line_source.py`.

## Running the example

Install the dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation):

```bash
uv sync --group examples
```

Then run the workflow in this directory:

```bash
uv run snakemake -j 1

# or on a slurm cluster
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

```bash
uv run snakemake clean -j 1
```
