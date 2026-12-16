# Fluid-solid bathymetry kernel

Traveltime kernels for a hydrophone in the water above a bathymetric fluid-solid
interface, for a teleseismic plane P wave entering from below. The model, mesh and
source are those of `../fluid-solid-bathymetry` (Pipatprathanporn et al. 2024); the
kernel workflow follows `../Tromp_2005`.

## Setup

- 20 km x 9.6 km, 250 x 120 elements (80 m wide), GLL4. Water above an elastic solid
  (rho 2500, vp 3400, vs 1963) with a seafloor between 4.4 and 5.5 km depth. Free
  surface on top, Stacey on the bottom and the sides.
- Source: 234 moment-tensor sources (Ricker, f0 = 6 Hz) along the bottom and left
  edges, time-shifted to form a plane P wave.
- One hydrophone `AA.S0001` at (10 km, 8.082 km), 1.518 km below the surface and
  3.6 km above the seafloor, recording pressure. The sea-surface reflection follows
  the direct pulse by 2 x 1.518 / 1.5 = 2.02 s.
- `dt = 1e-3 s`, `nstep = 4600` (-0.2 to 4.4 s); the direct pulse arrives at about
  3.5 s, the sea-surface reflection would arrive at about 5.5 s and is not
  simulated. The original benchmark runs 32500 steps.

## Workflow

1. Forward run, storing the wavefield and the absorbing-boundary values
   (`OUTPUT_FILES/ForwardWavefield`, about 0.4 GB), pressure at the hydrophone with
   a sample every step.
2. `compute_adjoint_sources.py`: the traveltime signal
   `g(t) = -w dp/dt / N`, `N = integral((w dp/dt)^2 dt)`, with `w` a cosine-tapered
   window (3.2 to 4.2 s, 20 % taper at each end, zero elsewhere), and the injected
   source `s(t) = -d^2g/dt^2 = w d^3p/dt^3 / N`. For a pressure measurement in a fluid
   the source of the adjoint potential equation is minus the second time derivative
   of the adjoint signal (Luo et al. 2013, Geophysics 78(4), eq. A-13); the solver
   injects the file as is. The time derivatives are taken of the unwindowed trace and
   the window is applied last (the window's own derivatives are dropped;
   differentiating the taper puts spikes at its corners). They are spectral, on the
   zero-padded and lightly end-tapered trace, with a cosine low-pass that passes up
   to 2.5 f0 (15 Hz) and is zero from 3.5 f0 (21 Hz), f0 read from the generated
   `line_source.yaml`, so that round-off in the stored trace is not amplified.
   The file is read as a scalar `P-component` of an `adjoint-source`, which an
   acoustic receiver needs; its time axis must match the simulation's (start time
   and `dt`), hence one sample per step.
3. Combined run: adjoint field plus reconstructed forward field. Kernels go to
   `OUTPUT_FILES/kernels/Kernels/<medium>/<name>.npy`, the pressure recorded from the
   reconstructed field to `OUTPUT_FILES/results_backward`.

The seismogram file name carries a band code that depends on `dt`
(`AA.S0001.S2.FXP`); change `TRACE` in the Snakefile and the adjoint source
file name in `adjoint_source.yaml.in` if `dt` changes.

## Figures and tables (in `OUTPUT_FILES`)

- `adjoint_source.png`: pressure with the window shaded, the window function, the
  traveltime signal g(t) and the injected source w d^3p/dt^3 / N on a shared time axis.
- `reconstruction.png`: forward pressure against the pressure from the reconstructed
  field. The offset between the two recordings is not assumed: shifts -2 to 2 are
  tried, the table is written to `reconstruction_shifts.txt` and the best shift is
  plotted.
- `kernels.png`: kappa, alpha, rho and rhop in both media; mu and beta in the solid
  only. Every element is drawn from its own GLL points. Each kernel has one symmetric
  colour scale shared by both media, clipped at the 99.5th percentile of |K| over both
  media. The interface, source line and hydrophone are marked. The kernels are
  singular at point sources. For display only, the plot sets them to zero in the
  elements within half an element of any source point and brings them back to full
  value over a half-element Gaussian edge, derived from the mesh; the kernel files
  are not modified.
- `interface_table.txt`: kappa and rho kernels of the water and the solid at the GLL
  points that both share on the seafloor near the hydrophone, with their ratio.

## Running

From `benchmarks/build/<preset>/dim2/fluid-solid-bathymetry-kernel`:

```bash
uv run snakemake -j 1
uv run snakemake clean -j 1
```
