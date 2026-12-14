# Acoustic-elastic explosion kernel

Adjoint traveltime kernels for a pressure measurement in a water layer above an
elastic solid. The directory name is historical; the source is an explosion.

## Setup

- Domain 20 x 20 km horizontally (x, y in [-10, 10] km), 12 km deep. Free surface
  on top, Stacey boundaries on the sides and bottom.
- Water, 0 to -4 km: rho 1000, vp 1500. Solid, -4 to -12 km: rho 2700, vp 6000,
  vs 3464.102.
- Mesh: 24 x 24 x 15 elements of 0.8 to 0.83 km (5 water layers, 10 solid layers),
  minimum resolved period about 0.69 s.
- Source at (0, 0, -9 km): isotropic moment tensor, Mxx = Myy = Mzz = 1e17 N m,
  Ricker with f0 = 0.6 Hz.
- Hydrophone `TEST.F` at (0, 0, -2.5 km), recording pressure.
- `dt = 0.005 s`, `nstep = 1600` (start time -2 s, end 6 s).

## Workflow

1. Forward run, storing the wavefield and absorbing-boundary values.
2. `compute_adjoint_sources.py`: the traveltime signal
   `g(t) = -w dp/dt / N`, `N = integral((w dp/dt)^2 dt)`, with `w` a cosine-tapered
   window (0.2 to 3.4 s, 20 % taper at each end, zero elsewhere), and the injected
   source `s(t) = -d^2g/dt^2 = w d^3p/dt^3 / N`. For a pressure measurement in a fluid
   the source of the adjoint potential equation is minus the second time derivative
   of the adjoint signal (Luo et al. 2013, Geophysics 78(4), eq. A-13); the solver
   injects the file as is. The derivatives are taken of the unwindowed trace and the
   window is applied last (the window's own derivatives are dropped; differentiating
   the taper puts spikes at its corners). They are spectral, on the zero-padded and
   lightly end-tapered trace, with a cosine low-pass that passes up to 2.5 f0 and is
   zero from 3.5 f0 (f0 read from `source.yaml`), so that round-off in the stored
   trace is not amplified. This is the cross-correlation traveltime misfit of the
   direct P pulse. The window ends before the sea-surface reflection (onset about
   4.4 s).
3. Combined run: adjoint field plus reconstructed forward field; kernels go to
   `OUTPUT_FILES/kernels/Kernels/<medium>/<name>.npy`, the reconstructed pressure
   at F to `OUTPUT_FILES/results_backward`.

The stored boundary values grow with the number of boundary elements and steps
(about 3.5 GB here); do not raise `nstep` or refine the mesh without checking.
The seismogram file name carries a band code that depends on `dt`
(`TEST.F.S3.HXP`); change `TRACE` in the Snakefile if `dt` changes enough to
alter it.

## Running

From the build directory `benchmarks/build/<preset>/dim3/acoustic_elastic_force_kernel`:

```bash
uv run snakemake -j 1
```

## Figures

- `OUTPUT_FILES/adjoint_source.png`: forward pressure with the window shaded, the
  window function, the traveltime signal g(t) and the injected source
  `w d^3p/dt^3 / N` on a shared time axis.
- `OUTPUT_FILES/kernels.png`: kappa, alpha, rhop and rho on the x-z plane through
  source and station; mu and beta in the solid only. Each kernel has one symmetric
  colour scale shared by water and solid, clipped at the 96th percentile of |K|
  over both media. The water kernel is about an order of magnitude stronger than
  the solid one, so its core saturates at this scale; that keeps the kernel in the
  solid visible. The slice is sampled finer than the GLL spacing, which only
  smooths the rendering. Source, station and the interface are marked. The kernels are
  singular at the point source, where they alternate in sign from one GLL point
  to the next. For display only, the plot sets them to zero in the elements within
  half an element of the source and brings them back to full value over a
  half-element Gaussian edge; the kernel files are not modified. A few weak
  specks remain in the next ring of elements.
- `OUTPUT_FILES/reconstruction.png`: forward pressure at F against the pressure
  from the reconstructed field, aligned by the one-sample offset between the two
  recordings; the normalised L2 misfit (about 5e-5) and the correlation are
  printed to the log.
- `OUTPUT_FILES/interface_table.txt`: kappa and rho kernels of the water and the
  solid at the GLL points they share on the seafloor (z = -4 km), on the x axis from
  x = 0 to 3 km, with their ratio; the median ratio and sign agreement over the
  interface where |water kappa| exceeds 5 % of its maximum.

## Result

Reconstruction misfit 4.9e-5 (correlation 1.0000). The 99.5th percentile of |K| is
about 8.7e-11 (kappa) and 3.1e-11 (rho) in the water, 5.4e-12 and 1.7e-11 in the solid.
On the seafloor the water and solid kernels are of the same order and agree in sign
at 80 % (kappa) and 87 % (rho) of the significant points, with median water/solid
ratios of 9.0 (kappa) and 0.35 (rho), against 0.37 for rho_f/rho_s. Directly under
the hydrophone (x < 0.5 km) the signs still differ; the source lies only half a P
wavelength below the seafloor, so vertical-incidence ratios are rough here.
