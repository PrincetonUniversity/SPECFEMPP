# Cowling gravity on a full-depth single-chunk isotropic PREM Earth

## Purpose

Code-to-code benchmark of the SPECFEM++ globe solver against SPECFEM3D_GLOBE with gravity
in the Cowling approximation (`GRAVITY = .true.`, `FULL_GRAVITY = .false.`). It is the
gravity-enabled counterpart of `basic_spherical_earth_chunk_isotropic_prem` and reuses
its source, stations, chunk and time stepping. Two things differ:

- `GRAVITY = .true.`;
- the mesh is not cut off at 770 km. It reaches down to the inner core, so the run has
  an elastic mantle and inner core, a fluid outer core, and the CMB and ICB fluid-solid
  interfaces. All Cowling terms are therefore active: the solid stress and
  gravity-gradient terms, the outer-core term, and the boundary term in the
  fluid-solid coupling.

## Settings

Only the differences from `basic_spherical_earth_chunk_isotropic_prem` are listed; see
that benchmark's README for the rest (chunk placement, stations, source, time
conventions).

| Parameter | Value | Reason |
| --- | --- | --- |
| `GRAVITY` | `.true.` | Cowling approximation |
| `FULL_GRAVITY` | `.false.` | perturbations of the potential are not implemented in SPECFEM++ |
| `REGIONAL_MESH_CUTOFF` | `.false.` | mesh the mantle, outer core and inner core |
| `NEX_XI`, `NEX_ETA` | 32 | 9360 elements: 8640 crust/mantle, 688 outer core, 32 inner core (a single chunk has no central cube) |
| `DT`, `NSTEP` | 0.10 s, 18000 | unchanged; the SPECFEM++ suggested time step is 0.119 s and is still set by the crust |
| `ELLIPTICITY`, `TOPOGRAPHY`, `ROTATION`, `ATTENUATION`, `OCEANS`, `ABSORBING_CONDITIONS` | `.false.` | as in the basic benchmark |

The mesher reports a 139.0 s empirical minimum period. The source (half duration 40 s)
excites shorter periods than the mesh resolves; this is a code-to-code comparison on the
same mesh, not a comparison with data.

## Status

Comparison (2026-12-11, SPECFEM++ serial `release` preset at `a9a77b61b` vs
SPECFEM3D_GLOBE `9c312cb2c`), normalised L2 misfit `||u - r|| / ||r||` over the common
window of each of the 66 traces:

| Comparison | min | mean | max |
| --- | --- | --- | --- |
| SPECFEM++ vs SPECFEM3D_GLOBE, gravity on (this benchmark) | 0.00015 | 0.00034 | 0.00102 |
| SPECFEM++ vs SPECFEM3D_GLOBE, gravity off, same mesh | 0.00015 | 0.00035 | 0.00103 |
| SPECFEM3D_GLOBE gravity on vs gravity off (size of the gravity signal) | 0.016 | 0.068 | 0.170 |

The zero-lag correlation is 1.0000 (at 5 digits) for every trace. The largest misfits
are on the E component of the closest stations (LVC, NNA), as in the basic benchmark.

Reading the table: gravity changes the seismograms by 7% on average, and the two codes
agree to 0.03% with gravity on, the same level as with gravity off. The gravity-on
misfit is 200 times smaller than the gravity signal.

Only the first row is reproduced by this benchmark. The other two rows came from
one-off runs on 2026-12-10 with `GRAVITY = .false.` in the same Par_file; their
seismograms are not stored.

Record sections from the run in the first row (SPECFEM++ in black, SPECFEM3D_GLOBE in
dashed red, each trace normalised), and the source-receiver geometry. The copies in
`figures/` are stored by hand; a run writes fresh ones to `OUTPUT_FILES/`.

| Vertical | North | East |
| --- | --- | --- |
| ![Z record section](figures/Z_record_section.png) | ![N record section](figures/N_record_section.png) | ![E record section](figures/E_record_section.png) |

![Source and stations](figures/geometry.png)

Limits of what this shows:

- All receivers are at the surface. The outer-core and CMB/ICB terms act on the
  recorded traces only through core phases and long-period motion, so they are tested
  less directly than the mantle terms. The unit tests in
  `tests/unit-tests/compute/dim3_cowling_gravity.cpp` check those kernels term by term.
- Forward simulation only, one rank, isotropic PREM, no attenuation.

## Running

```bash
cmake --preset release
cmake --build build/release --target specfem xmeshfem3D_globe
cd benchmarks/build/release/dim3_globe/cowling_gravity_chunk_isotropic_prem
uv run snakemake -j 1                # mesh, SPECFEM++ solver, comparison
```

Alternatively, the CMake target `benchmark_dim3_globe_cowling_gravity_chunk_isotropic_prem`
runs the serial mesher only.

On an Apple Silicon laptop (M3, serial) the SPECFEM++ solver took 17.1 min for the 18000
steps. SPECFEM3D_GLOBE (1 rank) took 7.4 min.

## Reference seismograms

Generated with a built SPECFEM3D_GLOBE checkout on 1 rank:

```bash
export SPECFEM3D_GLOBE_ROOT=/path/to/specfem3d_globe
uv run snakemake -j 1 generate_reference
```

The rule fails if the variable is unset. It runs `xmeshfem3D` and `xspecfem3D` from that
checkout on this benchmark's `DATA/` and writes the SAC binary files
`NET.STA.LX{E,N,Z}.sem.sac` into `reference_seismograms/`, which is a symlink into the
source tree. `reference_seismograms/provenance/` holds:

- `Par_file`, `CMTSOLUTION`, `STATIONS`: the inputs of the run;
- `output_mesher.txt`, `output_solver.txt`: the SPECFEM3D_GLOBE logs;
- `VERSION.txt`: commit, `git describe`, remote, configure line, compiler and flags,
  precision, MPI version, platform, date and rank count;
- `SHA256SUMS`: checksums of the SAC files (`shasum -a 256 -c provenance/SHA256SUMS`
  from `reference_seismograms/`).

Current reference:

- Fortran commit: `9c312cb2c` (v8.1.0-323, `./configure`, gfortran 15.2.0, `-g -O2`,
  single precision, Open MPI 5.0.9)
- the solver log reports "incorporating self-gravitation (Cowling approximation)"
- 9360 elements, DT 0.10 s, 18000 steps, 1800 samples per trace at 1 s, channel code
  `LX?`; total solver time 443 s

The SPECFEM3D_GLOBE executables must be built without static compilation (the default),
so that they accept this benchmark's Par_file.

## Comparison

`plot_seismograms.py` is the script of the basic benchmark: it reads both sides with
`obspy.read`, aligns them on the SAC `b` header (SPECFEM3D_GLOBE starts at -60 s,
SPECFEM++ at -80 s), and writes `OUTPUT_FILES/comparison.txt` with the misfit and
correlation per trace, record sections per component and `OUTPUT_FILES/geometry.png`.
`--max-misfit <value>` makes it exit non-zero when any trace exceeds the value.

## Cleaning up

```bash
uv run snakemake -j 1 clean
```
