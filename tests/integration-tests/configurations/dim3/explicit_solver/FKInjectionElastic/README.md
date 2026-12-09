# FK plane-wave injection, slow elastic layer over an elastic half-space

| Layer | ρ | vp | vs |
|---|---|---|---|
| elastic, 0 to −30 km | 2500 | 2500 | 1250 |
| elastic half-space | 2700 | 3000 | 1732.051 |

Back-azimuth 0°. Tolerance 1e-2.

Box 300 km × 200 km × 120 km, 12 × 8 × 8 elements (GLL4), interface at −30 km,
free surface on top, Stacey on the sides and bottom, all of them injection faces
(`STACEY_AS_INJECTION_BOUNDARY = .true.` in `provenance/specfempp/Mesh_Par_file`).
P wave at take-off 20°, frequency-max 0.2 Hz; dt = 0.3 s, 600 steps.

The case runs with the in-tree FK plugin (`plugins/fk-injection`), configured by
`fk.yaml`: the model of `provenance/fortran/DATA/FKmodel`, the wavefront origin
SPECFEM3D derives, and `reproduce-specfem3d-reference: true`. Without the
`fk_injection` plugin target the case is skipped. The reference traces are
SPECFEM3D's FK coupling on the same mesh.

## Recreating the traces

```bash
export SPECFEMPP_BINDIR=<build>/bin
export SPECFEM3D_BINDIR=<specfem3d>/bin
```

From this directory run `snakemake -j 1`.
