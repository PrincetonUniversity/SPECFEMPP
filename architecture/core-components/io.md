# I/O Subsystem and Periodic Tasks

## I/O Subsystem (`specfem::io`)

**Files:** `core/specfem/io/`

The I/O layer is organized around abstract `reader` and `writer` base classes with multiple format backends.

### Mesh Readers

| Function | Format |
|---|---|
| `io::read_2d_mesh` | Fortran binary (MESHFEM2D output) |
| `io::read_3d_mesh` | Fortran binary (MESHFEM3D output) |

### Format Backends

| Backend | Description |
|---|---|
| `io::ASCII` | Plain text (default for seismograms) |
| `io::HDF5` | HDF5 binary (requires `SPECFEM_ENABLE_HDF5=ON`) |
| `io::ADIOS2` | ADIOS2 streaming/file I/O (requires `SPECFEM_ENABLE_ADIOS2=ON`) |
| `io::NPY` | NumPy `.npy` single-array binary |
| `io::NPZ` | NumPy `.npz` archive (requires `SPECFEM_ENABLE_NPZ=ON`) |

### Data-Type Writers/Readers

| Data type | Description |
|---|---|
| `io::seismogram::writer/reader` | Synthetic seismograms at receivers |
| `io::wavefield::writer/reader` | Full wavefield snapshots |
| `io::property::writer/reader` | Material property fields |
| `io::kernel::writer` | Fréchet sensitivity kernels |

Seismogram channel letters are X/Y/Z on a Cartesian mesh and E/N/Z on a UTM or globe mesh, selected from the projection by `enums::coordinate_frame`. SAC headers set CMPAZ/CMPINC for X/E, Y/N, and Z.

---

## Periodic Tasks (`specfem::periodic_tasks`)

**Files:** `core/specfem/periodic_tasks/`

`periodic_task<DimensionTag>` is an abstract base class for work that must be executed at regular intervals **during the time-stepping loop** (e.g., every N steps). Concrete tasks:

| Task | Description |
|---|---|
| `wavefield_checkpoint` | Define fixed-stride and subdivided checkpoint replay windows |
| `wavefield_writer` | Write wavefield snapshots to disk at configured intervals |
| `wavefield_reader` | Read pre-computed wavefield snapshots (adjoint setup) |
| `plot_wavefield` | Real-time or file-based wavefield visualization (VTK/PNG/JPG) |
| `check_signal` | Catch `SIGINT`/`SIGTERM` for graceful shutdown |

Tasks are collected in a `std::vector<shared_ptr<periodic_task>>` and executed by the solver at each configured step interval.

## Attenuation checkpoints

The adjoint restart state for each medium is in
`/StepNNNNNN/<medium>/Attenuation/`. Each saved view has two datasets.

- `<name>` is rank-one physical storage with `required_span_size()` elements.
  It includes layout padding.
- `<name>_layout` is a length-one string dataset containing the `hl1`
  descriptor. For ADIOS2, the backend represents a string dataset as a
  byte array with a version byte of 1, a 64-bit little-endian string count and,
  for each string, a 64-bit little-endian byte length followed by its bytes.

The `hl1` format records the value kind and size, empty and disabled flags,
displacement, hierarchical shape and strides, and logical extents.

```text
hl1;<type>;empty=<0|1>;disabled=<0|1>;disp=<n>;shape=<tree>;strides=<tree>;logical=(<n>,...)
```

The type is `int<bits>`, `uint<bits>`, `float<bits>`, or `bytes<n>`. Each tree
is a decimal leaf or a parenthesized, comma-separated list.
Before loading the payload, the reader checks that the saved and current
layouts have compatible element metadata, logical extents and state. For
nonempty views the layouts must also have identical displacement, physical
span and offsets for every valid logical index. If the layouts differ in
any of these checks, the reader rejects the checkpoint in debug and release
builds. A checkpoint without a layout descriptor requires a new forward run.

---

← [Back to Core Components](index.md) | [Back to Index](../index.md)
