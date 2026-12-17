# Build System

SPECFEM++ uses CMake with [CMakePresets](../../CMakePresets.json).

## CMake Options

| CMake Option | Default | Description |
|---|---|---|
| `SPECFEM_ENABLE_MPI` | `OFF` | Enable MPI for distributed-memory parallelism |
| `SPECFEM_ENABLE_HDF5` | `OFF` | Enable HDF5 I/O backend |
| `SPECFEM_ENABLE_ADIOS2` | `OFF` | Enable ADIOS2 I/O backend |
| `SPECFEM_ENABLE_NPZ` | `OFF` | Enable NumPy NPZ backend |
| `SPECFEM_ENABLE_VTK` | `ON` | Enable VTK visualization output |
| `SPECFEM_ENABLE_SIMD` | `OFF` | Enable Kokkos SIMD vectorization |
| `SPECFEM_ENABLE_DOUBLE_PRECISION` | `OFF` | Use double instead of float |
| `SPECFEM_ENABLE_TENSOROPS` | `OFF` | TensorOperations element stiffness kernel (sum-factored); required to assemble the stiffness matrix and run the implicit solver, which otherwise throw at run time. Requires `SPECFEM_TENSOROPS_ROOT` pointing at a TensorOperations checkout |
| `SPECFEM_BUILD_TESTS` | `OFF` | Build unit tests |
| `SPECFEM_BINDING_PYTHON` | `OFF` | Build Python bindings |
| `SPECFEM_ENABLE_UNITY_BUILD` | `ON` | Unity build for faster compilation |
| `SPECFEM_KERNEL_SHARDS` | `16` (`4` on macOS) | Number of generated source files the stiffness and mass-matrix kernel instantiations are each split over, so they compile in parallel. More shards shorten the build when cores are free and cost extra CPU, because every file parses the headers again (see [Instantiation shards](#instantiation-shards)) |

## Quick Start

```bash
# CPU serial build
cmake --preset serial -B build
cmake --build build

# NVIDIA GPU build
cmake --preset cuda -B build
cmake --build build
```

## Instantiation shards

The compute kernels the solver calls (`core/specfem/compute`) are explicitly
instantiated in generated source files instead of in the solver's own
translation unit, so they compile in parallel.

- **Generator.** `core/specfem/compute/kernel_instantiations.cpp` builds a
  small tool, called as `<tool> <kernel> <shard file>...`. Its `kernels` table
  has one row per kernel entry point: the function name, the `.tpp` file that
  defines it, and which tags the solver passes to it. It instantiates each
  entry point for every NGLL in `solver_ngll` and every medium in
  `medium_groups` (`core/specfem/solver/solver_combinations.hpp`). The
  property, attenuation and boundary combinations are expanded inside the
  entry point, so they compile in the same file.
- **Writer.** `specfem::tag_dispatch::InstantiationShards`
  (`core/specfem/tag_dispatch/instantiation_shards.hpp`) writes one line per
  instantiation, `template decltype(f<A>) f<A>;`, round-robin over the files,
  and skips lines it wrote before.
- **CMake.** `specfem_add_instantiation_shards(<target> <kernel> GENERATOR
  <tool> SHARDS <count>)` (`cmake/instantiation_shards.cmake`) runs the tool
  at build time and adds `<kernel>_shard_<i>.cpp` to the target, each its own
  translation unit. A shard
  count that is not a positive integer stops the configure step; a kernel
  name the tool does not know fails the build with the list of known names.

To add a kernel: declare the entry point in a `.hpp`, define it in a `.tpp`,
add a row to `kernels`, and add its name to a `foreach` in
`core/specfem/compute/CMakeLists.txt`. Callers include only the `.hpp` and
link `specfem::compute`. A new stepped medium needs only its entry in
`medium_groups`; a new tag expanded inside a kernel needs no change to the
generator or CMake.

## Dependency Management

Dependencies are fetched automatically via CMake `FetchContent` if not found on the system:

- Kokkos
- yaml-cpp
- CLI11
- Boost

Optional dependencies (HDF5, ADIOS2, VTK, MPI) must be installed on the system and are detected via `find_package`.

---

← [Back to Index](../index.md)
