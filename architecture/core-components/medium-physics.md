# Medium Physics, Algorithms, and Compute Kernels

## Medium Physics (`specfem::medium_physics`)

**Files:** `core/specfem/medium_physics/`

This namespace provides **stateless, templated compute functions** that encode the physics for each medium type. These are called inside the solver's time-stepping loop. Functions are templated on element attributes so the compiler can inline and optimize per-medium.

| Function | Computes |
|---|---|
| `compute_stress` | Cauchy stress tensor from displacement gradients |
| `compute_wavefield` | Observable wavefield from intrinsic fields |
| `compute_source_contribution` | Force/moment-tensor source terms |
| `compute_frechet_derivatives` | Sensitivity kernel integrands |
| `compute_coupling` | Flux terms at fluid-solid/solid-solid interfaces |
| `compute_damping_force` | Viscous damping force (poroelastic) |
| `compute_cosserat_stress` | Cosserat (micropolar) stress tensor |
| `compute_cosserat_couple_stress` | Cosserat couple-stress tensor |
| `mass_matrix_component` | Per-point mass matrix contribution |

### Adjoint convention in fluids

In a kernel run the adjoint acoustic potential χ† is the adjoint pressure (Luo, Tromp, Denel and Calandra 2013, *Geophysics* 78(4), Appendix A), so the fluid-solid coupling of the adjoint wavefield differs from the forward one. The solid is loaded by the adjoint potential, with traction −χ† n (eq. A-23), and the fluid is driven by minus the normal adjoint acceleration of the solid, −n · ü† (eq. A-22). The forward and backward (reconstructed) wavefields use the forward terms, χ̈ n on the solid and n · u in the fluid, which follow from s = ρ⁻¹ ∇χ and p = −∂²χ/∂t² (eqs. A-4, A-5). Here n is the outward normal of the element receiving the term.

`specfem::element_coupling::attributes<Dimension, Interface>::coupled_data_class(wavefield)` selects the kind of coupled field each side reads: acoustic acceleration or potential on the solid side, elastic displacement or acceleration on the fluid side. `coupled_field_t<Connection, Wavefield>` is the matching point type. The point physics in `core/specfem/medium/dim2/coupling_terms/` and `core/specfem/medium/dim3/coupling_terms/` has one overload per coupled-field kind, so the field type alone selects the formula. The update order these terms require is described under the combined solver in [solver.md](solver.md#combined-solver-simulationtypecombined).

---

## Algorithms (`specfem::algorithms`)

**Files:** `core/specfem/algorithms/`

Reusable mathematical building blocks for SEM, all operating on `specfem::point` data types and dispatched through Kokkos parallel patterns:

| Algorithm | Description |
|---|---|
| `gradient` | Gradient of a vector field via Lagrange derivative polynomials |
| `divergence` | Divergence of a stress tensor |
| `interpolate` | Interpolate field to arbitrary point |
| `coupling_integral` | Boundary integral for coupled media |
| `transfer` | Field data transfer (e.g., scatter/gather) |
| `locate_point` | Find spectral element containing a physical coordinate |

---

## Compute Kernels (`specfem::compute`)

**Files:** `core/specfem/compute/`

High-level orchestration functions that wire together `algorithms`, `medium_physics`, and `assembly` data. These are called by the solver:

| Function | Description |
|---|---|
| `compute_derivatives` | Compute field spatial derivatives across all elements |
| `compute_seismograms` | Sample the wavefield at receiver GLL points |
| `initialize_mass_matrix` | Assemble the lumped mass matrix |

The sampled components are rotated into the receiver frame by `store_on_device`, which uses `is_vector_seismogram` to skip scalar seismogram types.

---

← [Back to Core Components](index.md) | [Back to Index](../index.md)
