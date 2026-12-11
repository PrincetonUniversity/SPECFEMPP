#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/setup.hpp"
#include "specfem/tags.hpp"

namespace specfem::compute {

/**
 * @brief Compute local mass-matrix contributions for one medium.
 *
 * Accumulates the local (per-rank) mass-matrix contributions for the medium and
 * wavefield identified by @p Tags, iterating over all property/attenuation/
 * boundary combinations. When @p Tags carries an `mpi_tag`, only the matching
 * (inner/outer) element subset is computed, enabling communication-computation
 * overlap; otherwise all elements are computed.
 *
 * @tparam NGLL Number of GLL points
 * @tparam Tags Compile-time tags (dimension, wavefield, medium[, mpi_tag])
 * @param assembly The assembly object containing the mesh and fields
 * @param dt Time step for the simulation
 */
template <int NGLL, typename Tags>
void compute_mass_matrix(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const type_real &dt);

/**
 * @brief Invert the assembled mass matrix for one medium.
 *
 * @tparam NGLL Number of GLL points (unused, kept for call-site symmetry)
 * @tparam Tags Compile-time tags (dimension, wavefield, medium)
 * @param assembly The assembly object containing the mesh and fields
 */
template <int NGLL, typename Tags>
void invert_mass(specfem::assembly::assembly<Tags::dimension_tag> &assembly);

} // namespace specfem::compute
