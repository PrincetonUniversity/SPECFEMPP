#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/tags.hpp"

namespace specfem::compute::impl {

/**
 * @brief Compute stiffness interaction for a single element-tag combination.
 *
 * Dispatches the appropriate stiffness kernel (gather or scatter) for all
 * elements matching the compile-time tag combination in Tags.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam Tags Compile-time tags (dimension, medium, property, attenuation,
 *              boundary, wavefield, and mpi)
 * @param assembly The assembly object containing the mesh
 * @param istep Current time step
 * @return Number of elements processed
 */
template <int NGLL, typename Tags>
int compute_stiffness_interaction_core(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int &istep);

/**
 * @brief Compute stiffness interaction for one inner/outer element subset.
 *
 * Iterates all tag combinations for the medium and wavefield identified by
 * @p Tags, restricted to the inner or outer element
 * subset carried by `Tags::mpi_tag`.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam Tags Compile-time tags (dimension, medium, wavefield, mpi)
 * @param assembly The assembly object containing the mesh
 * @param istep Current time step
 * @return Number of elements updated in this inner/outer subset
 */
template <int NGLL, typename Tags>
int compute_stiffness_interaction(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int istep);

} // namespace specfem::compute::impl
