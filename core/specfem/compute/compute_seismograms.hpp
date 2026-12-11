#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/tags.hpp"

namespace specfem::compute {
/**
 * @brief Computes the seismograms for the simulation
 *
 * This function computes the seismograms for the simulation. It is
 * specialized for different medium types and properties.
 *
 * @tparam WavefieldType Type of the wavefield (e.g., elastic, acoustic)
 * @tparam DimensionTag Dimension tag (e.g., 2D, 3D)
 * @tparam NGLL Number of GLL points
 * @param assembly The assembly object containing the mesh and other
 * @param isig_step Time step for which the seismograms are computed
 */
template <int NGLL, typename Tags>
void compute_seismograms(
    specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const int &isig_step);
} // namespace specfem::compute
