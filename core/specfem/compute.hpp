#pragma once

#include "compute/compute_derivatives.hpp"
#include "compute/compute_seismograms.hpp"
#include "compute/impl/compute_coupling.hpp"
#include "compute/impl/compute_source_interaction.hpp"
#include "compute/impl/compute_stiffness_interaction.hpp"
#include "compute/impl/divide_mass_matrix.hpp"
#include "compute/initialize_mass_matrix.hpp"

/**
 * @brief Kokkos-based computational kernels.
 *
 * This namespace contains computational kernels implemented
 * using the Kokkos performance portability library. The kernels are designed to
 * run efficiently on various computing architectures including CPUs, GPUs, and
 * other accelerators.
 *
 */
namespace specfem::compute {}
