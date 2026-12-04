#pragma once

/**
 * @brief Physics computations for seismic wave propagation media.
 *
 * Provides computational functions for acoustic, elastic, poroelastic,
 * electromagnetic, and cosserat media in 2D/3D with isotropic/anisotropic
 * properties. Uses template dispatch for compile-time medium selection.
 *
 * **Core functions:**
 * - `compute_stress()`: Stress tensor from field derivatives
 * - `compute_wavefield()`: Wavefield from intrinsic fields
 * - `compute_source_contribution()`: Source terms
 * - `compute_frechet_derivatives()`: Sensitivity kernels
 * - `add_cowling_gravity_stress()`, `add_cowling_gravity_gradient()`,
 *   `cowling_fluid_gravity()`: 3D Globe Cowling gravity terms
 * - `constitutive_tensor()`: Fourth-order constitutive tensor entries \f$
 * C_{akbl} \f$ from point properties
 * management
 */
namespace specfem::medium_physics {}

#include "medium_physics/compute_attenuation.hpp"
#include "medium_physics/compute_cosserat_couple_stress.hpp"
#include "medium_physics/compute_cosserat_stress.hpp"
#include "medium_physics/compute_coupling.hpp"
#include "medium_physics/compute_cowling_gravity.hpp"
#include "medium_physics/compute_damping_force.hpp"
#include "medium_physics/compute_frechet_derivatives.hpp"
#include "medium_physics/compute_source_contribution.hpp"
#include "medium_physics/compute_strain.hpp"
#include "medium_physics/compute_stress.hpp"
#include "medium_physics/compute_wavefield.hpp"
#include "medium_physics/constitutive_tensor.hpp"
#include "medium_physics/mass_matrix_component.hpp"
