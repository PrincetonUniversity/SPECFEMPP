#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/enums.hpp"
#include "specfem/globe/model_evaluator.hpp"
#include "specfem/mesh.hpp"

namespace specfem::assembly::dim3_impl {

/**
 * @brief Reject globe gravity modes the solver does not support.
 *
 * Full gravity (perturbations of the gravitational potential) is not
 * implemented, and Cowling gravity is supported only for forward simulations.
 *
 * @param globe Globe database metadata.
 * @param simulation Simulation type of the run.
 * @throws std::runtime_error for full-gravity databases, or for Cowling
 * gravity in a non-forward simulation.
 */
void check_gravity_mode(const specfem::mesh::globe_mesh_data &globe,
                        specfem::simulation::type simulation);

/**
 * @brief Build Cowling gravity and the core-boundary coupling coefficients.
 *
 * Precomputes the element-wise gravity coefficients from the reference model
 * for the elements tagged with gravity, together with the CMB/ICB boundary
 * scalars, and configures the CMB/ICB elastic-acoustic interfaces. Must run
 * after the mesh, element types and interfaces are set up.
 *
 * @param globe Globe database metadata (planet constants, model options).
 * @param evaluator Model evaluator validated against the database.
 * @param assembly 3-D assembly whose gravity and interfaces are filled.
 */
void setup_gravity(
    const specfem::mesh::globe_mesh_data &globe,
    const specfem::globe::ModelEvaluator &evaluator,
    specfem::assembly::assembly<specfem::element::dimension_tag::dim3>
        &assembly);

} // namespace specfem::assembly::dim3_impl
