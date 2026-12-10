#include "specfem/assembly/assembly/dim3/globe_gravity.hpp"
#include <stdexcept>

void specfem::assembly::dim3_impl::check_gravity_mode(
    const specfem::mesh::globe_mesh_data &globe,
    const specfem::simulation::type simulation) {
  if (globe.full_gravity) {
    throw std::runtime_error(
        "Globe databases with FULL_GRAVITY enabled are not supported. "
        "For forward Cowling simulations, regenerate the database with "
        "GRAVITY enabled and FULL_GRAVITY disabled.");
  }
  if (globe.model_config.gravity &&
      simulation != specfem::simulation::type::forward) {
    throw std::runtime_error(
        "Globe Cowling gravity is supported only for forward simulations. "
        "Combined simulations require a database with GRAVITY disabled.");
  }
}

void specfem::assembly::dim3_impl::setup_gravity(
    const specfem::mesh::globe_mesh_data &globe,
    const specfem::globe::ModelEvaluator &evaluator,
    specfem::assembly::assembly<specfem::element::dimension_tag::dim3>
        &assembly) {
  assembly.gravity = { evaluator,
                       *globe.planet_constants,
                       globe.model_config.ellipticity,
                       globe.full_gravity,
                       assembly.mesh,
                       assembly.element_types,
                       assembly.fields.buffer };
  assembly.conforming_interfaces.configure_gravity(
      assembly.element_intersections, assembly.element_types, assembly.gravity);
}
