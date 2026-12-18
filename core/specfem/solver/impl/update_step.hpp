#pragma once

#include "specfem/element.hpp"
#include "specfem/logger.hpp"
#include "specfem/simulation.hpp"
#include "specfem/solver/impl/update_medium.hpp"
#include "specfem/solver/solver_combinations.hpp"
#include "specfem/tags.hpp"
#include "specfem/timescheme.hpp"
#include <sstream>
#include <stdexcept>
#include <utility>

namespace specfem::solver::impl {

/**
 * @brief Log periodic time-marching progress.
 *
 * @param istep Current time step
 * @param nstep Total number of time steps
 * @param log_every Emit a log message every this many steps
 */
inline void log_time_marching_progress(const int istep, const int nstep,
                                       const int log_every = 10) {
  if (istep % log_every == 0) {
    std::ostringstream message;
    message << "Progress : executed " << istep << " steps of " << nstep
            << " steps";
    specfem::Logger::info(message.str());
  }
}

template <specfem::element::dimension_tag DimensionTag>
void check_medium_step_update(
    specfem::assembly::assembly<DimensionTag> &assembly, const int dofs_updated,
    const int elements_updated, const char *update_name) {
  const int total_dof_to_be_updated =
      2 * assembly.get_total_degrees_of_freedom();
  const int total_elements_to_be_updated =
      assembly.get_total_number_of_elements();

  if (dofs_updated != total_dof_to_be_updated) {
    std::ostringstream message;
    message << "The " << update_name
            << " step has not updated all the degrees of freedom. "
            << "Only " << dofs_updated << " out of " << total_dof_to_be_updated
            << " degrees of freedom have been updated.";

    throw std::runtime_error(message.str());
  }

  if (elements_updated != total_elements_to_be_updated) {
    std::ostringstream message;
    message << "The " << update_name
            << " step has not updated all the elements. "
            << "Only " << elements_updated << " out of "
            << total_elements_to_be_updated << " elements have been updated.";

    throw std::runtime_error(message.str());
  }
}

/**
 * @brief Predictor phase of the time scheme for one wavefield and medium.
 *
 * @tparam FieldType Wavefield being stepped
 * @param time_scheme Time integration scheme
 * @param medium Medium to predict
 * @return Number of degrees of freedom updated
 */
template <specfem::simulation::field_type FieldType>
int apply_predictor_phase(specfem::time_scheme::time_scheme &time_scheme,
                          const specfem::element::medium_tag medium) {
  if constexpr (FieldType == specfem::simulation::field_type::forward)
    return time_scheme.apply_predictor_phase_forward(medium);
  else if constexpr (FieldType == specfem::simulation::field_type::adjoint)
    return time_scheme.apply_predictor_phase_adjoint(medium);
  else
    return time_scheme.apply_predictor_phase_backward(medium);
}

/**
 * @brief Corrector phase of the time scheme for one wavefield and medium.
 *
 * @tparam FieldType Wavefield being stepped
 * @param time_scheme Time integration scheme
 * @param medium Medium to correct
 * @return Number of degrees of freedom updated
 */
template <specfem::simulation::field_type FieldType>
int apply_corrector_phase(specfem::time_scheme::time_scheme &time_scheme,
                          const specfem::element::medium_tag medium) {
  if constexpr (FieldType == specfem::simulation::field_type::forward)
    return time_scheme.apply_corrector_phase_forward(medium);
  else if constexpr (FieldType == specfem::simulation::field_type::adjoint)
    return time_scheme.apply_corrector_phase_adjoint(medium);
  else
    return time_scheme.apply_corrector_phase_backward(medium);
}

/**
 * @brief Advance one wavefield through one predictor/corrector step across
 * all media.
 *
 * Media are updated group by group in the order of
 * `specfem::solver::medium_groups`.
 *
 * The adjoint wavefield updates the solid media before the fluid, the reverse
 * of the forward step. The adjoint coupling terms read the adjoint potential
 * on the solid side, which the predictor has already finalised, and the solid
 * adjoint acceleration on the fluid side, which the predictor zeroes and only
 * the solid update restores.
 *
 * The backward reconstruction uses the forward order: the acoustic update
 * reads only displacements, which the predictor has already restored, while
 * the elastic coupling term reads the acoustic acceleration, which the
 * predictor zeroes. Only this order reproduces the forward accelerations, so
 * the reconstruction inverts the forward step.
 *
 * @tparam NGLL Number of GLL points per element edge
 * @tparam FieldType Wavefield being stepped
 * @tparam DimensionTag Spatial dimension
 * @param time_scheme Time integration scheme
 * @param assembly The assembly object containing the mesh and fields
 * @param mpi_buffers Solver-owned MPI buffers
 * @param istep Current time step
 * @param injection Injection method applied in every medium update, if any
 * @return {degrees of freedom updated, elements updated}
 */
template <int NGLL, specfem::simulation::field_type FieldType,
          specfem::element::dimension_tag DimensionTag>
std::pair<int, int> apply_step(
    specfem::time_scheme::time_scheme &time_scheme,
    specfem::assembly::assembly<DimensionTag> &assembly,
    specfem::solver::MPIBuffers<DimensionTag> &mpi_buffers, const int istep,
    specfem::injection::CouplingMethod<DimensionTag> *injection = nullptr) {

  int dofs_updated = 0;
  int elements_updated = 0;

  const auto predict = [&](const auto &medium_group) {
    for (const auto medium : medium_group.values)
      dofs_updated += apply_predictor_phase<FieldType>(time_scheme, medium);
  };

  const auto update_and_correct = [&](const auto &medium_group) {
    specfem::tag_dispatch::for_each(
        specfem::tag_dispatch::dimension_set<DimensionTag>{} *
            specfem::tag_dispatch::wavefield_set<FieldType>{} * medium_group,
        [&]<typename MediumTags>() {
          elements_updated += update_medium<NGLL, MediumTags>(
              assembly, mpi_buffers, istep, injection);
        });
    for (const auto medium : medium_group.values)
      dofs_updated += apply_corrector_phase<FieldType>(time_scheme, medium);
  };

  specfem::solver::for_each_medium_group<FieldType>(predict);
  specfem::solver::for_each_medium_group<FieldType>(update_and_correct);

  check_medium_step_update(assembly, dofs_updated, elements_updated,
                           specfem::simulation::to_string(FieldType).c_str());

  return { dofs_updated, elements_updated };
}

} // namespace specfem::solver::impl
