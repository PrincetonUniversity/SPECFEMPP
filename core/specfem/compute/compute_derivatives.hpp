#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/setup.hpp"
#include "specfem/tags.hpp"

namespace specfem {
namespace compute {

/**
 * @brief Compute Frechet derivatives.
 *
 * @tparam DimensionTag Dimension of the problem.
 * @tparam NGLL Number of GLL points.
 * @param assembly Assembly object.
 * @param dt Time interval.
 */
template <int NGLL, typename Tags>
void compute_derivatives(
    const specfem::assembly::assembly<Tags::dimension_tag> &assembly,
    const type_real &dt);

} // namespace compute
} // namespace specfem
