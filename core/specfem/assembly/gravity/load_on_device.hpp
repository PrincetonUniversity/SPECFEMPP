#pragma once

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/point/assembly_index.hpp"

namespace specfem::assembly {

/**
 * @brief Load density-weighted solid gravity and its density-weighted gradient.
 * @param index Elastic medium-local index from simulation_field::get_iglob.
 * @param gravity Device gravity container.
 * @param vector Output Cartesian vector.
 * @param gradient Output tensor in xx, yy, zz, xy, xz, yz order.
 */
KOKKOS_INLINE_FUNCTION void
load_on_device(const specfem::point::assembly_index<false> &index,
               const Gravity<specfem::element::dimension_tag::dim3> &gravity,
               type_real (&vector)[3], type_real (&gradient)[6]) {
  for (int component = 0; component < 3; ++component) {
    vector[component] = gravity.solid_density_gravity(index.iglob, component);
  }
  for (int component = 0; component < 6; ++component) {
    gradient[component] =
        gravity.solid_density_gravity_gradient(index.iglob, component);
  }
}

/**
 * @brief Load the fluid gravity vector.
 * @param index Acoustic medium-local index from simulation_field::get_iglob.
 * @param gravity Device gravity container.
 * @param vector Output Cartesian vector \f$ -\rho g/\kappa\,\hat{\mathbf{r}}
 * \f$.
 */
KOKKOS_INLINE_FUNCTION void
load_on_device(const specfem::point::assembly_index<false> &index,
               const Gravity<specfem::element::dimension_tag::dim3> &gravity,
               type_real (&vector)[3]) {
  for (int component = 0; component < 3; ++component) {
    vector[component] = gravity.fluid_gravity_vector(index.iglob, component);
  }
}

} // namespace specfem::assembly
