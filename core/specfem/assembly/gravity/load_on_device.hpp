#pragma once

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/datatype/simd.hpp"
#include "specfem/point/assembly_index.hpp"
#include "specfem/point/index.hpp"

namespace specfem::assembly {

namespace gravity_impl {

template <specfem::element::medium_tag MediumTag, bool UseSIMD,
          typename FieldType, typename ViewType, int NComp>
KOKKOS_FORCEINLINE_FUNCTION void load_point_components(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const FieldType &field, const ViewType &view,
    typename specfem::datatype::simd<type_real, UseSIMD>::datatype (
        &out)[NComp]) {
  using simd = specfem::datatype::simd<type_real, UseSIMD>;
  using value_type = typename simd::datatype;
  if constexpr (!UseSIMD) {
    const int iglob = field.template get_iglob<true, MediumTag>(index);
    for (int component = 0; component < NComp; ++component) {
      out[component] = view(iglob, component);
    }
  } else {
    constexpr int simd_size = simd::size();
    int iglob[simd_size];
    for (int lane = 0; lane < simd_size; ++lane) {
      iglob[lane] = index.mask(lane)
                        ? field.template get_iglob<true, MediumTag>(index, lane)
                        : 0;
    }
    for (int component = 0; component < NComp; ++component) {
      out[component] = value_type([&](std::size_t lane) {
        return index.mask(lane) ? view(iglob[lane], component)
                                : static_cast<type_real>(0.0);
      });
    }
  }
}

} // namespace gravity_impl

/**
 * @brief Load density-weighted solid gravity at a point index (scalar or SIMD).
 * @tparam UseSIMD Whether the point index is SIMD-vectorized.
 * @tparam FieldType Simulation field container supplying medium-local indices.
 * @param index 3D point index.
 * @param field Simulation field container.
 * @param gravity Device gravity container.
 * @param vector Output Cartesian vector (rho * (-g) * r_hat).
 */
template <bool UseSIMD, typename FieldType>
KOKKOS_FORCEINLINE_FUNCTION void load_solid_gravity_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const FieldType &field,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    typename specfem::datatype::simd<type_real, UseSIMD>::datatype (
        &vector)[3]) {
  gravity_impl::load_point_components<specfem::element::medium_tag::elastic,
                                      UseSIMD>(
      index, field, gravity.solid_density_gravity, vector);
}

/**
 * @brief Load density-weighted solid gravity gradient at a point index.
 * @tparam UseSIMD Whether the point index is SIMD-vectorized.
 * @tparam FieldType Simulation field container supplying medium-local indices.
 * @param index 3D point index.
 * @param field Simulation field container.
 * @param gravity Device gravity container.
 * @param gradient Output tensor in xx, yy, zz, xy, xz, yz order.
 */
template <bool UseSIMD, typename FieldType>
KOKKOS_FORCEINLINE_FUNCTION void load_solid_gravity_gradient_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const FieldType &field,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    typename specfem::datatype::simd<type_real, UseSIMD>::datatype (
        &gradient)[6]) {
  gravity_impl::load_point_components<specfem::element::medium_tag::elastic,
                                      UseSIMD>(
      index, field, gravity.solid_density_gravity_gradient, gradient);
}

/**
 * @brief Load fluid gravity vector at a point index (scalar or SIMD).
 * @tparam UseSIMD Whether the point index is SIMD-vectorized.
 * @tparam FieldType Simulation field container supplying medium-local indices.
 * @param index 3D point index.
 * @param field Simulation field container.
 * @param gravity Device gravity container.
 * @param vector Output Cartesian vector (-rho*g/kappa * r_hat).
 */
template <bool UseSIMD, typename FieldType>
KOKKOS_FORCEINLINE_FUNCTION void load_fluid_gravity_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const FieldType &field,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    typename specfem::datatype::simd<type_real, UseSIMD>::datatype (
        &vector)[3]) {
  gravity_impl::load_point_components<specfem::element::medium_tag::acoustic,
                                      UseSIMD>(
      index, field, gravity.fluid_gravity_vector, vector);
}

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
 * @brief Load fluid gravity and the full-gravity scalar when present.
 * @param index Acoustic medium-local index from simulation_field::get_iglob.
 * @param gravity Device gravity container.
 * @param vector Output Cartesian vector.
 * @param factor Scalar output (zero when full gravity is disabled).
 */
KOKKOS_INLINE_FUNCTION void
load_on_device(const specfem::point::assembly_index<false> &index,
               const Gravity<specfem::element::dimension_tag::dim3> &gravity,
               type_real (&vector)[3], type_real &factor) {
  for (int component = 0; component < 3; ++component) {
    vector[component] = gravity.fluid_gravity_vector(index.iglob, component);
  }
  factor = gravity.fluid_minus_rho_g_over_kappa.data()
               ? gravity.fluid_minus_rho_g_over_kappa(index.iglob)
               : 0;
}

} // namespace specfem::assembly
