#pragma once

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/datatype/simd.hpp"
#include "specfem/point/gravity.hpp"
#include "specfem/point/index.hpp"

namespace specfem::assembly {

namespace gravity_impl {

/**
 * @brief Copy the gravity row of a GLL point (or of each SIMD lane) out of a
 * medium-local gravity view.
 *
 * Gravity is stored at the medium-local assembled points of @p field, so the
 * row is the field's own point number.
 */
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
    const int point = field.template get_iglob<true, MediumTag>(
        index.ispec, index.iz, index.iy, index.ix);
    for (int component = 0; component < NComp; ++component) {
      out[component] = view(point, component);
    }
  } else {
    constexpr int simd_size = simd::size();
    int point[simd_size];
    for (int lane = 0; lane < simd_size; ++lane) {
      point[lane] = index.mask(lane)
                        ? field.template get_iglob<true, MediumTag>(
                              index.ispec + lane, index.iz, index.iy, index.ix)
                        : 0;
    }
    for (int component = 0; component < NComp; ++component) {
      out[component] = value_type([&](std::size_t lane) {
        return index.mask(lane) ? view(point[lane], component)
                                : static_cast<type_real>(0.0);
      });
    }
  }
}

} // namespace gravity_impl

/**
 * @brief No-op load when the point carries no gravity data.
 *
 * Selected when gravity is disabled for the kernel or the medium has no
 * gravity terms, so kernels can load gravity unconditionally.
 *
 * @tparam IndexType Point index type.
 * @tparam FieldType Simulation field type.
 * @tparam ContainerType Any gravity container (or placeholder).
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @param index Point index (unused).
 * @param field Simulation field (unused).
 * @param gravity Gravity container (unused).
 * @param point_gravity Empty point gravity (unused).
 */
template <typename IndexType, typename FieldType, typename ContainerType,
          typename Tags, specfem::element::gravity_tag GravityTag>
  requires(!specfem::point::gravity<Tags, GravityTag>::is_enabled)
KOKKOS_FORCEINLINE_FUNCTION void
load_on_device(const IndexType & /*index*/, const FieldType & /*field*/,
               const ContainerType & /*gravity*/,
               specfem::point::gravity<Tags, GravityTag> & /*point_gravity*/) {}

/**
 * @brief Load Cowling solid gravity coefficients at a point (scalar or SIMD).
 *
 * @tparam Tags Point tags of a 3D elastic medium.
 * @tparam FieldType Simulation field type.
 * @param index 3D point index.
 * @param field Simulation field whose point numbering indexes the gravity
 * views (any simulation field of the assembly).
 * @param gravity Device gravity container.
 * @param point_gravity Output \f$ \rho\mathbf{g} \f$ and
 * \f$ \rho\nabla\mathbf{g} \f$.
 */
template <typename Tags, typename FieldType>
  requires(Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_FORCEINLINE_FUNCTION void load_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3,
                                Tags::using_simd> &index,
    const FieldType &field,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &point_gravity) {
  gravity_impl::load_point_components<specfem::element::medium_tag::elastic>(
      index, field, gravity.solid_density_gravity,
      point_gravity.density_gravity);
  gravity_impl::load_point_components<specfem::element::medium_tag::elastic>(
      index, field, gravity.solid_density_gravity_gradient,
      point_gravity.density_gravity_gradient);
}

/**
 * @brief Load the Cowling fluid gravity vector at a point (scalar or SIMD).
 *
 * @tparam Tags Point tags of a 3D acoustic medium.
 * @tparam FieldType Simulation field type.
 * @param index 3D point index.
 * @param field Simulation field whose point numbering indexes the gravity
 * views (any simulation field of the assembly).
 * @param gravity Device gravity container.
 * @param point_gravity Output \f$ -\rho g/\kappa\,\hat{\mathbf{r}} \f$.
 */
template <typename Tags, typename FieldType>
  requires(Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_FORCEINLINE_FUNCTION void load_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3,
                                Tags::using_simd> &index,
    const FieldType &field,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &point_gravity) {
  gravity_impl::load_point_components<specfem::element::medium_tag::acoustic>(
      index, field, gravity.fluid_gravity_vector, point_gravity.fluid_gravity);
}

} // namespace specfem::assembly
