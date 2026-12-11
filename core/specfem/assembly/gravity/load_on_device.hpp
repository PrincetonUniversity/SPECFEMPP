#pragma once

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/datatype/simd.hpp"
#include "specfem/point/gravity.hpp"
#include "specfem/point/index.hpp"
#include <Kokkos_SIMD.hpp>

namespace specfem::assembly {

namespace gravity_impl {

/**
 * @brief Read every stored value of an element-wise gravity container at a
 * GLL point and pass it to @p store(value, i).
 *
 * Same access path as the material properties: a direct read for scalar
 * indices and one contiguous partial load along the element axis for SIMD
 * indices.
 *
 * @tparam on_device Whether to read the device or the host views.
 * @tparam UseSIMD Whether @p index is a SIMD index (device only).
 * @param index Compute-domain point index.
 * @param container Element-wise container of the point's medium.
 * @param store Callable receiving each stored value and its position.
 */
template <bool on_device, bool UseSIMD, typename ContainerType, typename Store>
KOKKOS_FORCEINLINE_FUNCTION void for_each_stored_value(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const ContainerType &container, const Store &store) {
  auto local = index;
  local.ispec = index.ispec - container.element_range.begin_index();
  if constexpr (!on_device) {
    container.for_each_on_host(
        local, [&](type_real &value, const std::size_t i) { store(value, i); });
  } else if constexpr (!UseSIMD) {
    container.for_each_on_device(
        local,
        [&](const type_real &value, const std::size_t i) { store(value, i); });
  } else {
    using simd = specfem::datatype::simd<type_real, true>;
    using tag_type = typename simd::tag_type;
    const auto mask = index.template get_mask<simd>();
    container.for_each_on_device(local, [&](const type_real &value,
                                            const std::size_t i) {
      store(Kokkos::Experimental::simd_partial_load(&value, mask, tag_type()),
            i);
    });
  }
}

/**
 * @brief Load the Cartesian position of a GLL point.
 *
 * @tparam on_device Whether to read the device or the host coordinates.
 * @tparam UseSIMD Whether @p index is a SIMD index (device only).
 * @param index Compute-domain point index.
 * @param mesh Assembly mesh holding the GLL coordinates.
 * @param position Output position, m.
 */
template <bool on_device, bool UseSIMD, typename MeshType>
KOKKOS_FORCEINLINE_FUNCTION void
load_position(const specfem::point::index<specfem::element::dimension_tag::dim3,
                                          UseSIMD> &index,
              const MeshType &mesh,
              typename specfem::datatype::simd<type_real, UseSIMD>::datatype (
                  &position)[3]) {
  if constexpr (!on_device) {
    for (int c = 0; c < 3; ++c) {
      position[c] = mesh.h_coord(index.ispec, index.iz, index.iy, index.ix, c);
    }
  } else if constexpr (!UseSIMD) {
    for (int c = 0; c < 3; ++c) {
      position[c] = mesh.coord(index.ispec, index.iz, index.iy, index.ix, c);
    }
  } else {
    using simd = specfem::datatype::simd<type_real, true>;
    using tag_type = typename simd::tag_type;
    const auto mask = index.template get_mask<simd>();
    for (int c = 0; c < 3; ++c) {
      position[c] = Kokkos::Experimental::simd_partial_load(
          &mesh.coord(index.ispec, index.iz, index.iy, index.ix, c), mask,
          tag_type());
    }
  }
}

/**
 * @brief Rebuild the Cowling solid gravity terms at a point from the stored
 * coefficients and the point position.
 */
template <bool on_device, typename Tags, typename MeshType>
  requires(Tags::medium_tag == specfem::element::medium_tag::elastic)
KOKKOS_FORCEINLINE_FUNCTION void
load(const specfem::point::index<specfem::element::dimension_tag::dim3,
                                 Tags::using_simd> &index,
     const MeshType &mesh,
     const Gravity<specfem::element::dimension_tag::dim3> &gravity,
     specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
         &point_gravity) {
  using value_type = typename specfem::point::gravity<
      Tags, specfem::element::gravity_tag::cowling>::value_type;
  value_type coefficient[2];
  for_each_stored_value<on_device>(
      index,
      gravity.template get_container<specfem::element::medium_tag::elastic,
                                     specfem::element::gravity_tag::cowling>(),
      [&](const auto &value, const std::size_t i) { coefficient[i] = value; });
  value_type x[3];
  load_position<on_device>(index, mesh, x);

  // rho*g = b x and rho*grad(g) = b I + d x x^T
  const auto &b = coefficient[0];
  const auto &d = coefficient[1];
  const value_type dx = d * x[0];
  const value_type dy = d * x[1];
  auto &g = point_gravity.density_gravity;
  auto &h = point_gravity.density_gravity_gradient;
  g[0] = b * x[0];
  g[1] = b * x[1];
  g[2] = b * x[2];
  h[0] = b + dx * x[0];
  h[1] = b + dy * x[1];
  h[2] = b + d * x[2] * x[2];
  h[3] = dx * x[1];
  h[4] = dx * x[2];
  h[5] = dy * x[2];
}

/**
 * @brief Rebuild the Cowling fluid gravity vector at a point from the stored
 * coefficient and the point position.
 */
template <bool on_device, typename Tags, typename MeshType>
  requires(Tags::medium_tag == specfem::element::medium_tag::acoustic)
KOKKOS_FORCEINLINE_FUNCTION void
load(const specfem::point::index<specfem::element::dimension_tag::dim3,
                                 Tags::using_simd> &index,
     const MeshType &mesh,
     const Gravity<specfem::element::dimension_tag::dim3> &gravity,
     specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
         &point_gravity) {
  using value_type = typename specfem::point::gravity<
      Tags, specfem::element::gravity_tag::cowling>::value_type;
  value_type factor[1];
  for_each_stored_value<on_device>(
      index,
      gravity.template get_container<specfem::element::medium_tag::acoustic,
                                     specfem::element::gravity_tag::cowling>(),
      [&](const auto &value, const std::size_t i) { factor[i] = value; });
  value_type x[3];
  load_position<on_device>(index, mesh, x);
  auto &g = point_gravity.fluid_gravity;
  g[0] = factor[0] * x[0];
  g[1] = factor[0] * x[1];
  g[2] = factor[0] * x[2];
}

} // namespace gravity_impl

/**
 * @brief No-op load when the point carries no gravity data.
 *
 * Selected when gravity is disabled for the kernel or the medium has no
 * gravity terms, so kernels can load gravity unconditionally.
 *
 * @tparam IndexType Point index type.
 * @tparam MeshType Assembly mesh type.
 * @tparam ContainerType Any gravity container (or placeholder).
 * @tparam Tags Point tags.
 * @tparam GravityTag Gravity approximation of the kernel.
 * @param index Point index (unused).
 * @param mesh Assembly mesh (unused).
 * @param gravity Gravity container (unused).
 * @param point_gravity Empty point gravity (unused).
 */
template <typename IndexType, typename MeshType, typename ContainerType,
          typename Tags, specfem::element::gravity_tag GravityTag>
  requires(!specfem::point::gravity<Tags, GravityTag>::is_enabled)
KOKKOS_FORCEINLINE_FUNCTION void
load_on_device(const IndexType & /*index*/, const MeshType & /*mesh*/,
               const ContainerType & /*gravity*/,
               specfem::point::gravity<Tags, GravityTag> & /*point_gravity*/) {}

/**
 * @brief Load the Cowling gravity terms at a point on the device (scalar or
 * SIMD).
 *
 * The container stores radial coefficients; the vector and tensor are
 * rebuilt from them and the position of the GLL point. For elastic media the
 * output is \f$ \rho\mathbf{g} \f$ and \f$ \rho\nabla\mathbf{g} \f$; for
 * acoustic media it is \f$ -\rho g/\kappa\,\hat{\mathbf{r}} \f$.
 *
 * @tparam Tags Point tags of a 3D elastic or acoustic medium.
 * @tparam MeshType Assembly mesh type.
 * @param index 3D point index.
 * @param mesh Assembly mesh holding the device GLL coordinates.
 * @param gravity Gravity container.
 * @param point_gravity Output point gravity.
 */
template <typename Tags, typename MeshType>
KOKKOS_FORCEINLINE_FUNCTION void load_on_device(
    const specfem::point::index<specfem::element::dimension_tag::dim3,
                                Tags::using_simd> &index,
    const MeshType &mesh,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &point_gravity) {
  gravity_impl::load<true>(index, mesh, gravity, point_gravity);
}

/**
 * @brief Load the Cowling gravity terms at a point on the host.
 *
 * Host counterpart of @ref load_on_device for scalar indices.
 *
 * @tparam Tags Point tags of a 3D elastic or acoustic medium (no SIMD).
 * @tparam MeshType Assembly mesh type.
 * @param index 3D point index.
 * @param mesh Assembly mesh holding the host GLL coordinates.
 * @param gravity Gravity container.
 * @param point_gravity Output point gravity.
 */
template <typename Tags, typename MeshType>
  requires(!Tags::using_simd)
void load_on_host(
    const specfem::point::index<specfem::element::dimension_tag::dim3, false>
        &index,
    const MeshType &mesh,
    const Gravity<specfem::element::dimension_tag::dim3> &gravity,
    specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
        &point_gravity) {
  gravity_impl::load<false>(index, mesh, gravity, point_gravity);
}

} // namespace specfem::assembly
