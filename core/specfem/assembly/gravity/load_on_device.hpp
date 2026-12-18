#pragma once

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/datatype.hpp"
#include "specfem/point/gravity.hpp"
#include "specfem/point/index.hpp"
#include <Kokkos_SIMD.hpp>

namespace specfem::assembly {

namespace gravity_impl {

/**
 * @brief Load the Cartesian position of a GLL point.
 *
 * @tparam on_device Whether to read the device or the host coordinates.
 * @tparam UseSIMD Whether @p index is a SIMD index (device only).
 * @tparam MeshType Assembly mesh type.
 * @param index Compute-domain point index.
 * @param mesh Assembly mesh holding the GLL coordinates.
 * @param position Output position, m.
 */
template <bool on_device, bool UseSIMD, typename MeshType>
KOKKOS_FORCEINLINE_FUNCTION void load_position(
    const specfem::point::index<specfem::element::dimension_tag::dim3, UseSIMD>
        &index,
    const MeshType &mesh,
    specfem::datatype::VectorPointViewType<type_real, 3, UseSIMD> &position) {
  if constexpr (!on_device) {
    for (int c = 0; c < 3; ++c) {
      position(c) = mesh.h_coord(index.ispec, index.iz, index.iy, index.ix, c);
    }
  } else if constexpr (!UseSIMD) {
    for (int c = 0; c < 3; ++c) {
      position(c) = mesh.coord(index.ispec, index.iz, index.iy, index.ix, c);
    }
  } else {
    using simd = specfem::datatype::simd<type_real, true>;
    using tag_type = typename simd::tag_type;
    const auto mask = index.template get_mask<simd>();
    for (int c = 0; c < 3; ++c) {
      position(c) = Kokkos::Experimental::simd_partial_load(
          &mesh.coord(index.ispec, index.iz, index.iy, index.ix, c), mask,
          tag_type());
    }
  }
}

/**
 * @brief Load the Cowling gravity terms of any gravity-carrying medium at a
 * point.
 *
 * Reads the values the container stores at the point through the shared
 * domain accessor, then lets the point type build its gravity terms from
 * them and the point position.
 *
 * @tparam on_device Whether to read the device or the host views.
 * @tparam Tags Point tags of a medium with Cowling gravity terms.
 * @tparam MeshType Assembly mesh type.
 * @param index Compute-domain point index.
 * @param mesh Assembly mesh holding the GLL coordinates.
 * @param gravity Gravity container.
 * @param point_gravity Output point gravity.
 */
template <bool on_device, typename Tags, typename MeshType>
KOKKOS_FORCEINLINE_FUNCTION void
load(const specfem::point::index<specfem::element::dimension_tag::dim3,
                                 Tags::using_simd> &index,
     const MeshType &mesh,
     const Gravity<specfem::element::dimension_tag::dim3> &gravity,
     specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>
         &point_gravity) {
  using PointGravityType =
      specfem::point::gravity<Tags, specfem::element::gravity_tag::cowling>;
  const auto &container =
      gravity.template get_container<Tags::medium_tag,
                                     specfem::element::gravity_tag::cowling>();
  auto local = index;
  local.ispec = index.ispec - container.element_range.begin_index();

  typename PointGravityType::stored_type stored;
  if constexpr (on_device) {
    container.load_device_values(local, stored);
  } else {
    container.load_host_values(local, stored);
  }
  typename PointGravityType::vector_type position;
  load_position<on_device>(index, mesh, position);
  point_gravity = PointGravityType(stored, position);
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
