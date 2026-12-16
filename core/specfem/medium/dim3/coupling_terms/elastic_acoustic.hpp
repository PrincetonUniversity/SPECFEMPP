#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/algorithms/transfer_interpolate.hpp"
#include "specfem/data_access.hpp"
#include "specfem/element.hpp"
#include "specfem/element_connections.hpp"
#include "specfem/element_coupling.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::medium_physics::impl {

/**
 * @brief Fluid pressure on the solid.
 *
 * Forward and backward fields (acceleration of the potential): the solid
 * boundary term
 * \f[ \int_\Gamma \ddot{\chi}\, \hat{n} \cdot \mathbf{w}\, d\Gamma, \f]
 * evaluated as \f$ a_i = \omega\, \hat{n}_i\, \ddot{\chi} \f$
 * (Komatitsch and Tromp 2002; Luo et al. 2013, eqs. A-4, A-5).
 *
 * Adjoint field of a kernel run (potential): the term
 * \f[ -\int_\Gamma \chi^\dagger\, \hat{n} \cdot \mathbf{w}\, d\Gamma, \f]
 * evaluated as \f$ a_i = -\omega\, \hat{n}_i\, \chi^\dagger \f$ (Luo,
 * Tromp, Denel and Calandra 2013, Geophysics 78(4), eq. A-23).
 *
 * Here \f$ \hat{n} \f$ is the outward normal of the solid (self) element
 * and \f$ \omega \f$ the face factor.
 */
template <typename CoupledInterfaceType, typename CoupledFieldType,
          typename SelfFieldType>
KOKKOS_INLINE_FUNCTION void compute_coupling(
    const std::integral_constant<
        specfem::element::dimension_tag,
        specfem::element::dimension_tag::dim3> /*dimension_dispatch*/,
    const std::integral_constant<specfem::element_connections::type,
                                 specfem::element_connections::type::
                                     weakly_conforming> /*connection_dispatch*/,
    const std::integral_constant<specfem::element_coupling::interface_tag,
                                 specfem::element_coupling::interface_tag::
                                     elastic_acoustic> /*interface_dispatch*/,
    const CoupledInterfaceType &interface_data,
    const CoupledFieldType &coupled_field, SelfFieldType &self_field) {

  static_assert(
      specfem::data_access::is_displacement<CoupledFieldType>::value ||
          specfem::data_access::is_acceleration<CoupledFieldType>::value,
      "CoupledFieldType must be a displacement or an acceleration type");
  static_assert(specfem::data_access::is_acceleration<SelfFieldType>::value,
                "SelfFieldType must be an acceleration type");

  if constexpr (specfem::data_access::is_displacement<
                    CoupledFieldType>::value) {
    self_field(0) = -interface_data.face_factor *
                    interface_data.face_normal(0) * coupled_field(0);
    self_field(1) = -interface_data.face_factor *
                    interface_data.face_normal(1) * coupled_field(0);
    self_field(2) = -interface_data.face_factor *
                    interface_data.face_normal(2) * coupled_field(0);
  } else {
    self_field(0) = interface_data.face_factor * interface_data.face_normal(0) *
                    coupled_field(0);
    self_field(1) = interface_data.face_factor * interface_data.face_normal(1) *
                    coupled_field(0);
    self_field(2) = interface_data.face_factor * interface_data.face_normal(2) *
                    coupled_field(0);
  }
}

/**
 * @brief Cowling gravity traction on the solid side of a fluid-solid face.
 *
 * Adds the boundary term
 * \f[ \int_\Gamma \gamma\, (\mathbf{u} \cdot \hat{n})\, \hat{n} \cdot
 * \mathbf{w}\, d\Gamma, \f]
 * evaluated as \f$ a_i \mathrel{+}= \omega\, \gamma\, (\mathbf{u} \cdot
 * \hat{n})\, n_i \f$, to the traction from compute_coupling. It is the
 * gravity part of the fluid pressure in SPECFEM3D_GLOBE's
 * `compute_coupling_CMB_fluid` and `compute_coupling_ICB_fluid`.
 *
 * Here \f$ \mathbf{u} \f$ is the solid (self) displacement,
 * \f$ \hat{n} \f$ the unit outward normal of the solid element,
 * \f$ n \f$ that normal times the surface Jacobian (the stored face
 * normal), \f$ \omega \f$ the face factor and \f$ \gamma \f$ the signed
 * density times gravity of the face (@c gravity_factor of the Cowling
 * `specfem::point::interface_gravity`).
 *
 * Cowling gravity runs with the forward field only
 * (`specfem::assembly::dim3_impl::check_gravity_mode`), so there is no
 * adjoint variant.
 */
template <typename CoupledInterfaceType, typename SelfDisplacementType,
          typename SelfFieldType>
KOKKOS_INLINE_FUNCTION void compute_gravity_coupling(
    const std::integral_constant<
        specfem::element::dimension_tag,
        specfem::element::dimension_tag::dim3> /*dimension_dispatch*/,
    const std::integral_constant<specfem::element_connections::type,
                                 specfem::element_connections::type::
                                     weakly_conforming> /*connection_dispatch*/,
    const std::integral_constant<specfem::element_coupling::interface_tag,
                                 specfem::element_coupling::interface_tag::
                                     elastic_acoustic> /*interface_dispatch*/,
    const std::integral_constant<
        specfem::element::gravity_tag,
        specfem::element::gravity_tag::cowling> /*gravity_dispatch*/,
    const CoupledInterfaceType &interface_data,
    const SelfDisplacementType &self_displacement, SelfFieldType &self_field) {

  // face_normal carries the surface Jacobian, so normalize it for the
  // projection only.
  const auto nx = interface_data.face_normal(0);
  const auto ny = interface_data.face_normal(1);
  const auto nz = interface_data.face_normal(2);
  const auto u_dot_unit_n =
      (self_displacement(0) * nx + self_displacement(1) * ny +
       self_displacement(2) * nz) /
      Kokkos::sqrt(nx * nx + ny * ny + nz * nz);

  const auto scalar = interface_data.face_factor *
                      interface_data.gravity.gravity_factor * u_dot_unit_n;

  self_field(0) += scalar * nx;
  self_field(1) += scalar * ny;
  self_field(2) += scalar * nz;
}

/**
 * @brief Fluid pressure on the solid, interpolated to the self point.
 */
template <typename IndexType, typename CoupledInterfaceType,
          typename CoupledFieldType, typename IntersectionFieldViewType>
KOKKOS_INLINE_FUNCTION void compute_coupling(
    const std::integral_constant<
        specfem::element::dimension_tag,
        specfem::element::dimension_tag::dim3> /*dimension_dispatch*/,
    const std::integral_constant<specfem::element_connections::type,
                                 specfem::element_connections::type::
                                     nonconforming> /*connection_dispatch*/,
    const std::integral_constant<specfem::element_coupling::interface_tag,
                                 specfem::element_coupling::interface_tag::
                                     elastic_acoustic> /*interface_dispatch*/,
    const IndexType &point_index, const CoupledInterfaceType &interface_data,
    const CoupledFieldType &coupled_field,
    IntersectionFieldViewType &intersection_field) {

  static_assert(
      specfem::data_access::is_displacement<CoupledFieldType>::value ||
          specfem::data_access::is_acceleration<CoupledFieldType>::value,
      "CoupledFieldType must be a displacement or an acceleration type");

  specfem::datatype::VectorPointViewType<
      type_real, CoupledFieldType::components, CoupledFieldType::using_simd>
      self_mapped_field;

  specfem::algorithms::transfer_interpolate(point_index, interface_data,
                                            coupled_field, self_mapped_field);
  if constexpr (specfem::data_access::is_displacement<
                    CoupledFieldType>::value) {
    intersection_field(0) = -interface_data.face_factor *
                            interface_data.face_normal(0) *
                            self_mapped_field(0);
    intersection_field(1) = -interface_data.face_factor *
                            interface_data.face_normal(1) *
                            self_mapped_field(0);
    intersection_field(2) = -interface_data.face_factor *
                            interface_data.face_normal(2) *
                            self_mapped_field(0);
  } else {
    intersection_field(0) = interface_data.face_factor *
                            interface_data.face_normal(0) *
                            self_mapped_field(0);
    intersection_field(1) = interface_data.face_factor *
                            interface_data.face_normal(1) *
                            self_mapped_field(0);
    intersection_field(2) = interface_data.face_factor *
                            interface_data.face_normal(2) *
                            self_mapped_field(0);
  }
}

} // namespace specfem::medium_physics::impl
