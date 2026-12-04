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
 * @brief Fluid pressure on the solid, forward and backward fields.
 *
 * Traction continuity with the fluid pressure \f$ p = -\partial_t^2 \chi \f$
 * (Komatitsch and Tromp 2002; Luo et al. 2013, eqs. A-4, A-5) gives the solid
 * boundary term
 * \f[ \int_\Gamma \ddot{\chi}\, \hat{n} \cdot \mathbf{w}\, d\Gamma, \f]
 * evaluated as \f$ a_i = \omega\, \hat{n}_i\, \ddot{\chi} \f$, where
 * \f$ \hat{n} \f$ is the outward normal of the solid (self) element and
 * \f$ \omega \f$ the face factor.
 */
template <typename CoupledInterfaceType, typename CoupledFieldType,
          typename SelfFieldType,
          std::enable_if_t<
              specfem::data_access::is_acceleration<CoupledFieldType>::value,
              int> = 0>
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

  static_assert(specfem::data_access::is_acceleration<SelfFieldType>::value,
                "SelfFieldType must be an acceleration type");

  self_field(0) = interface_data.face_factor * interface_data.face_normal(0) *
                  coupled_field(0);
  self_field(1) = interface_data.face_factor * interface_data.face_normal(1) *
                  coupled_field(0);
  self_field(2) = interface_data.face_factor * interface_data.face_normal(2) *
                  coupled_field(0);
}

/**
 * @brief Adjoint fluid pressure on the solid, adjoint field of a kernel run.
 *
 * The adjoint pressure is the adjoint potential, so the adjoint traction on
 * the solid is \f$ \mathbf{T}^\dagger \cdot \hat{n} = -\chi^\dagger \hat{n} \f$
 * (Luo, Tromp, Denel and Calandra 2013, Geophysics 78(4), eq. A-23, written
 * with the solid's outward normal). This gives
 * \f[ -\int_\Gamma \chi^\dagger\, \hat{n} \cdot \mathbf{w}\, d\Gamma, \f]
 * evaluated as \f$ a_i = -\omega\, \hat{n}_i\, \chi^\dagger \f$, where
 * \f$ \hat{n} \f$ is the outward normal of the solid (self) element.
 */
template <typename CoupledInterfaceType, typename CoupledFieldType,
          typename SelfFieldType,
          std::enable_if_t<
              specfem::data_access::is_displacement<CoupledFieldType>::value,
              int> = 0>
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

  static_assert(specfem::data_access::is_acceleration<SelfFieldType>::value,
                "SelfFieldType must be an acceleration type");

  self_field(0) = -interface_data.face_factor * interface_data.face_normal(0) *
                  coupled_field(0);
  self_field(1) = -interface_data.face_factor * interface_data.face_normal(1) *
                  coupled_field(0);
  self_field(2) = -interface_data.face_factor * interface_data.face_normal(2) *
                  coupled_field(0);
}

/**
 * @brief Fluid pressure on the solid across a nonconforming face, forward and
 * backward fields.
 *
 * The term of the weakly conforming forward overload,
 * \f$ \int_\Gamma \ddot{\chi}\, \hat{n} \cdot \mathbf{w}\, d\Gamma \f$
 * (Komatitsch and Tromp 2002; Luo et al. 2013, eqs. A-4, A-5), with
 * \f$ \ddot{\chi} \f$ interpolated to the
 * self point: \f$ \omega\, \hat{n}_i\, \ddot{\chi} \f$.
 */
template <typename IndexType, typename CoupledInterfaceType,
          typename CoupledFieldType, typename IntersectionFieldViewType,
          std::enable_if_t<
              specfem::data_access::is_acceleration<CoupledFieldType>::value,
              int> = 0>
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

  specfem::datatype::VectorPointViewType<
      type_real, CoupledFieldType::components, CoupledFieldType::using_simd>
      self_mapped_field;

  specfem::algorithms::transfer_interpolate(point_index, interface_data,
                                            coupled_field, self_mapped_field);
  intersection_field(0) = interface_data.face_factor *
                          interface_data.face_normal(0) * self_mapped_field(0);
  intersection_field(1) = interface_data.face_factor *
                          interface_data.face_normal(1) * self_mapped_field(0);
  intersection_field(2) = interface_data.face_factor *
                          interface_data.face_normal(2) * self_mapped_field(0);
}

/**
 * @brief Adjoint fluid pressure on the solid across a nonconforming face,
 * adjoint field of a kernel run.
 *
 * The term of the weakly conforming adjoint overload,
 * \f$ -\int_\Gamma \chi^\dagger\, \hat{n} \cdot \mathbf{w}\, d\Gamma \f$
 * (Luo et al. 2013, eq. A-23), with \f$ \chi^\dagger \f$ interpolated to the
 * self point: \f$ -\omega\, \hat{n}_i\, \chi^\dagger \f$.
 */
template <typename IndexType, typename CoupledInterfaceType,
          typename CoupledFieldType, typename IntersectionFieldViewType,
          std::enable_if_t<
              specfem::data_access::is_displacement<CoupledFieldType>::value,
              int> = 0>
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

  specfem::datatype::VectorPointViewType<
      type_real, CoupledFieldType::components, CoupledFieldType::using_simd>
      self_mapped_field;

  specfem::algorithms::transfer_interpolate(point_index, interface_data,
                                            coupled_field, self_mapped_field);
  intersection_field(0) = -interface_data.face_factor *
                          interface_data.face_normal(0) * self_mapped_field(0);
  intersection_field(1) = -interface_data.face_factor *
                          interface_data.face_normal(1) * self_mapped_field(0);
  intersection_field(2) = -interface_data.face_factor *
                          interface_data.face_normal(2) * self_mapped_field(0);
}

} // namespace specfem::medium_physics::impl
