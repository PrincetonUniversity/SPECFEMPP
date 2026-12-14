#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/data_access.hpp"
#include "specfem/element.hpp"
#include "specfem/element_connections.hpp"
#include "specfem/element_coupling.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::medium_physics::impl {

/**
 * @brief Normal solid motion into the fluid.
 *
 * Forward and backward fields (displacement): the fluid boundary term
 * \f[ \int_\Gamma w\, \hat{n} \cdot \mathbf{u}\, d\Gamma, \f]
 * evaluated as \f$ \ddot{\chi} = \omega\, \hat{n} \cdot \mathbf{u} \f$
 * (Komatitsch and Tromp 2002; Luo et al. 2013, eqs. A-4, A-5).
 *
 * Adjoint field of a kernel run (acceleration): the term
 * \f[ -\int_\Gamma w\, \hat{n} \cdot \ddot{\mathbf{u}}^\dagger\,
 * d\Gamma, \f]
 * evaluated as \f$ \ddot{\chi}^\dagger = -\omega\, \hat{n} \cdot
 * \ddot{\mathbf{u}}^\dagger \f$ (Luo, Tromp, Denel and Calandra 2013,
 * Geophysics 78(4), eq. A-22).
 *
 * Here \f$ \hat{n} \f$ is the outward normal of the fluid (self) element
 * and \f$ \omega \f$ the edge factor.
 */
template <typename CoupledInterfaceType, typename CoupledFieldType,
          typename SelfFieldType>
KOKKOS_INLINE_FUNCTION void compute_coupling(
    const std::integral_constant<
        specfem::element::dimension_tag,
        specfem::element::dimension_tag::dim2> /*dimension_dispatch*/,
    const std::integral_constant<specfem::element_connections::type,
                                 specfem::element_connections::type::
                                     weakly_conforming> /*connection_dispatch*/,
    const std::integral_constant<specfem::element_coupling::interface_tag,
                                 specfem::element_coupling::interface_tag::
                                     acoustic_elastic> /*interface_dispatch*/,
    const CoupledInterfaceType &interface_data,
    const CoupledFieldType &coupled_field, SelfFieldType &self_field) {

  static_assert(
      specfem::data_access::is_displacement<CoupledFieldType>::value ||
          specfem::data_access::is_acceleration<CoupledFieldType>::value,
      "CoupledFieldType must be a displacement or an acceleration type");
  static_assert(specfem::data_access::is_acceleration<SelfFieldType>::value,
                "SelfFieldType must be an acceleration type");

  const auto normal_motion = interface_data.edge_factor *
                             (interface_data.edge_normal(0) * coupled_field(0) +
                              interface_data.edge_normal(1) * coupled_field(1));
  if constexpr (specfem::data_access::is_acceleration<
                    CoupledFieldType>::value) {
    self_field(0) = -normal_motion;
  } else {
    self_field(0) = normal_motion;
  }
}

/**
 * @brief Normal solid motion into the fluid, transferred to the intersection
 * quadrature points.
 */
template <typename IndexType, typename TransferFunctionType,
          typename IntersectionNormalType, typename CoupledFieldType,
          typename IntersectionFieldViewType>
KOKKOS_INLINE_FUNCTION void compute_coupling(
    const std::integral_constant<
        specfem::element::dimension_tag,
        specfem::element::dimension_tag::dim2> /*dimension_dispatch*/,
    const std::integral_constant<specfem::element_connections::type,
                                 specfem::element_connections::type::
                                     nonconforming> /*connection_dispatch*/,
    const std::integral_constant<specfem::element_coupling::interface_tag,
                                 specfem::element_coupling::interface_tag::
                                     acoustic_elastic> /*interface_dispatch*/,
    const IndexType &chunk_edge_index,
    const TransferFunctionType &transfer_function,
    const IntersectionNormalType &intersection_normal,
    const CoupledFieldType &coupled_field,
    IntersectionFieldViewType &intersection_field) {

  static_assert(
      specfem::data_access::is_displacement<CoupledFieldType>::value ||
          specfem::data_access::is_acceleration<CoupledFieldType>::value,
      "CoupledFieldType must be a displacement or an acceleration type");
  static_assert(
      specfem::data_access::is_chunk_edge<IndexType>::value,
      "The index for a nonconforming compute_coupling must be a chunk_edge.");

  specfem::algorithms::transfer(
      chunk_edge_index, transfer_function, coupled_field,
      [&](const auto &index, const auto &point) {
        const int iedge = index(0);
        const int iquad = index(1);
        const auto normal_motion =
            intersection_normal(iedge, iquad, 0) * point(0) +
            intersection_normal(iedge, iquad, 1) * point(1);
        if constexpr (specfem::data_access::is_acceleration<
                          CoupledFieldType>::value) {
          intersection_field(iedge, iquad, 0) = -normal_motion;
        } else {
          intersection_field(iedge, iquad, 0) = normal_motion;
        }
      });
}

} // namespace specfem::medium_physics::impl
