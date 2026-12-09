#pragma once

#include "specfem/algorithms.hpp"
#include "specfem/data_access.hpp"
#include "specfem/data_access/check_compatibility.hpp"
#include "specfem/enums.hpp"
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
    self_field(0) = -interface_data.edge_factor *
                    interface_data.edge_normal(0) * coupled_field(0);
    self_field(1) = -interface_data.edge_factor *
                    interface_data.edge_normal(1) * coupled_field(0);
  } else {
    self_field(0) = interface_data.edge_factor * interface_data.edge_normal(0) *
                    coupled_field(0);
    self_field(1) = interface_data.edge_factor * interface_data.edge_normal(1) *
                    coupled_field(0);
  }
}

/**
 * @brief Fluid pressure on the solid, transferred to the intersection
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
                                     elastic_acoustic> /*interface_dispatch*/,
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
        if constexpr (specfem::data_access::is_displacement<
                          CoupledFieldType>::value) {
          intersection_field(iedge, iquad, 0) =
              -intersection_normal(iedge, iquad, 0) * point(0);
          intersection_field(iedge, iquad, 1) =
              -intersection_normal(iedge, iquad, 1) * point(0);
        } else {
          intersection_field(iedge, iquad, 0) =
              intersection_normal(iedge, iquad, 0) * point(0);
          intersection_field(iedge, iquad, 1) =
              intersection_normal(iedge, iquad, 1) * point(0);
        }
      });
}

} // namespace specfem::medium_physics::impl
