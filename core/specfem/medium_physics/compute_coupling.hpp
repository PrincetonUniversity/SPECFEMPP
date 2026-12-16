#pragma once

#include "specfem/chunk_edge/nonconforming_interface.hpp"
#include "specfem/data_access.hpp"
#include "specfem/data_access/accessor/chunk_edge.hpp"
#include "specfem/data_access/check_compatibility.hpp"
#include "specfem/element_connections.hpp"
#include "specfem/enums.hpp"
#include "specfem/medium/dim2/coupling_terms/acoustic_elastic.hpp"
#include "specfem/medium/dim2/coupling_terms/elastic_acoustic.hpp"
#include "specfem/medium/dim3/coupling_terms/acoustic_elastic.hpp"
#include "specfem/medium/dim3/coupling_terms/elastic_acoustic.hpp"
#include "specfem/point/conforming_interface.hpp"
#include <Kokkos_Core.hpp>
#include <type_traits>

namespace specfem::medium_physics {

/**
 * @brief Computes coupling terms between different physical media
 *
 * Handles coupling interactions at interfaces between acoustic and elastic
 * media in spectral element simulations. Uses compile-time dispatch and
 * type validation to ensure consistent medium types. The kind of
 * @p coupled_field selects the forward or the adjoint coupling term (see
 * `specfem::element_coupling::attributes::coupled_data_class`).
 *
 * @tparam CoupledInterfaceType Interface data type (coupled interface)
 * @tparam CoupledFieldType Field type from coupled medium
 * @tparam SelfFieldType Field type from self medium (modified)
 *
 * @param interface_data Interface geometric data (factor, normal)
 * @param coupled_field Field data from coupled medium
 * @param self_field Field data from self medium (output)
 *
 * @code{.cpp}
 * specfem::medium_physics::compute_coupling(interface, coupled_field,
 * self_field);
 * @endcode
 */
template <
    typename CoupledInterfaceType, typename CoupledFieldType,
    typename SelfFieldType,
    std::enable_if_t<CoupledInterfaceType::connection_tag ==
                         specfem::element_connections::type::weakly_conforming,
                     int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_coupling(const CoupledInterfaceType &interface_data,
                 const CoupledFieldType &coupled_field,
                 SelfFieldType &self_field) {

  static_assert(specfem::data_access::is_conforming_interface<
                    CoupledInterfaceType>::value,
                "interface_data is not a conforming interface type");
  constexpr auto dimension_tag = CoupledInterfaceType::dimension_tag;
  constexpr auto interface_tag = CoupledInterfaceType::interface_tag;
  constexpr auto connection_tag = CoupledInterfaceType::connection_tag;

  static_assert(specfem::data_access::is_point<CoupledFieldType>::value &&
                    specfem::data_access::is_field<CoupledFieldType>::value,
                "coupled_field is not a point field type");

  static_assert(specfem::data_access::is_field<SelfFieldType>::value,
                "self_field is not a field type");

  constexpr auto self_medium_tag = SelfFieldType::medium_tag;
  static_assert(
      specfem::element_coupling::attributes<dimension_tag,
                                            interface_tag>::self_medium() ==
          self_medium_tag,
      "Inconsistent self medium tag between interface and self field");

  constexpr auto coupled_medium_tag = CoupledFieldType::medium_tag;

  static_assert(
      specfem::element_coupling::attributes<dimension_tag,
                                            interface_tag>::coupled_medium() ==
          coupled_medium_tag,
      "Inconsistent coupled medium tag between interface and coupled field");

  using dimension_dispatch =
      std::integral_constant<specfem::element::dimension_tag, dimension_tag>;
  using connection_dispatch =
      std::integral_constant<specfem::element_connections::type,
                             connection_tag>;
  using interface_dispatch =
      std::integral_constant<specfem::element_coupling::interface_tag,
                             interface_tag>;

  impl::compute_coupling(dimension_dispatch(), connection_dispatch(),
                         interface_dispatch(), interface_data, coupled_field,
                         self_field);
}

/**
 * @brief Adds the boundary-gravity traction on a weakly conforming interface.
 *
 * The term is selected by the gravity data of the interface point
 * (`specfem::point::interface_gravity`): the 3D elastic-acoustic point with
 * Cowling gravity adds
 * \f$ f\, \gamma\, (\mathbf{u} \cdot \hat{\mathbf{n}})\, \mathbf{n} \f$
 * with \f$ \gamma \f$ its @c gravity_factor. For points without gravity
 * data this is a no-op. Call after compute_coupling.
 *
 * @tparam CoupledInterfaceType Interface data type (coupled interface)
 * @tparam SelfDisplacementType Displacement type from self medium
 * @tparam SelfFieldType Field type from self medium (modified)
 *
 * @param interface_data Interface geometry and gravity data
 * @param self_displacement Self-medium displacement at the interface point
 * @param self_field Traction from compute_coupling (output)
 *
 * @code{.cpp}
 * specfem::medium_physics::compute_coupling(interface, coupled_field,
 *                                           self_field);
 * specfem::medium_physics::compute_gravity_coupling(
 *     interface, self_displacement, self_field);
 * @endcode
 */
template <
    typename CoupledInterfaceType, typename SelfDisplacementType,
    typename SelfFieldType,
    std::enable_if_t<CoupledInterfaceType::connection_tag ==
                         specfem::element_connections::type::weakly_conforming,
                     int> = 0>
KOKKOS_INLINE_FUNCTION void
compute_gravity_coupling(const CoupledInterfaceType &interface_data,
                         const SelfDisplacementType &self_displacement,
                         SelfFieldType &self_field) {

  static_assert(specfem::data_access::is_conforming_interface<
                    CoupledInterfaceType>::value,
                "interface_data is not a conforming interface type");
  constexpr auto dimension_tag = CoupledInterfaceType::dimension_tag;
  constexpr auto interface_tag = CoupledInterfaceType::interface_tag;
  constexpr auto connection_tag = CoupledInterfaceType::connection_tag;
  constexpr auto gravity_tag = CoupledInterfaceType::gravity_tag;

  static_assert(
      specfem::data_access::is_displacement<SelfDisplacementType>::value &&
          specfem::data_access::is_acceleration<SelfFieldType>::value,
      "self_displacement and self_field must be displacement and "
      "acceleration types");

  constexpr auto self_medium_tag = SelfFieldType::medium_tag;
  static_assert(
      specfem::element_coupling::attributes<dimension_tag,
                                            interface_tag>::self_medium() ==
              self_medium_tag &&
          SelfDisplacementType::medium_tag == self_medium_tag,
      "Inconsistent self medium tag between interface and self fields");

  if constexpr (specfem::point::interface_gravity<dimension_tag, interface_tag,
                                                  gravity_tag>::is_enabled) {
    using dimension_dispatch =
        std::integral_constant<specfem::element::dimension_tag, dimension_tag>;
    using connection_dispatch =
        std::integral_constant<specfem::element_connections::type,
                               connection_tag>;
    using interface_dispatch =
        std::integral_constant<specfem::element_coupling::interface_tag,
                               interface_tag>;
    using gravity_dispatch =
        std::integral_constant<specfem::element::gravity_tag, gravity_tag>;

    impl::compute_gravity_coupling(
        dimension_dispatch(), connection_dispatch(), interface_dispatch(),
        gravity_dispatch(), interface_data, self_displacement, self_field);
  }
}

namespace impl {

template <typename DimensionDispatch, typename ConnectionDispatch,
          typename InterfaceDispatch, typename IndexType,
          typename InterfaceDataType, typename CoupledFieldType,
          typename SelfFieldType, std::size_t... Is>
KOKKOS_INLINE_FUNCTION void compute_coupling_expand(
    DimensionDispatch dimension, ConnectionDispatch connection,
    InterfaceDispatch interface,
    const std::integer_sequence<std::size_t, Is...> /*unused*/,
    const IndexType &index, const InterfaceDataType &interface_data,
    const CoupledFieldType &coupled_field, SelfFieldType &self_field) {

  compute_coupling(dimension, connection, interface, index,
                   static_cast<const std::tuple_element_t<
                       Is, typename InterfaceDataType::packed_accessors> &>(
                       interface_data)...,
                   coupled_field, self_field);
}

} // namespace impl

/**
 * @brief Computes coupling terms between different physical media
 *
 * Handles coupling interactions at interfaces between acoustic and elastic
 * media in spectral element simulations. Uses compile-time dispatch and
 * type validation to ensure consistent medium types. The kind of
 * @p coupled_field selects the forward or the adjoint coupling term (see
 * `specfem::element_coupling::attributes::coupled_data_class`).
 *
 * @tparam CoupledInterfaceType Interface data type (coupled interface)
 * @tparam CoupledFieldType Field type from coupled medium
 * @tparam SelfFieldType Field type from self medium (modified)
 *
 * @param interface_data Interface geometric data (factor, normal)
 * @param coupled_field Field data from coupled medium
 * @param self_field Field data from self medium (output)
 *
 * @code{.cpp}
 * specfem::medium_physics::compute_coupling(interface, coupled_field,
 * self_field);
 * @endcode
 */
template <
    typename IndexType, typename InterfaceDataType, typename CoupledFieldType,
    typename SelfFieldType,
    std::enable_if_t<InterfaceDataType::connection_tag ==
                         specfem::element_connections::type::nonconforming,
                     int> = 0>
KOKKOS_INLINE_FUNCTION void compute_coupling(
    const IndexType &index, const InterfaceDataType &interface_data,
    const CoupledFieldType &coupled_field, SelfFieldType &self_field) {

  static_assert(specfem::data_access::is_nonconforming_interface<
                    InterfaceDataType>::value,
                "interface_data is not a nonconforming coupled interface type");
  constexpr auto dimension_tag = InterfaceDataType::dimension_tag;
  constexpr auto interface_tag = InterfaceDataType::interface_tag;
  constexpr auto connection_tag = InterfaceDataType::connection_tag;

  if constexpr (specfem::data_access::is_point<IndexType>::value) {
    static_assert(
        specfem::data_access::is_point<SelfFieldType>::value,
        "The index is given as a point index (assuming transfer function is "
        "coupled chunk -> self-point). In this case, `self_field` must have "
        "pointwise type!");
  } else {
    static_assert(
        specfem::data_access::is_codim1_chunk<IndexType>::value,
        "Since the index is not a point index, we assume the transfer function "
        "should be coupled chunk -> self chunk. The index must be chunk_edge "
        "(2d) or chunk_face (3d), but is not!");
    static_assert(
        specfem::data_access::is_codim1_chunk<SelfFieldType>::value,
        "Since the index is not a point index, we assume the transfer function "
        "should be coupled chunk -> self chunk. `self_field` must be "
        "chunk_edge (2d) or chunk_face (3d), but is not!");
  }
  static_assert(
      specfem::data_access::is_codim1_chunk<CoupledFieldType>::value,
      "coupled_field is not a chunk_edge (2d) or chunk_face (3d) accessor");

  static_assert(specfem::data_access::is_field<CoupledFieldType>::value,
                "coupled_field is not a field type");
  constexpr auto coupled_medium_tag = CoupledFieldType::medium_tag;

  static_assert(
      specfem::element_coupling::attributes<dimension_tag,
                                            interface_tag>::coupled_medium() ==
          coupled_medium_tag,
      "Inconsistent coupled medium tag between interface and coupled field");

  using dimension_dispatch =
      std::integral_constant<specfem::element::dimension_tag, dimension_tag>;
  using connection_dispatch =
      std::integral_constant<specfem::element_connections::type,
                             connection_tag>;
  using interface_dispatch =
      std::integral_constant<specfem::element_coupling::interface_tag,
                             interface_tag>;

  if constexpr (specfem::data_access::is_packed_accessor<
                    InterfaceDataType>::value) {
    /* after the addition of `flux_scheme_tag` to the accessor template
     * parameters, accessor packs are no longer needed. However, since the 2d
     * implementation was made prior to that, this will stay in until the
     * `AccessorPack`s are fully deprecated.
     *
     */
    impl::compute_coupling_expand(
        dimension_dispatch(), connection_dispatch(), interface_dispatch(),
        std::make_integer_sequence<std::size_t,
                                   InterfaceDataType::n_accessors>{},
        index, interface_data, coupled_field, self_field);
  } else {
    impl::compute_coupling(dimension_dispatch(), connection_dispatch(),
                           interface_dispatch(), index, interface_data,
                           coupled_field, self_field);
  }
}

} // namespace specfem::medium_physics
