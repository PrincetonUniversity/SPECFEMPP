#pragma once

#include "specfem/data_access/data_class.hpp"
#include "specfem/element.hpp"
#include "specfem/point/acceleration.hpp"
#include "specfem/point/displacement.hpp"
#include "specfem/simulation.hpp"
#include "specfem/tags.hpp"
#include <type_traits>

namespace specfem::element_coupling {
/**
 * @brief Compile-time interface field type determination.
 *
 * @tparam DimensionTag Spatial dimension (2D or 3D)
 * @tparam InterfaceTag Interface coupling type
 *
 * The coupled field depends on the wavefield: the adjoint field reads the
 * acoustic potential and the elastic acceleration instead of the forward
 * fields (see `specfem/medium/dim2/coupling_terms/` and
 * `specfem/medium/dim3/coupling_terms/`).
 *
 * @code
 * using attrs = attributes<dim2, interface_tag::elastic_acoustic>;
 * static_assert(attrs::self_medium() == medium_tag::elastic_psv);
 * @endcode
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag>
class attributes;

/**
 * @brief Elastic→acoustic coupling attributes.
 *
 * Self: elastic (vector acceleration). Coupled: acoustic, the second
 * derivative of the potential for the forward and backward fields and the
 * potential itself for the adjoint field.
 */
template <specfem::element::dimension_tag DimensionTag>
class attributes<DimensionTag,
                 specfem::element_coupling::interface_tag::elastic_acoustic> {
public:
  /**
   * @brief Self medium (receives coupling).
   * @return elastic_psv medium tag
   */
  static constexpr specfem::element::medium_tag self_medium() {
    if constexpr (DimensionTag == specfem::element::dimension_tag::dim2) {
      return specfem::element::medium_tag::elastic_psv;
    } else {
      return specfem::element::medium_tag::elastic;
    }
  }

  /**
   * @brief Coupled medium (provides coupling).
   * @return acoustic medium tag
   */
  static constexpr specfem::element::medium_tag coupled_medium() {
    return specfem::element::medium_tag::acoustic;
  }

  /**
   * @brief Whether the self side receives a boundary-gravity traction.
   *
   * True in 3D, where the solid side of the CMB and ICB carries the Cowling
   * term. Kernels and containers use it to compile the term out elsewhere.
   */
  static constexpr bool has_gravity_term =
      DimensionTag == specfem::element::dimension_tag::dim3;

  /**
   * @brief Self field type for connection types.
   * @tparam ConnectionTag Connection type (weakly_conforming, etc.)
   */
  template <specfem::element_connections::type ConnectionTag,
            specfem::element::dimension_tag D = DimensionTag,
            typename Enable = void>
  struct self_field {
    using type = void; ///< unsupported connection type
  };

  template <specfem::element_connections::type ConnectionTag>
  struct self_field<
      ConnectionTag, specfem::element::dimension_tag::dim2,
      std::enable_if_t<ConnectionTag ==
                       specfem::element_connections::type::weakly_conforming>> {
    using type = specfem::point::acceleration<
        specfem::tags::Tags<specfem::element::dimension_tag::dim2,
                            specfem::element::medium_tag::elastic_psv,
                            false>>; ///< vector acceleration
  };

  template <specfem::element_connections::type ConnectionTag>
  struct self_field<
      ConnectionTag, specfem::element::dimension_tag::dim3,
      std::enable_if_t<ConnectionTag ==
                       specfem::element_connections::type::weakly_conforming>> {
    using type = specfem::point::acceleration<
        specfem::tags::Tags<specfem::element::dimension_tag::dim3,
                            specfem::element::medium_tag::elastic,
                            false>>; ///< vector acceleration
  };

  /**
   * @brief Kind of the coupled field read for @p wavefield.
   *
   * The adjoint field reads the displacement, the others the
   * acceleration (see the class documentation).
   */
  static constexpr specfem::data_access::DataClassType
  coupled_data_class(const specfem::simulation::field_type wavefield) {
    return wavefield == specfem::simulation::field_type::adjoint
               ? specfem::data_access::DataClassType::displacement
               : specfem::data_access::DataClassType::acceleration;
  }

  /**
   * @brief Coupled field type for connection types.
   * @tparam ConnectionTag Connection type (weakly_conforming, etc.)
   * @tparam WavefieldTag Wavefield whose coupling terms are computed
   */
  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag,
            typename Enable = void>
  struct coupled_field {
    using type = void; ///< unsupported connection type
  };

  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag>
  struct coupled_field<
      ConnectionTag, WavefieldTag,
      std::enable_if_t<ConnectionTag ==
                       specfem::element_connections::type::weakly_conforming>> {
    using CoupledTags =
        specfem::tags::Tags<DimensionTag, coupled_medium(), false>;
    using type = std::conditional_t<
        coupled_data_class(WavefieldTag) ==
            specfem::data_access::DataClassType::displacement,
        specfem::point::displacement<CoupledTags>,
        specfem::point::acceleration<CoupledTags>>;
  };

  /// Type alias for self field
  template <specfem::element_connections::type ConnectionTag>
  using self_field_t = typename self_field<ConnectionTag>::type;

  /// Type alias for coupled field
  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag>
  using coupled_field_t =
      typename coupled_field<ConnectionTag, WavefieldTag>::type;
};

/**
 * @brief Acoustic→elastic coupling attributes.
 *
 * Self: acoustic (scalar acceleration). Coupled: elastic, the displacement for
 * the forward and backward fields and the acceleration for the adjoint field.
 */
template <specfem::element::dimension_tag DimensionTag>
class attributes<DimensionTag,
                 specfem::element_coupling::interface_tag::acoustic_elastic> {
public:
  /**
   * @brief Self medium (receives coupling).
   * @return acoustic medium tag
   */
  static constexpr specfem::element::medium_tag self_medium() {
    return specfem::element::medium_tag::acoustic;
  }

  /**
   * @brief Coupled medium (provides coupling).
   * @return elastic_psv medium tag
   */
  static constexpr specfem::element::medium_tag coupled_medium() {
    if constexpr (DimensionTag == specfem::element::dimension_tag::dim2) {
      return specfem::element::medium_tag::elastic_psv;
    } else {
      return specfem::element::medium_tag::elastic;
    }
  }

  /// @brief Whether the self side receives a boundary-gravity traction.
  static constexpr bool has_gravity_term = false;

  /**
   * @brief Self field type for connection types.
   * @tparam ConnectionTag Connection type (weakly_conforming, etc.)
   */
  template <specfem::element_connections::type ConnectionTag,
            specfem::element::dimension_tag D = DimensionTag,
            typename Enable = void>
  struct self_field {
    using type = void; ///< unsupported connection type
  };

  template <specfem::element_connections::type ConnectionTag>
  struct self_field<
      ConnectionTag, DimensionTag,
      std::enable_if_t<ConnectionTag ==
                       specfem::element_connections::type::weakly_conforming>> {
    using type = specfem::point::acceleration<specfem::tags::Tags<
        DimensionTag, specfem::element::medium_tag::acoustic,
        false>>; ///< scalar acceleration
  };

  /**
   * @brief Kind of the coupled field read for @p wavefield.
   *
   * The adjoint field reads the acceleration, the others the
   * displacement (see the class documentation).
   */
  static constexpr specfem::data_access::DataClassType
  coupled_data_class(const specfem::simulation::field_type wavefield) {
    return wavefield == specfem::simulation::field_type::adjoint
               ? specfem::data_access::DataClassType::acceleration
               : specfem::data_access::DataClassType::displacement;
  }

  /**
   * @brief Coupled field type for connection types.
   * @tparam ConnectionTag Connection type (weakly_conforming, etc.)
   * @tparam WavefieldTag Wavefield whose coupling terms are computed
   */
  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag,
            typename Enable = void>
  struct coupled_field {
    using type = void; ///< unsupported connection type
  };

  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag>
  struct coupled_field<
      ConnectionTag, WavefieldTag,
      std::enable_if_t<ConnectionTag ==
                       specfem::element_connections::type::weakly_conforming>> {
    using CoupledTags =
        specfem::tags::Tags<DimensionTag, coupled_medium(), false>;
    using type = std::conditional_t<
        coupled_data_class(WavefieldTag) ==
            specfem::data_access::DataClassType::displacement,
        specfem::point::displacement<CoupledTags>,
        specfem::point::acceleration<CoupledTags>>;
  };

  /// Type alias for self field
  template <specfem::element_connections::type ConnectionTag>
  using self_field_t = typename self_field<ConnectionTag>::type;

  /// Type alias for coupled field
  template <specfem::element_connections::type ConnectionTag,
            specfem::simulation::field_type WavefieldTag>
  using coupled_field_t =
      typename coupled_field<ConnectionTag, WavefieldTag>::type;
};

} // namespace specfem::element_coupling
