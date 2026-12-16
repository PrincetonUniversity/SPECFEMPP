#pragma once

#include "specfem/assembly/element_types.hpp"
#include "specfem/assembly/impl/domain_accessor.hpp"
#include "specfem/datatype/element_index_range.hpp"
#include "specfem/enums.hpp"
#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/medium_container/domain_gravity.hpp"
#include "specfem/mesh_entity.hpp"
#include "specfem/setup.hpp"
#include "specfem/tag_dispatch.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::globe {
class ModelEvaluator;
class PlanetConstants;
} // namespace specfem::globe

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;
template <specfem::element::dimension_tag DimensionTag> struct mesh;

namespace gravity_impl {

struct RadialProfile;

/**
 * @brief Element-wise gravity values for the elements of one
 * (medium, gravity) combination.
 *
 * Adds the element range to the stored values, so a compute-domain element
 * index maps to the container-local index
 * `ispec - element_range.begin_index()`. Point values are read and written
 * through the shared `DomainAccessor` interface, like material properties.
 *
 * @tparam DimensionTag Spatial dimension.
 * @tparam MediumTag Medium owning the elements.
 * @tparam GravityTag Gravity approximation.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::gravity_tag GravityTag>
struct DomainGravity
    : public specfem::medium_container::gravity::data_container<
          DimensionTag, MediumTag, GravityTag>,
      public specfem::assembly::impl::DomainAccessor<
          DimensionTag, DomainGravity<DimensionTag, MediumTag, GravityTag>> {
  /// @brief Stored values.
  using base_type =
      specfem::medium_container::gravity::data_container<DimensionTag,
                                                         MediumTag, GravityTag>;

  /// @brief Compute-domain element range covered by this container.
  specfem::datatype::ElementIndexRange element_range;

  /// @brief Empty container.
  DomainGravity() = default;

  /**
   * @brief Fill the gravity values of a range of elements.
   *
   * Checks the preconditions of the combination on the reference profile,
   * then evaluates its stored values at the Cartesian position of every GLL
   * point and copies them to the device. The checks run for an empty range
   * too, so every MPI rank reaches the same verdict.
   *
   * @param elements Contiguous compute-domain element range.
   * @param mesh Assembly mesh with its host Cartesian GLL coordinates.
   * @param profile Radial tables of the reference model.
   * @throws std::runtime_error if the profile violates a precondition of
   * the combination.
   */
  DomainGravity(const specfem::datatype::ElementIndexRange &elements,
                const specfem::assembly::mesh<DimensionTag> &mesh,
                const RadialProfile &profile);
};

} // namespace gravity_impl

/**
 * @brief Globe gravity data of a 3D assembly.
 *
 * Holds one element-wise container per (medium, gravity) combination that
 * carries gravity terms, covering the elements with that gravity tag in
 * `element_types`, and the reference-model scalars of the core boundaries.
 * Containers are empty when no element carries the tag.
 */
template <> struct Gravity<specfem::element::dimension_tag::dim3> {
  static constexpr auto dimension = specfem::element::dimension_tag::dim3;

  /// @brief (medium, gravity) combinations with stored gravity data.
  static constexpr auto combinations = DIMENSION_SET(dim3) *
                                       MEDIUM_SET(elastic, acoustic) *
                                       GRAVITY_SET(cowling);

  /// @brief Container type of a combination.
  template <typename TagsType>
  using ContainerType =
      gravity_impl::DomainGravity<TagsType::dimension_tag, TagsType::medium_tag,
                                  TagsType::gravity_tag>;

  Gravity() = default;

  /**
   * @brief Prepare gravity from the final Cartesian positions of the GLL
   * points.
   *
   * Fills the containers of the elements tagged with gravity in
   * @p element_types.
   *
   * @param evaluator Configured reference model oracle.
   * @param planet Validated SI planet constants.
   * @param ellipticity Whether to undo ellipticity for the table lookup.
   * @param mesh Assembly mesh with its host Cartesian GLL coordinates.
   * @param element_types Compute-order element tags.
   */
  Gravity(const specfem::globe::ModelEvaluator &evaluator,
          const specfem::globe::PlanetConstants &planet, bool ellipticity,
          const specfem::assembly::mesh<dimension> &mesh,
          const specfem::assembly::element_types<dimension> &element_types);

  /**
   * @brief Container of a (medium, gravity) combination.
   * @tparam MediumTag Medium to query.
   * @tparam GravityTag Gravity approximation to query.
   * @return Element-wise gravity values of the combination.
   */
  template <specfem::element::medium_tag MediumTag,
            specfem::element::gravity_tag GravityTag>
  KOKKOS_INLINE_FUNCTION constexpr const auto &get_container() const {
    return containers
        .template get<specfem::tags::Tags<dimension, MediumTag, GravityTag>>();
  }

  /**
   * @brief Cowling boundary factor on the solid side of a core boundary.
   *
   * Multiplies \f$ (\mathbf{u} \cdot \hat{\mathbf{n}})\, \hat{\mathbf{n}} \f$
   * in the solid traction, with \f$ \hat{\mathbf{n}} \f$ the outward normal
   * of the solid element, following SPECFEM3D_GLOBE:
   * \f$ \rho_{top}\,(-g_{CMB}) \f$ for the crust-mantle side of the CMB and
   * \f$ -\rho_{bottom}\,(-g_{ICB}) \f$ for the inner-core side of the ICB.
   *
   * @param solid_region Region of the solid element on the boundary.
   * @return Signed outer-core density times gravity at that boundary.
   * @throws std::runtime_error if @p solid_region is not a solid region.
   */
  type_real
  solid_boundary_factor(const specfem::element::region_tag solid_region) const;

  /// @brief Element-wise gravity values per (medium, gravity) combination.
  specfem::tag_dispatch::TypedStorage<ContainerType, decltype(combinations)>
      containers;

  /// @brief Signed inward gravity at the CMB, m/s^2 (negative).
  type_real minus_g_cmb = 0;
  /// @brief Signed inward gravity at the ICB, m/s^2 (negative).
  type_real minus_g_icb = 0;
  /// @brief Reference outer-core density at the CMB, kg/m^3.
  type_real rho_top_oc = 0;
  /// @brief Reference outer-core density at the ICB, kg/m^3.
  type_real rho_bottom_oc = 0;
};

} // namespace specfem::assembly
