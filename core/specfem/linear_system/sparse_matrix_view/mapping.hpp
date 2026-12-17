#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/datatype/element_index_range.hpp"
#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/experimental/layout/layout.hpp"
#include "specfem/linear_system/sparse_matrix_view/dof_set.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace specfem {
namespace linear_system {

/// How the degrees of freedom of one medium are numbered.
enum class DofOrdering {
  by_point,    ///< components of a point are adjacent: point * ncomp + comp
  by_component ///< one block per component: comp * npoints + point
};

} // namespace linear_system

namespace linear_system_impl {

/**
 * @brief Dense `(point, component)` layout whose offsets are the dof ids.
 *
 * @tparam Ordering `by_point` is layout right, `by_component` layout left
 * @tparam NumberOfComponents Number of field components per point
 * @param number_of_points Number of mesh points
 * @return Layout with `offset(make_tuple(point, component))` the dof id
 */
template <specfem::linear_system::DofOrdering Ordering, int NumberOfComponents>
[[nodiscard]] constexpr auto dof_layout(const std::size_t number_of_points) {
  const auto shape = specfem::experimental::layout::make_tuple(
      number_of_points, specfem::experimental::layout::c<NumberOfComponents>);
  if constexpr (Ordering == specfem::linear_system::DofOrdering::by_point) {
    return specfem::experimental::layout::layout_right(shape);
  } else {
    return specfem::experimental::layout::layout_left(shape);
  }
}

} // namespace linear_system_impl

namespace linear_system {

/**
 * @brief Maps a SPECFEM++ mesh point of one medium to a solver degree of
 * freedom.
 *
 * Answers "given `(ispec, iz, iy, ix, icomp)`, which global dof is that?", and
 * carries the connectivity a sparse matrix over those dofs is built from: the
 * element range of the medium, the dof sets its selector overloads name (see
 * @ref DofSet), and the mesh points an absorbing boundary acts at
 * (@ref is_damping_point).
 *
 * The global dof id is an offset of a dense `(point, component)` hierarchical
 * layout, chosen at compile time by @ref DofOrdering: `by_point`, the default,
 * is layout right and keeps the components of a mesh point adjacent;
 * `by_component` is layout left, the order in which a field is stored.
 * One instance describes one medium. Names no linear-algebra library type;
 * the maps and sparsity graphs built from it live in @ref FEAssembly.
 *
 * @tparam DimensionTag Spatial dimension; must be `dim3`
 * @tparam MediumTag Medium whose degrees of freedom are numbered
 * @tparam GlobalOrdinal Integer type of the global dof ids (see
 *                       specfem::linear_system::FEMapping for the Tpetra
 *                       binding)
 * @tparam Ordering How the degrees of freedom are numbered
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag, typename GlobalOrdinal,
          DofOrdering Ordering = DofOrdering::by_point>
  requires(DimensionTag == specfem::element::dimension_tag::dim3)
class Mapping {
public:
  /// Integer type of the global dof ids
  using global_ordinal_type = GlobalOrdinal;

  /// Assembly this mapping is built from
  using AssemblyType = specfem::assembly::assembly<DimensionTag>;

  constexpr static auto dimension_tag = DimensionTag;
  constexpr static auto medium_tag = MediumTag;

  /// How the degrees of freedom are numbered
  constexpr static auto ordering = Ordering;

  /// Field components per mesh point of the medium (3 for 3D elastic)
  constexpr static int ncomponents =
      specfem::element::attributes<DimensionTag, MediumTag>::components;

  /// Half-open index range of the medium's elements; `View`-compatible
  using element_range_type = specfem::datatype::ElementIndexRange;

  /**
   * @brief Number the degrees of freedom of one medium of an assembled
   * simulation.
   *
   * The assembly is not retained; everything needed is copied or view-shared
   * at construction.
   *
   * @param assembly Assembly with constructed fields
   */
  explicit Mapping(const AssemblyType &assembly)
      : elements_(assembly.element_types.get_elements_on_host(medium_tag)),
        ngllz_(assembly.element_types.element_grid.ngllz),
        nglly_(assembly.element_types.element_grid.nglly),
        ngllx_(assembly.element_types.element_grid.ngllx),
        nglob_(forward_field(assembly).template get_nglob<medium_tag>()),
        dof_base_(
            forward_field(assembly)
                .dof_ranges
                .template get<specfem::tags::Tags<DimensionTag, MediumTag>>()
                .begin_index()),
        mapping_(forward_field(assembly).h_index_mapping),
        dof_layout_(
            specfem::linear_system_impl::dof_layout<Ordering, ncomponents>(
                static_cast<std::size_t>(nglob_))),
        damping_mask_(build_damping_mask(assembly)) {}

  /**
   * @brief Global dof id of component `icomp` at mesh point `iglob`.
   *
   * @param iglob Per-medium global point index in `[0, nglob())`
   * @param icomp Field component in `[0, ncomp())`
   * @return Global dof id in `[0, num_global_dofs())`
   */
  inline global_ordinal_type operator()(const int iglob,
                                        const int icomp) const {
    return static_cast<global_ordinal_type>(dof_layout_.offset(
        specfem::experimental::layout::make_tuple(iglob, icomp)));
  }

  /**
   * @brief Global dof id of component `icomp` at a GLL point of an element.
   *
   * @param ispec Element index
   * @param iz Quadrature index in z
   * @param iy Quadrature index in y
   * @param ix Quadrature index in x
   * @param icomp Field component in `[0, ncomp())`
   * @return Global dof id in `[0, num_global_dofs())`
   */
  inline global_ordinal_type operator()(const int ispec, const int iz,
                                        const int iy, const int ix,
                                        const int icomp) const {
    return (*this)(iglob(ispec, iz, iy, ix), icomp);
  }

  /**
   * @brief Name a *set* of dofs by GLL coordinate.
   *
   * The five-slot selector form of @ref operator(): each slot is an
   * @ref IndexSelector and the result is a lazily-expanded @ref DofSet.
   * `Kokkos::ALL` in the element slot means every element *of this medium*.
   *
   * @code
   * // the 375 dofs of one element, in local_dof_index order
   * mapping(ispec, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
   * // the dofs of a batch of elements, element-major
   * mapping(batch, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
   * @endcode
   *
   * @tparam ISpec Element slot selector
   * @tparam IZ Quadrature-z slot selector
   * @tparam IY Quadrature-y slot selector
   * @tparam IX Quadrature-x slot selector
   * @tparam IComp Component slot selector
   * @param ispec Element(s)
   * @param iz Quadrature index/indices in z
   * @param iy Quadrature index/indices in y
   * @param ix Quadrature index/indices in x
   * @param icomp Field component(s)
   * @return Dof set; borrows this mapping and must not outlive it
   */
  template <typename ISpec, typename IZ, typename IY, typename IX,
            typename IComp>
    requires(IndexSelector<ISpec> && IndexSelector<IZ> && IndexSelector<IY> &&
             IndexSelector<IX> && IndexSelector<IComp> &&
             !(std::integral<ISpec> && std::integral<IZ> && std::integral<IY> &&
               std::integral<IX> && std::integral<IComp>))
  auto operator()(ISpec ispec, IZ iz, IY iy, IX ix, IComp icomp) const {
    auto elements = normalize_element_selector(ispec);
    return DofSet<Mapping, decltype(elements), IZ, IY, IX, IComp>(
        *this, elements, iz, iy, ix, icomp);
  }

  /**
   * @brief Name a *set* of dofs by mesh point.
   *
   * The two-slot selector form of @ref operator(). `Kokkos::ALL` in the point
   * slot means every point of the medium, `[0, nglob())`.
   *
   * @code
   * // the ncomp dofs at one mesh point -- a damping block's rows
   * mapping(iglob, Kokkos::ALL);
   * @endcode
   *
   * @tparam IGlob Point slot selector
   * @tparam IComp Component slot selector
   * @param iglob Mesh point(s)
   * @param icomp Field component(s)
   * @return Dof set; borrows this mapping and must not outlive it
   */
  template <typename IGlob, typename IComp>
    requires(IndexSelector<IGlob> && IndexSelector<IComp> &&
             !(std::integral<IGlob> && std::integral<IComp>))
  auto operator()(IGlob iglob, IComp icomp) const {
    return DofSet<Mapping, IGlob, IComp>(*this, iglob, icomp);
  }

  /**
   * @brief Whether an absorbing boundary traction acts at a mesh point.
   *
   * True where any GLL point mapping to `iglob` carries
   * specfem::element::boundary_tag::stacey or
   * specfem::element::boundary_tag::composite_stacey_dirichlet.
   *
   * @param iglob Per-medium global point index in `[0, nglob())`
   * @return `true` if the point contributes a damping block
   */
  inline bool is_damping_point(const int iglob) const {
    return damping_mask_[iglob];
  }

  /// Number of unique global mesh points of the medium
  inline int nglob() const { return nglob_; }

  /// Number of field components per mesh point
  inline int ncomp() const { return ncomponents; }

  /// Number of elements of the medium
  inline int nelements() const { return elements_.size(); }

  /// Half-open index range of the medium's elements
  inline const element_range_type &elements() const { return elements_; }

  /// Number of quadrature points in z
  inline int ngllz() const { return ngllz_; }

  /// Number of quadrature points in y
  inline int nglly() const { return nglly_; }

  /// Number of quadrature points in x
  inline int ngllx() const { return ngllx_; }

  /// Total number of degrees of freedom: `ncomp * nglob`
  inline global_ordinal_type num_global_dofs() const {
    return static_cast<global_ordinal_type>(dof_layout_.envelope_size());
  }

private:
  /// `(ispec, iz, iy, ix)` to global point index, on the host; the host
  /// mirror of the simulation field's `index_mapping`
  using index_view_type =
      Kokkos::View<int ****, Kokkos::LayoutLeft,
                   Kokkos::DefaultExecutionSpace>::host_mirror_type;

  /// Forward simulation field of `assembly`
  static const auto &forward_field(const AssemblyType &assembly) {
    return assembly.fields.template get_simulation_field<
        specfem::simulation::field_type::forward>();
  }

  /// Per-medium global point index of a GLL point: the all-media
  /// `index_mapping` value less this medium's `dof_ranges` base
  inline int iglob(const int ispec, const int iz, const int iy,
                   const int ix) const {
    return mapping_(ispec, iz, iy, ix) - dof_base_;
  }

  /**
   * @brief Resolve `Kokkos::ALL` in the element slot to this medium's
   * elements, since a mesh may hold elements of other media.
   *
   * @tparam Selector Element slot selector
   * @param selector Element slot value
   * @return @ref elements if `selector` is `Kokkos::ALL`, otherwise `selector`
   */
  template <typename Selector>
  auto normalize_element_selector(Selector selector) const {
    if constexpr (std::is_same_v<std::remove_cvref_t<Selector>,
                                 Kokkos::ALL_t>) {
      return elements_;
    } else {
      return selector;
    }
  }

  /**
   * @brief Mark the mesh points an absorbing boundary traction acts at,
   * accumulated over every element touching a point.
   *
   * @param assembly Assembly whose boundaries are queried
   * @return Mask of length `nglob()`
   */
  std::vector<bool> build_damping_mask(const AssemblyType &assembly) const {
    std::vector<bool> mask(nglob_, false);

    for (int i = 0; i < elements_.size(); ++i) {
      const int ispec = elements_(i);
      for (int iz = 0; iz < ngllz_; ++iz) {
        for (int iy = 0; iy < nglly_; ++iy) {
          for (int ix = 0; ix < ngllx_; ++ix) {
            const auto tag =
                assembly.boundaries.get_boundary_tag_on_host(ispec, iz, iy, ix);
            if (tag == specfem::element::boundary_tag::stacey ||
                tag == specfem::element::boundary_tag::
                           composite_stacey_dirichlet) {
              mask[iglob(ispec, iz, iy, ix)] = true;
            }
          }
        }
      }
    }
    return mask;
  }

  element_range_type elements_; ///< Elements of the medium

  int ngllz_;    ///< Quadrature points in z
  int nglly_;    ///< Quadrature points in y
  int ngllx_;    ///< Quadrature points in x
  int nglob_;    ///< Points of the medium
  int dof_base_; ///< All-media base offset of this medium's points

  index_view_type mapping_; ///< (ispec, iz, iy, ix) -> all-media point index
  /// (iglob, icomp) -> dof id
  decltype(specfem::linear_system_impl::dof_layout<Ordering, ncomponents>(
      std::size_t{})) dof_layout_;

  // Declared after everything build_damping_mask reads, so that the
  // member-initializer list fills it from complete state.
  std::vector<bool> damping_mask_; ///< Absorbing-boundary points, by iglob
};

} // namespace linear_system
} // namespace specfem
