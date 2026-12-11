#pragma once

#include "specfem/assembly/mesh.hpp"
#include "specfem/datatype/element_index_range.hpp"
#include "specfem/element.hpp"
#include "specfem/logger.hpp"
#include "specfem/mesh.hpp"
#include "specfem/mesh_entity.hpp"
#include "specfem/program/abort.hpp"
#include "specfem/tag_dispatch.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace specfem::assembly::element_types_impl {

/**
 * @brief Base class for element-type classification and index storage.
 *
 * Parameterised by the dimension tag and the sets of valid medium, property,
 * boundary, and attenuation tags. Holds compile-time tag-combination sets,
 * per-element tag views, index stores, and all accessor methods. Each
 * dimension-specific specialisation supplies the tag-set values as template
 * arguments and inherits the full API via ``using base_type::base_type``.
 *
 * @tparam DimensionTag  Dimension of the simulation (dim2 or dim3).
 * @tparam MediumSet     Set of valid medium tags for this dimension.
 * @tparam PropertySet   Set of valid property tags.
 * @tparam BoundarySet   Set of valid boundary tags.
 * @tparam AttenuationSet Set of valid attenuation tags.
 *
 * The gravity tag (from `ElementSets::gravity_set`) is uniform within each
 * medium, so it is indexed only together with the medium. Ranges for full
 * element combinations plus gravity are the intersection of the two stores.
 */
template <typename ElementSets> struct element_types_base {
public:
  /** Dimension tag for this specialization (dim2 or dim3). */
  static constexpr auto dimension_tag = ElementSets::dimension_tag;

protected:
  template <typename T>
  using TagViewType = Kokkos::View<T *, Kokkos::DefaultHostExecutionSpace>;

  using IndexRangeView = specfem::datatype::ElementIndexRange;

  // ── Tag-combination sets ─────────────────────────────────────────────────

  /** All valid (dimension, medium) combinations for this specialization. */
  static constexpr auto combinations_by_medium =
      specfem::tag_dispatch::dimension_set<ElementSets::dimension_tag>{} *
      ElementSets::medium_set;
  /** All valid (dimension, medium, gravity) combinations. */
  static constexpr auto combinations_by_medium_gravity =
      combinations_by_medium * ElementSets::gravity_set;
  /** All valid (dimension, medium, property) combinations. */
  static constexpr auto combinations_by_medium_property =
      combinations_by_medium * ElementSets::property_set;
  /** All valid (dimension, medium, property, attenuation) combinations. */
  static constexpr auto combinations_by_material = combinations_by_medium *
                                                   ElementSets::property_set *
                                                   ElementSets::attenuation_set;
  /** All valid (dimension, medium, property, boundary) combinations. */
  static constexpr auto combinations_by_boundary = combinations_by_medium *
                                                   ElementSets::property_set *
                                                   ElementSets::boundary_set;
  /** All valid (dimension, medium, property, attenuation, boundary, mpi)
   * combos. */
  static constexpr auto combinations_by_element =
      combinations_by_medium * ElementSets::property_set *
      ElementSets::attenuation_set * ElementSets::boundary_set *
      ElementSets::mpi_set;

public:
  // ── Per-element tag views (host) ─────────────────────────────────────────

  /** Number of spectral elements in the compute domain. */
  int nspec{};
  /** GLL grid layout for this dimension (ngllx, ngllz, etc.). */
  specfem::mesh_entity::element_grid<ElementSets::dimension_tag> element_grid{};

  /** Host view of per-element medium tags (size: nspec). */
  TagViewType<specfem::element::medium_tag> medium_tags;
  /** Host view of per-element property tags (size: nspec). */
  TagViewType<specfem::element::property_tag> property_tags;
  /** Host view of per-element boundary tags (size: nspec). */
  TagViewType<specfem::element::boundary_tag> boundary_tags;
  /** Host view of per-element attenuation tags (size: nspec). */
  TagViewType<specfem::element::attenuation_tag> attenuation_tags;
  /** Host view of per-element MPI partition tags (size: nspec). */
  TagViewType<specfem::element::mpi_tag> mpi_tags;
  /** Host view of per-element gravity tags (size: nspec). */
  TagViewType<specfem::element::gravity_tag> gravity_tags;

  // ── Globe element context (host; extent 0 unless built from a globe mesh)

  /** Radial region of each element. */
  TagViewType<specfem::element::region_tag> regions;
  /** Mesher radial-zone flag (IFLAG_*) of each element. */
  TagViewType<int> idoubling;
  /** Lower radius of each element's radial shell, in metres. */
  TagViewType<type_real> rmin;
  /** Upper radius of each element's radial shell, in metres. */
  TagViewType<type_real> rmax;
  /** Whether each element is in the crust, as decided by Moho stretching. */
  TagViewType<bool> elem_in_crust;
  /** Whether each element is in the mantle. */
  TagViewType<bool> elem_in_mantle;

protected:
  // ── Index stores ─────────────────────────────────────────────────────────
  // Each store holds one ElementIndexRange per valid tag combination.
  // Because mesh_to_compute_mapping guarantees contiguity, no Kokkos::View
  // allocation or host→device copy is needed.

  /** Index range store keyed by (dimension, medium). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_medium)>
      elements_by_medium;
  /** Index range store keyed by (dimension, medium, gravity). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_medium_gravity)>
      elements_by_medium_gravity;
  /** Index range store keyed by (dimension, medium, property). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_medium_property)>
      elements_by_medium_property;
  /** Index range store keyed by (dimension, medium, property, attenuation). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_material)>
      elements_by_material;
  /** Index range store keyed by (dimension, medium, property, boundary). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_boundary)>
      elements_by_boundary;
  /** Index range store keyed by (dimension, medium, property, attenuation,
   * boundary, mpi). */
  specfem::tag_dispatch::Storage<IndexRangeView,
                                 decltype(combinations_by_element)>
      elements_by_element;

public:
  /** @brief Default constructor; leaves all views and stores empty. */
  element_types_base() = default;

  /**
   * @brief Construct from raw per-element tag views (no mesh indirection).
   *
   * Copies tags directly from the supplied host views (identity mapping) and
   * builds all index stores.
   *
   * @param nspec               Number of spectral elements.
   * @param element_grid        GLL grid layout (ngllx, ngllz, etc.).
   * @param medium_tags_in      Host view of per-element medium tags.
   * @param property_tags_in    Host view of per-element property tags.
   * @param attenuation_tags_in Host view of per-element attenuation tags.
   * @param boundary_tags_in    Host view of per-element boundary tags.
   */
  element_types_base(
      int nspec,
      const specfem::mesh_entity::element_grid<dimension_tag> &element_grid,
      const TagViewType<specfem::element::medium_tag> &medium_tags_in,
      const TagViewType<specfem::element::property_tag> &property_tags_in,
      const TagViewType<specfem::element::attenuation_tag> &attenuation_tags_in,
      const TagViewType<specfem::element::boundary_tag> &boundary_tags_in)
      : nspec(nspec), element_grid(element_grid),
        medium_tags("specfem::assembly::element_types::medium_tags", nspec),
        property_tags("specfem::assembly::element_types::property_tags", nspec),
        boundary_tags("specfem::assembly::element_types::boundary_tags", nspec),
        attenuation_tags("specfem::assembly::element_types::attenuation_tags",
                         nspec),
        mpi_tags("specfem::assembly::element_types::mpi_tags", nspec),
        gravity_tags("specfem::assembly::element_types::gravity_tags", nspec) {
    // mpi_tags and gravity_tags are value-initialized to mpi_tag::inner and
    // gravity_tag::none (no MPI or gravity classification from raw tag views).
    for (int ispec = 0; ispec < nspec; ispec++) {
      medium_tags(ispec) = medium_tags_in(ispec);
      property_tags(ispec) = property_tags_in(ispec);
      attenuation_tags(ispec) = attenuation_tags_in(ispec);
      boundary_tags(ispec) = boundary_tags_in(ispec);
    }
    build_index_stores();
  }

  /**
   * @brief Convenience constructor for 2D: accepts GLL counts as integers.
   *
   * Builds an @c element_grid from @p ngllz and @p ngllx, then delegates to
   * the tag-view constructor above.
   */
  element_types_base(
      int nspec, int ngllz, int ngllx,
      const TagViewType<specfem::element::medium_tag> &medium_tags_in,
      const TagViewType<specfem::element::property_tag> &property_tags_in,
      const TagViewType<specfem::element::attenuation_tag> &attenuation_tags_in,
      const TagViewType<specfem::element::boundary_tag> &boundary_tags_in)
      : element_types_base(
            nspec,
            specfem::mesh_entity::element_grid<dimension_tag>{ ngllz, ngllx },
            medium_tags_in, property_tags_in, attenuation_tags_in,
            boundary_tags_in) {}

  /**
   * @brief Convenience constructor for 3D: accepts GLL counts as integers.
   *
   * Builds an @c element_grid from @p ngllz, @p nglly, and @p ngllx, then
   * delegates to the tag-view constructor above.
   */
  element_types_base(
      int nspec, int ngllz, int nglly, int ngllx,
      const TagViewType<specfem::element::medium_tag> &medium_tags_in,
      const TagViewType<specfem::element::property_tag> &property_tags_in,
      const TagViewType<specfem::element::attenuation_tag> &attenuation_tags_in,
      const TagViewType<specfem::element::boundary_tag> &boundary_tags_in)
      : element_types_base(nspec,
                           specfem::mesh_entity::element_grid<dimension_tag>{
                               ngllz, nglly, ngllx },
                           medium_tags_in, property_tags_in,
                           attenuation_tags_in, boundary_tags_in) {}

  /**
   * @brief Construct from mesh objects, mapping compute-to-mesh indices.
   *
   * Translates each compute-domain index to its mesh-domain counterpart via
   * @p mesh, reads medium/property/boundary/attenuation/mpi tags from @p tags,
   * then builds all index stores (including the MPI-classified store). The
   * MPI inner/outer classification is carried by the mesh @p tags.
   *
   * @param nspec        Number of spectral elements in the compute domain.
   * @param element_grid GLL grid layout (ngllx, ngllz, etc.).
   * @param mesh         Compute-to-mesh index mapping.
   * @param tags         Per-element tag data from the mesh.
   */
  element_types_base(
      int nspec,
      const specfem::mesh_entity::element_grid<dimension_tag> &element_grid,
      const specfem::assembly::mesh<dimension_tag> &mesh,
      const specfem::mesh::tags<dimension_tag> &tags)
      : nspec(nspec), element_grid(element_grid),
        medium_tags("specfem::assembly::element_types::medium_tags", nspec),
        property_tags("specfem::assembly::element_types::property_tags", nspec),
        boundary_tags("specfem::assembly::element_types::boundary_tags", nspec),
        attenuation_tags("specfem::assembly::element_types::attenuation_tags",
                         nspec),
        mpi_tags("specfem::assembly::element_types::mpi_tags", nspec),
        gravity_tags("specfem::assembly::element_types::gravity_tags", nspec) {
    for (int ispec = 0; ispec < nspec; ispec++) {
      const int ispec_mesh = mesh.h_compute_to_mesh(ispec);
      medium_tags(ispec) = tags.tags_container(ispec_mesh).medium_tag;
      property_tags(ispec) = tags.tags_container(ispec_mesh).property_tag;
      attenuation_tags(ispec) = tags.tags_container(ispec_mesh).attenuation_tag;
      boundary_tags(ispec) = tags.tags_container(ispec_mesh).boundary_tag;
      mpi_tags(ispec) = tags.tags_container(ispec_mesh).mpi_tag;
    }
    build_index_stores();
  }

  /**
   * @brief Construct from mesh objects plus globe per-element context.
   *
   * Delegates to the mesh constructor, then fills the globe context views in
   * compute-domain order.
   *
   * @param nspec           Number of spectral elements in the compute domain.
   * @param element_grid    GLL grid layout.
   * @param mesh            Compute-to-mesh index mapping.
   * @param tags            Per-element tag data from the mesh.
   * @param element_context Per-element globe context in mesh-domain order.
   * @param gravity_tag     Gravity approximation of the run. Assigned to every
   *                        element whose medium supports gravity
   *                        (`attributes::has_gravity`); other elements keep
   *                        `gravity_tag::none`.
   * @throws std::runtime_error if @p element_context does not have @p nspec
   *         entries.
   */
  element_types_base(
      int nspec,
      const specfem::mesh_entity::element_grid<dimension_tag> &element_grid,
      const specfem::assembly::mesh<dimension_tag> &mesh,
      const specfem::mesh::tags<dimension_tag> &tags,
      const std::vector<specfem::mesh::globe_element_context> &element_context,
      const specfem::element::gravity_tag gravity_tag =
          specfem::element::gravity_tag::none)
      : element_types_base(nspec, element_grid, mesh, tags) {
    if (static_cast<int>(element_context.size()) != nspec) {
      throw std::runtime_error("element_types: globe element context has " +
                               std::to_string(element_context.size()) +
                               " entries for " + std::to_string(nspec) +
                               " elements");
    }
    regions = TagViewType<specfem::element::region_tag>(
        "specfem::assembly::element_types::regions", nspec);
    idoubling =
        TagViewType<int>("specfem::assembly::element_types::idoubling", nspec);
    rmin =
        TagViewType<type_real>("specfem::assembly::element_types::rmin", nspec);
    rmax =
        TagViewType<type_real>("specfem::assembly::element_types::rmax", nspec);
    elem_in_crust = TagViewType<bool>(
        "specfem::assembly::element_types::elem_in_crust", nspec);
    elem_in_mantle = TagViewType<bool>(
        "specfem::assembly::element_types::elem_in_mantle", nspec);
    for (int ispec = 0; ispec < nspec; ispec++) {
      const auto &context = element_context[mesh.h_compute_to_mesh(ispec)];
      regions(ispec) = context.region;
      idoubling(ispec) = context.idoubling;
      rmin(ispec) = static_cast<type_real>(context.rmin);
      rmax(ispec) = static_cast<type_real>(context.rmax);
      elem_in_crust(ispec) = context.element_in_crust;
      elem_in_mantle(ispec) = context.element_in_mantle;
    }
    set_gravity_tag(gravity_tag);
  }

private:
  /**
   * @brief Make a per-combination initializer returning the contiguous range
   * of elements whose tags match the combination.
   *
   * Aborts if a combination is not contiguous in compute-domain order.
   *
   * @param tag_views Per-element tag views to match, in combination order.
   */
  template <typename... TagViews>
  auto make_index_initializer(const TagViews &...tag_views) const {
    return [this, tag_views...]<typename TagsType>() -> IndexRangeView {
      int start = -1, end = 0;
      bool exited = false;
      for (int ispec = 0; ispec < nspec; ++ispec) {
        if (TagsType{}.has(tag_views(ispec)...)) {
          if (exited) {
            std::ostringstream msg;
            msg << "element_types: element combination is not contiguous in "
                   "compute-domain index space.\n"
                << "  First block started at ispec=" << start
                << " and ended before ispec=" << (end) << ".\n"
                << "  A second matching element was found at ispec=" << ispec
                << ".\n"
                << "  This indicates a bug in mesh_to_compute_mapping: "
                   "attenuation, medium, property, boundary, and mpi tags "
                   "must all be included as sort keys so every tag "
                   "combination maps to a single contiguous range.";
            specfem::Logger::error(msg.str());
            specfem::program::abort();
          }
          if (start == -1)
            start = ispec;
          end = ispec + 1;
        } else if (start != -1) {
          exited = true;
        }
      }
      return (start == -1) ? IndexRangeView{ 0, 0 }
                           : IndexRangeView{ start, end };
    };
  }

  void build_index_stores() {
    elements_by_medium = { make_index_initializer(medium_tags) };
    elements_by_medium_gravity = { make_index_initializer(medium_tags,
                                                          gravity_tags) };
    elements_by_medium_property = { make_index_initializer(medium_tags,
                                                           property_tags) };
    elements_by_material = { make_index_initializer(medium_tags, property_tags,
                                                    attenuation_tags) };
    elements_by_boundary = { make_index_initializer(medium_tags, property_tags,
                                                    boundary_tags) };
    elements_by_element = { make_index_initializer(medium_tags, property_tags,
                                                   attenuation_tags,
                                                   boundary_tags, mpi_tags) };
  }

public:
  /**
   * @brief Set the gravity tag of every element whose medium supports
   * gravity (`attributes::has_gravity`) and rebuild the gravity index store.
   *
   * Gravity is uniform within a medium, so element ranges stay contiguous.
   * Called by the globe constructor; containers built from these tags (the
   * gravity data, interface coefficients) must be set up afterwards.
   *
   * @param gravity_tag Gravity approximation of the run.
   */
  void set_gravity_tag(const specfem::element::gravity_tag gravity_tag) {
    specfem::tag_dispatch::for_each(
        combinations_by_medium, [&]<typename TagsType>() {
          if constexpr (specfem::element::attributes<
                            TagsType::dimension_tag,
                            TagsType::medium_tag>::has_gravity) {
            const auto range = elements_by_medium.template get<TagsType>();
            for (int ispec = range.begin_index(); ispec < range.end_index();
                 ++ispec) {
              gravity_tags(ispec) = gravity_tag;
            }
          }
        });
    elements_by_medium_gravity = { make_index_initializer(medium_tags,
                                                          gravity_tags) };
  }

  // ── Accessors by medium ──────────────────────────────────────────────────

  /**
   * @brief Element index range matching the given medium.
   * @param medium_tag Medium to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView
  get_elements_on_host(const specfem::element::medium_tag medium_tag) const {
    return elements_by_medium.get(medium_tag);
  }

  /**
   * @brief Number of elements with the given medium.
   * @param medium_tag Medium to query.
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag) const {
    return get_elements_on_host(medium_tag).size();
  }

  /**
   * @brief Element index range matching the given medium (device-callable).
   * @param medium_tag Medium to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView
  get_elements_on_device(const specfem::element::medium_tag medium_tag) const {
    return elements_by_medium.get(medium_tag);
  }

  // ── Accessors by medium + gravity ───────────────────────────────────────

  /**
   * @brief Element index range matching the given medium and gravity.
   * @param medium_tag  Medium to query.
   * @param gravity_tag Gravity approximation to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices; empty if the medium does not support @p gravity_tag.
   */
  IndexRangeView
  get_elements_on_host(const specfem::element::medium_tag medium_tag,
                       const specfem::element::gravity_tag gravity_tag) const {
    IndexRangeView range{ 0, 0 };
    specfem::tag_dispatch::for_each(
        combinations_by_medium_gravity, [&]<typename TagsType>() {
          if (TagsType{}.has(medium_tag, gravity_tag))
            range = elements_by_medium_gravity.template get<TagsType>();
        });
    return range;
  }

  /**
   * @brief Element index range matching the given medium and gravity
   * (device-callable).
   * @param medium_tag  Medium to query.
   * @param gravity_tag Gravity approximation to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices; empty if the medium does not support @p gravity_tag.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::gravity_tag gravity_tag) const {
    return get_elements_on_host(medium_tag, gravity_tag);
  }

  /**
   * @brief Number of elements with the given medium and gravity.
   * @param medium_tag  Medium to query.
   * @param gravity_tag Gravity approximation to query.
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::gravity_tag gravity_tag) const {
    return get_elements_on_host(medium_tag, gravity_tag).size();
  }

  /**
   * @brief Number of elements with the given gravity approximation, over all
   * media.
   * @param gravity_tag Gravity approximation to query.
   */
  int get_number_of_elements(
      const specfem::element::gravity_tag gravity_tag) const {
    int count = 0;
    specfem::tag_dispatch::for_each(
        combinations_by_medium_gravity, [&]<typename TagsType>() {
          if (TagsType::gravity_tag == gravity_tag)
            count += elements_by_medium_gravity.template get<TagsType>().size();
        });
    return count;
  }

  // ── Accessors by medium + property ──────────────────────────────────────

  /**
   * @brief Element index range matching the given medium and property.
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_host(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag) const {
    return elements_by_medium_property.get(medium_tag, property_tag);
  }

  /**
   * @brief Number of elements with the given medium and property.
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag) const {
    return get_elements_on_host(medium_tag, property_tag).size();
  }

  /**
   * @brief Element index range matching the given medium and property
   * (device-callable).
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag) const {
    return elements_by_medium_property.get(medium_tag, property_tag);
  }

  // ── Accessors by material (medium + property + attenuation) ─────────────

  /**
   * @brief Element index range matching the given material.
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_host(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag) const {
    return elements_by_material.get(medium_tag, property_tag, attenuation_tag);
  }

  /**
   * @brief Number of elements with the given material.
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag) const {
    return get_elements_on_host(medium_tag, property_tag, attenuation_tag)
        .size();
  }

  /**
   * @brief Element index range matching the given material (device-callable).
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag) const {
    return elements_by_material.get(medium_tag, property_tag, attenuation_tag);
  }

  // ── Accessors by boundary (medium + property + boundary) ────────────────

  /**
   * @brief Element index range matching the given boundary condition.
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   * @param boundary_tag Boundary condition to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_host(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::boundary_tag boundary_tag) const {
    return elements_by_boundary.get(medium_tag, property_tag, boundary_tag);
  }

  /**
   * @brief Number of elements with the given boundary condition.
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   * @param boundary_tag Boundary condition to query.
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::boundary_tag boundary_tag) const {
    return get_elements_on_host(medium_tag, property_tag, boundary_tag).size();
  }

  /**
   * @brief Element index range matching the given boundary condition
   * (device-callable).
   * @param medium_tag   Medium to query.
   * @param property_tag Material property to query.
   * @param boundary_tag Boundary condition to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::boundary_tag boundary_tag) const {
    return elements_by_boundary.get(medium_tag, property_tag, boundary_tag);
  }

  // ── Accessors by element (medium + property + attenuation + boundary +
  // mpi) ──

  /**
   * @brief Element index range matching the given element type and MPI
   * partition classification.
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @param boundary_tag    Boundary condition to query.
   * @param mpi_tag         MPI partition classification (inner or outer).
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView
  get_elements_on_host(const specfem::element::medium_tag medium_tag,
                       const specfem::element::property_tag property_tag,
                       const specfem::element::attenuation_tag attenuation_tag,
                       const specfem::element::boundary_tag boundary_tag,
                       const specfem::element::mpi_tag mpi_tag) const {
    return elements_by_element.get(medium_tag, property_tag, attenuation_tag,
                                   boundary_tag, mpi_tag);
  }

  /**
   * @brief Number of elements matching the given element type and MPI
   * partition classification.
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @param boundary_tag    Boundary condition to query.
   * @param mpi_tag         MPI partition classification (inner or outer).
   */
  int get_number_of_elements(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag,
      const specfem::element::boundary_tag boundary_tag,
      const specfem::element::mpi_tag mpi_tag) const {
    return get_elements_on_host(medium_tag, property_tag, attenuation_tag,
                                boundary_tag, mpi_tag)
        .size();
  }

  /**
   * @brief Element index range matching the given element type and MPI
   * partition classification (device-callable).
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @param boundary_tag    Boundary condition to query.
   * @param mpi_tag         MPI partition classification (inner or outer).
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag,
      const specfem::element::boundary_tag boundary_tag,
      const specfem::element::mpi_tag mpi_tag) const {
    return elements_by_element.get(medium_tag, property_tag, attenuation_tag,
                                   boundary_tag, mpi_tag);
  }

  /**
   * @brief Element index range matching the given element type, MPI
   * partition classification and gravity approximation.
   *
   * Intersection of the element-type range with the (medium, gravity) range;
   * both are contiguous, so the result is too.
   *
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @param boundary_tag    Boundary condition to query.
   * @param mpi_tag         MPI partition classification (inner or outer).
   * @param gravity_tag     Gravity approximation to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices; empty if no element matches.
   */
  IndexRangeView
  get_elements_on_host(const specfem::element::medium_tag medium_tag,
                       const specfem::element::property_tag property_tag,
                       const specfem::element::attenuation_tag attenuation_tag,
                       const specfem::element::boundary_tag boundary_tag,
                       const specfem::element::mpi_tag mpi_tag,
                       const specfem::element::gravity_tag gravity_tag) const {
    const auto element = get_elements_on_host(
        medium_tag, property_tag, attenuation_tag, boundary_tag, mpi_tag);
    const auto gravity = get_elements_on_host(medium_tag, gravity_tag);
    const int start = std::max(element.begin_index(), gravity.begin_index());
    const int end = std::min(element.end_index(), gravity.end_index());
    return (start < end) ? IndexRangeView{ start, end }
                         : IndexRangeView{ 0, 0 };
  }

  /**
   * @brief Element index range matching the given element type, MPI
   * partition classification and gravity approximation (device-callable).
   * @param medium_tag      Medium to query.
   * @param property_tag    Material property to query.
   * @param attenuation_tag Attenuation model to query.
   * @param boundary_tag    Boundary condition to query.
   * @param mpi_tag         MPI partition classification (inner or outer).
   * @param gravity_tag     Gravity approximation to query.
   * @return Contiguous half-open range [start, end) of spectral-element
   * indices; empty if no element matches.
   */
  IndexRangeView get_elements_on_device(
      const specfem::element::medium_tag medium_tag,
      const specfem::element::property_tag property_tag,
      const specfem::element::attenuation_tag attenuation_tag,
      const specfem::element::boundary_tag boundary_tag,
      const specfem::element::mpi_tag mpi_tag,
      const specfem::element::gravity_tag gravity_tag) const {
    return get_elements_on_host(medium_tag, property_tag, attenuation_tag,
                                boundary_tag, mpi_tag, gravity_tag);
  }

  // ── Per-element tag accessors ────────────────────────────────────────────

  /**
   * @brief Medium tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   */
  specfem::element::medium_tag get_medium_tag(const int ispec) const {
    return medium_tags(ispec);
  }

  /**
   * @brief Property tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   */
  specfem::element::property_tag get_property_tag(const int ispec) const {
    return property_tags(ispec);
  }

  /**
   * @brief Boundary tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   */
  specfem::element::boundary_tag get_boundary_tag(const int ispec) const {
    return boundary_tags(ispec);
  }

  /**
   * @brief Attenuation tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   */
  specfem::element::attenuation_tag get_attenuation_tag(const int ispec) const {
    return attenuation_tags(ispec);
  }

  /**
   * @brief MPI partition tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   * @return inner if the element is not on an MPI boundary, outer otherwise.
   *         Returns inner if MPI tags have not been initialized.
   */
  specfem::element::mpi_tag get_mpi_tag(const int ispec) const {
    if (mpi_tags.extent(0) == 0)
      return specfem::element::mpi_tag::inner;
    return mpi_tags(ispec);
  }

  /**
   * @brief Gravity tag of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   * @return none if gravity tags have not been initialized.
   */
  specfem::element::gravity_tag get_gravity_tag(const int ispec) const {
    if (gravity_tags.extent(0) == 0)
      return specfem::element::gravity_tag::none;
    return gravity_tags(ispec);
  }

  // ── Globe element context accessors ─────────────────────────────────────

  /** @brief Whether the globe per-element context views are populated. */
  bool has_element_context() const { return regions.extent(0) > 0; }

  /**
   * @brief Radial region of element @p ispec in the compute domain.
   * @param ispec Compute-domain element index.
   * @throws std::runtime_error if no globe element context is present.
   */
  specfem::element::region_tag get_region_tag(const int ispec) const {
    if (!has_element_context()) {
      throw std::runtime_error("element_types: no globe element context; "
                               "check has_element_context() first");
    }
    return regions(ispec);
  }

  /**
   * @brief Number of elements in the given globe region.
   * @param region_tag Region to query.
   * @return Element count; 0 when no globe element context is present.
   */
  int get_number_of_elements(
      const specfem::element::region_tag region_tag) const {
    int count = 0;
    for (int ispec = 0; ispec < static_cast<int>(regions.extent(0)); ++ispec) {
      if (regions(ispec) == region_tag) {
        ++count;
      }
    }
    return count;
  }
};

} // namespace specfem::assembly::element_types_impl
