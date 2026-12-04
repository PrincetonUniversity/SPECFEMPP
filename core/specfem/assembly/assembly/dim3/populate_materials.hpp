#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/mesh/dim3/materials/element_material.hpp"
#include "specfem/tag_dispatch/for_each.hpp"

#include <concepts>
#include <exception>
#include <type_traits>
#include <utility>

namespace specfem::assembly::dim3_impl {

template <typename Tags>
using ScalarPointProperties = specfem::point::properties<specfem::tags::Tags<
    Tags::dimension_tag, Tags::medium_tag, Tags::property_tag, false>>;

template <typename Tags>
inline constexpr bool needs_quality_factors =
    specfem::mesh::has_quality_factors_v<Tags::medium_tag, Tags::property_tag,
                                         Tags::attenuation_tag>;

template <typename Source>
using PreparedElement =
    std::remove_cvref_t<decltype(std::declval<const Source &>().prepare(
        std::declval<const specfem::mesh::MaterialRequest &>()))>;

template <typename Element, typename Tags>
concept ProvidesPointValues =
    requires(const Element &element) {
      {
        element.properties(0, 0, 0)
      } -> std::same_as<ScalarPointProperties<Tags>>;
    } && (!needs_quality_factors<Tags> || requires(const Element &element) {
      {
        element.quality_factors(0, 0, 0)
      } -> std::same_as<specfem::mesh::QualityFactors>;
    });

template <typename Source, typename Tags>
concept NothrowMaterialAccess =
    requires(const Source &source,
             const specfem::mesh::MaterialRequest &request,
             const PreparedElement<Source> &element) {
      { source.prepare(request) } noexcept;
      { element.properties(0, 0, 0) } noexcept;
    } &&
    (!needs_quality_factors<Tags> ||
     requires(const PreparedElement<Source> &element) {
       { element.quality_factors(0, 0, 0) } noexcept;
     });

template <typename Source, typename Tags>
concept MaterialSource =
    requires { typename std::bool_constant<Source::concurrent>; } &&
    ProvidesPointValues<PreparedElement<Source>, Tags> &&
    (!Source::concurrent || NothrowMaterialAccess<Source, Tags>);

template <typename SelectSource>
void fill_material_fields(
    properties<specfem::element::dimension_tag::dim3> &properties,
    const Attenuation<specfem::element::dimension_tag::dim3> &attenuation,
    const mesh<specfem::element::dimension_tag::dim3> &mesh,
    const element_types<specfem::element::dimension_tag::dim3> &element_types,
    SelectSource &&select) {
  constexpr auto dim = specfem::element::dimension_tag::dim3;
  const auto &grid = mesh.element_grid;

  specfem::tag_dispatch::for_each(
      properties.combinations * ATTENUATION_SET(none, constant_isotropic),
      [&]<typename Tags>() {
        constexpr auto medium = Tags::medium_tag;
        constexpr auto property = Tags::property_tag;
        constexpr auto attenuation_tag = Tags::attenuation_tag;
        static_assert(
            needs_quality_factors<Tags> ==
            Attenuation<dim>::template has_attenuation<medium, property,
                                                       attenuation_tag>());
        const auto elements = element_types.get_elements_on_host(
            medium, property, attenuation_tag);
        if (elements.empty())
          return;

        const auto source = select.template operator()<Tags>();
        using Source = std::remove_cvref_t<decltype(source)>;
        static_assert(MaterialSource<Source, Tags>);
        using ExecutionSpace =
            std::conditional_t<Source::concurrent,
                               Kokkos::DefaultHostExecutionSpace,
                               Kokkos::Serial>;

        const auto write_element = [&](int i) {
          const int ispec = elements(i);
          const specfem::mesh::MaterialRequest request{
            mesh.h_compute_to_mesh(ispec), grid
          };
          const auto &prepared = source.prepare(request);
          for (int iz = 0; iz < grid.ngllz; ++iz)
            for (int iy = 0; iy < grid.nglly; ++iy)
              for (int ix = 0; ix < grid.ngllx; ++ix) {
                specfem::assembly::store_on_host(
                    specfem::point::index<dim, false>(ispec, iz, iy, ix),
                    prepared.properties(iz, iy, ix), properties);
                if constexpr (needs_quality_factors<Tags>) {
                  const auto &container =
                      attenuation.template get_container<medium, property>();
                  if (!container.element_range.empty()) {
                    const int local =
                        ispec - container.element_range.begin_index();
                    const auto q = prepared.quality_factors(iz, iy, ix);
                    container.h_Qkappa(local, iz, iy, ix) = q.Qkappa;
                    container.h_Qmu(local, iz, iy, ix) = q.Qmu;
                  }
                }
              }
        };

        const ExecutionSpace exec;
        std::exception_ptr error;
        Kokkos::parallel_for(
            "populate_material_fields",
            Kokkos::RangePolicy<ExecutionSpace>(exec, 0, elements.size()),
            [&](int i) {
              if constexpr (Source::concurrent) {
                write_element(i);
              } else if (!error) {
                try {
                  write_element(i);
                } catch (...) {
                  error = std::current_exception();
                }
              }
            });
        exec.fence();
        if (error)
          std::rethrow_exception(error);
      });

  attenuation.recompute(properties, mesh, element_types);
  properties.copy_to_device();
}

} // namespace specfem::assembly::dim3_impl
