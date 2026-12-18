#pragma once

#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/simulation.hpp"
#include "specfem/tag_dispatch/element_combinations.hpp"
#include "specfem/tag_dispatch/for_each.hpp"
#include <tuple>

namespace specfem::solver {

/**
 * @brief Media stepped for one wavefield, grouped in update order.
 *
 * A group is updated and corrected before the next one starts, because the
 * coupling terms of a group read the acceleration of the group before it. The
 * forward and backward wavefields go from fluid to solid, the adjoint
 * wavefield from solid to fluid (see solver/impl/update_step.hpp).
 *
 * @tparam FieldType Wavefield being stepped
 */
template <specfem::simulation::field_type FieldType>
inline constexpr auto medium_groups = std::make_tuple(
    MEDIUM_SET(acoustic),
    MEDIUM_SET(elastic, elastic_psv, elastic_sh, elastic_psv_t, elastic_spin),
    MEDIUM_SET(poroelastic));

// The combined solvers do not support elastic_psv_t and elastic_spin.
template <>
inline constexpr auto medium_groups<specfem::simulation::field_type::adjoint> =
    std::make_tuple(MEDIUM_SET(poroelastic),
                    MEDIUM_SET(elastic, elastic_psv, elastic_sh),
                    MEDIUM_SET(acoustic));

template <>
inline constexpr auto medium_groups<specfem::simulation::field_type::backward> =
    std::make_tuple(MEDIUM_SET(acoustic),
                    MEDIUM_SET(elastic, elastic_psv, elastic_sh),
                    MEDIUM_SET(poroelastic));

/**
 * @brief Call a function on each medium group of a wavefield, in update order.
 *
 * @tparam FieldType Wavefield being stepped
 * @tparam Function Callable taking a `specfem::tag_dispatch::medium_set`
 * @param function Called once per group
 */
template <specfem::simulation::field_type FieldType, typename Function>
constexpr void for_each_medium_group(Function &&function) {
  std::apply([&](const auto &...groups) { (function(groups), ...); },
             medium_groups<FieldType>);
}

/**
 * @brief Call `function.template operator()<Tags>()` for each stepped medium.
 *
 * `Tags` is `specfem::tags::Tags<DimensionTag, FieldType, medium>`. Media not
 * valid in @p DimensionTag are skipped.
 *
 * @tparam DimensionTag Spatial dimension
 * @tparam FieldType Wavefield being stepped
 * @tparam Function Callable with a `template <typename Tags> operator()()`
 * @param function Called once per medium
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::simulation::field_type FieldType, typename Function>
void for_each_medium(Function &&function) {
  for_each_medium_group<FieldType>([&](const auto &group) {
    specfem::tag_dispatch::for_each(
        specfem::tag_dispatch::dimension_set<DimensionTag>{} *
            specfem::tag_dispatch::wavefield_set<FieldType>{} * group,
        function);
  });
}

} // namespace specfem::solver
