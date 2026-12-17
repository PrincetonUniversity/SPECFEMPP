#pragma once

#include "specfem/macros/tag_dispatch.hpp"
#include "specfem/simulation.hpp"
#include "specfem/tag_dispatch/element_combinations.hpp"
#include "specfem/tag_dispatch/for_each.hpp"
#include <array>
#include <tuple>

// Kokkos-free: the kernel instantiation generator is built from this header
// without Kokkos.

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
 * @brief Tags the solver steps a medium group with.
 *
 * The slot order (dimension, wavefield, medium) fixes the
 * `specfem::tags::Tags<...>` type the solver passes to the kernels.
 *
 * @tparam DimensionTag Spatial dimension
 * @tparam FieldType Wavefield being stepped
 * @tparam MediumGroup `specfem::tag_dispatch::medium_set`
 * @param group Media of the group
 * @return Valid (dimension, wavefield, medium) combinations
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::simulation::field_type FieldType, typename MediumGroup>
constexpr auto medium_combinations(MediumGroup group) {
  return specfem::tag_dispatch::dimension_set<DimensionTag>{} *
         specfem::tag_dispatch::wavefield_set<FieldType>{} * group;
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
        medium_combinations<DimensionTag, FieldType>(group), function);
  });
}

/**
 * @brief NGLL values the solvers are instantiated with.
 *
 * Mirrors the explicit instantiations in specfem/solver/time_marching.cpp.
 *
 * @tparam DimensionTag Spatial dimension
 */
template <specfem::element::dimension_tag DimensionTag>
inline constexpr std::array<int, 0> solver_ngll{};
template <>
inline constexpr std::array<int, 2>
    solver_ngll<specfem::element::dimension_tag::dim2>{ { 5, 8 } };
template <>
inline constexpr std::array<int, 1>
    solver_ngll<specfem::element::dimension_tag::dim3>{ { 5 } };

} // namespace specfem::solver
