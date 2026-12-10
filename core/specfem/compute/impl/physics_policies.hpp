#pragma once

#include "specfem/element.hpp"
#include "specfem/tags.hpp"

namespace specfem::compute::impl {

/**
 * @brief Extract the compile-time gravity tag from @p Tags, defaulting to
 * `gravity_tag::none` when @p Tags does not carry one.
 *
 * @tparam Tags Compile-time tag bundle (`specfem::tags::Tags<...>`).
 */
template <typename Tags>
inline constexpr specfem::element::gravity_tag gravity_tag_of = []() {
  if constexpr (requires { Tags::gravity_tag; }) {
    return Tags::gravity_tag;
  } else {
    return specfem::element::gravity_tag::none;
  }
}();

/**
 * @brief Runtime filter for the gravity tag-dispatch dimension.
 *
 * `GRAVITY_SET(none, cowling)` compiles both variants for gravity-capable
 * media (`cowling` is pruned at compile time for the rest by
 * `is_valid_gravity_combo`). This policy selects, at runtime, the single
 * variant that matches `assembly.gravity.is_enabled()`.
 */
struct GravityPolicy {
  /**
   * @brief Check whether the compile-time gravity tag in @p Tags matches
   * @p assembly.
   *
   * For gravity-capable media, @p Tags must carry an explicit `gravity_tag`;
   * this is enforced at compile time.
   *
   * @tparam Tags Compile-time tag bundle.
   * @tparam Assembly Assembly type.
   * @param assembly Assembly holding runtime gravity configuration.
   * @return `true` if the kernel variant should run for @p assembly.
   */
  template <typename Tags, typename Assembly>
  static bool matches(const Assembly &assembly) {
    using attrs =
        specfem::element::attributes<Tags::dimension_tag, Tags::medium_tag>;
    if constexpr (attrs::has_gravity) {
      // Without an explicit gravity tag, gravity_tag_of falls back to `none`
      // and every element of this medium would be skipped silently whenever
      // gravity is enabled. Require callers to dispatch over GRAVITY_SET.
      static_assert(
          requires { Tags::gravity_tag; },
          "Tags for a gravity-capable medium must carry a "
          "gravity_tag (add GRAVITY_SET(none, cowling) to the "
          "tag-dispatch combinations).");
      constexpr bool cowling =
          gravity_tag_of<Tags> == specfem::element::gravity_tag::cowling;
      return cowling == assembly.gravity.is_enabled();
    } else {
      return true;
    }
  }
};

/**
 * @brief Check whether every physics policy in @p Policies matches @p assembly
 * for the compile-time tag bundle @p Tags.
 *
 * @tparam Tags Compile-time tag bundle.
 * @tparam Policies Physics policy types (each providing
 * `matches<Tags>(assembly)`).
 * @tparam Assembly Assembly type.
 * @param assembly Assembly holding runtime physics configuration.
 * @return `true` if all policies match.
 */
template <typename Tags, typename... Policies, typename Assembly>
bool physics_matches(const Assembly &assembly) {
  return (Policies::template matches<Tags>(assembly) && ...);
}

/**
 * @brief Check whether the stiffness physics policies match @p assembly for
 * @p Tags.
 *
 * Single place that lists the physics policies applied to the stiffness
 * kernels; a new physics dimension (e.g. rotation) is added here.
 *
 * @tparam Tags Compile-time tag bundle.
 * @tparam Assembly Assembly type.
 * @param assembly Assembly holding runtime physics configuration.
 * @return `true` if all stiffness physics policies match.
 */
template <typename Tags, typename Assembly>
bool stiffness_physics_matches(const Assembly &assembly) {
  return physics_matches<Tags, GravityPolicy>(assembly);
}

} // namespace specfem::compute::impl
