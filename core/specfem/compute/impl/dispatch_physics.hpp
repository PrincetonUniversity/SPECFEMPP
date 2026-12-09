#pragma once

#include "specfem/assembly/assembly.hpp"
#include "specfem/element.hpp"
#include "specfem/tags.hpp"
#include <utility>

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
 * @brief Runtime-to-compile-time policy for the gravity physics tag.
 *
 * Prunes `gravity_tag::cowling` at compile time for media without gravity
 * support (`attributes::has_gravity == false`).
 */
struct GravityPolicy {
  /**
   * @brief Check whether the compile-time gravity tag in @p Tags matches
   * @p assembly.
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
      constexpr bool cowling =
          gravity_tag_of<Tags> == specfem::element::gravity_tag::cowling;
      return cowling == assembly.gravity.is_enabled();
    }
    return true;
  }

  /**
   * @brief Append the active `gravity_tag` to @p Tags and invoke @p fn.
   *
   * @tparam Tags Base compile-time tag bundle (without a gravity tag).
   * @tparam Assembly Assembly type.
   * @tparam Fn Callable with `template <typename ExpandedTags> void
   * operator()()`.
   * @param assembly Assembly holding runtime gravity configuration.
   * @param fn Callback invoked with the expanded tag bundle.
   */
  template <typename Tags, typename Assembly, typename Fn>
  static void dispatch(const Assembly &assembly, Fn &&fn) {
    using attrs =
        specfem::element::attributes<Tags::dimension_tag, Tags::medium_tag>;
    using G = specfem::element::gravity_tag;

    if constexpr (attrs::has_gravity) {
      if (assembly.gravity.is_enabled()) {
        fn.template operator()<specfem::tags::expand<Tags, G::cowling>>();
        return;
      }
    }
    fn.template operator()<specfem::tags::expand<Tags, G::none>>();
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
 * @brief Check whether the default stiffness physics policies match @p assembly
 * for @p Tags.
 *
 * @tparam Tags Compile-time tag bundle.
 * @tparam Assembly Assembly type.
 * @param assembly Assembly holding runtime physics configuration.
 * @return `true` if all default physics policies match.
 */
template <typename Tags, typename Assembly>
bool stiffness_physics_matches(const Assembly &assembly) {
  return physics_matches<Tags, GravityPolicy>(assembly);
}

/**
 * @brief Chain host-side runtime-to-compile-time dispatch across @p Policies.
 *
 * Expands @p Tags with each policy's active compile-time tag and invokes @p fn
 * with the final tag bundle.
 *
 * @tparam Tags Base compile-time tag bundle.
 * @tparam Policies Physics policy types (each providing
 * `dispatch<Tags>(assembly, fn)`).
 * @tparam Assembly Assembly type.
 * @tparam Fn Callable with `template <typename KernelTags> void operator()()`.
 * @param assembly Assembly holding runtime physics configuration.
 * @param fn Callback invoked with the expanded tag bundle.
 */
template <typename Tags, typename... Policies, typename Assembly, typename Fn>
void dispatch_physics(const Assembly &assembly, Fn &&fn) {
  if constexpr (sizeof...(Policies) == 0) {
    fn.template operator()<Tags>();
  } else {
    auto dispatch_one = [&]<typename First, typename... Rest>() {
      First::template dispatch<Tags>(assembly, [&]<typename ExpandedTags>() {
        dispatch_physics<ExpandedTags, Rest...>(assembly, std::forward<Fn>(fn));
      });
    };
    dispatch_one.template operator()<Policies...>();
  }
}

} // namespace specfem::compute::impl
