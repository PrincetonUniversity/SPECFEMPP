#pragma once

#include "specfem/element.hpp"
#include "specfem/enums.hpp"
#include "specfem/tags.hpp"

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;

} // namespace specfem::assembly

#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/assembly/gravity/load_on_device.hpp"

namespace specfem::assembly {

namespace gravity_impl {
/// @brief Empty gravity container seen by kernels without gravity.
struct NoGravity {};
} // namespace gravity_impl

/**
 * @brief Gravity container a kernel should capture.
 *
 * Returns @p assembly's gravity when the kernel uses Cowling gravity (3D only),
 * and an empty placeholder otherwise, so kernels without gravity do not copy
 * the gravity views into their launch. Loading a point from the placeholder is
 * a no-op. Only 3D assemblies have a gravity member; it is not referenced for
 * other dimensions.
 *
 * Host only: call it before the kernel is launched and capture the result.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam AssemblyType Assembly type.
 * @param assembly Assembly holding the gravity container.
 * @return Reference to the gravity container or to an empty placeholder.
 */
template <specfem::element::gravity_tag GravityTag, typename AssemblyType>
const auto &kernel_gravity(const AssemblyType &assembly) {
  if constexpr (GravityTag == specfem::element::gravity_tag::cowling &&
                AssemblyType::dimension_tag ==
                    specfem::element::dimension_tag::dim3) {
    return assembly.gravity;
  } else {
    static constexpr gravity_impl::NoGravity none{};
    return none;
  }
}

/**
 * @brief Launch the Cowling variant of a kernel that is dispatched without a
 * gravity tag.
 *
 * The gravity tag is uniform within a medium. When @p Tags has no gravity
 * tag, the medium has gravity terms and its elements carry
 * `gravity_tag::cowling`, calls @p launch with @p Tags expanded by that tag.
 *
 * @tparam Tags Kernel tag bundle with dimension and medium.
 * @tparam ElementTypes Element-types container type.
 * @tparam Launch Callable with a `template <typename GravityTags>` call
 * operator taking no arguments.
 * @param element_types Element types holding the gravity tags.
 * @param launch Launches the kernel for the expanded tag bundle.
 * @return `true` if @p launch was called; the caller then skips its own
 * launch.
 */
template <typename Tags, typename ElementTypes, typename Launch>
bool launch_cowling_variant(const ElementTypes &element_types,
                            const Launch &launch) {
  if constexpr (!requires { Tags::gravity_tag; } &&
                specfem::element::attributes<Tags::dimension_tag,
                                             Tags::medium_tag>::has_gravity) {
    if (element_types.get_number_of_elements(
            Tags::medium_tag, specfem::element::gravity_tag::cowling) > 0) {
      launch.template operator()<specfem::tags::expand<
          Tags, specfem::element::gravity_tag::cowling>>();
      return true;
    }
  }
  return false;
}

} // namespace specfem::assembly
