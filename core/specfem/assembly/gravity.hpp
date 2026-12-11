#pragma once

#include "specfem/enums.hpp"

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

} // namespace specfem::assembly
