#pragma once

#include "specfem/enums.hpp"

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;

} // namespace specfem::assembly

#include "specfem/assembly/gravity/dim2/gravity.hpp"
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
 * Returns @p gravity when the kernel uses Cowling gravity (3D only), and an
 * empty placeholder otherwise, so kernels without gravity do not copy the
 * gravity views into their launch. Loading a point from the placeholder is a
 * no-op.
 *
 * @tparam GravityTag Gravity approximation of the kernel.
 * @tparam DimensionTag Spatial dimension.
 * @param gravity Assembly gravity container.
 * @return Reference to @p gravity or to an empty placeholder.
 */
template <specfem::element::gravity_tag GravityTag,
          specfem::element::dimension_tag DimensionTag>
const auto &kernel_gravity(const Gravity<DimensionTag> &gravity) {
  if constexpr (GravityTag == specfem::element::gravity_tag::cowling &&
                DimensionTag == specfem::element::dimension_tag::dim3) {
    return gravity;
  } else {
    static constexpr gravity_impl::NoGravity none{};
    return none;
  }
}

} // namespace specfem::assembly
