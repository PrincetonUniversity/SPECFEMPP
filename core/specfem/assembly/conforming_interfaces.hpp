#pragma once

#include "specfem/element.hpp"
#include "specfem/element_connections.hpp"
#include "specfem/element_coupling.hpp"

namespace specfem::assembly {

namespace conforming_interfaces_impl {

template <specfem::element::dimension_tag DimensionTag,
          specfem::element_coupling::interface_tag InterfaceTag,
          specfem::element::boundary_tag BoundaryTag,
          specfem::element_connections::type ConnectionTag,
          specfem::element::gravity_tag GravityTag =
              specfem::element::gravity_tag::none>
struct interface_container;

} // namespace conforming_interfaces_impl

/**
 * @brief Information on coupled interfaces between two mediums
 * @tparam DimensionTag Dimension of spectral elements
 */
template <specfem::element::dimension_tag DimensionTag>
struct conforming_interfaces;

} // namespace specfem::assembly

#include "conforming_interfaces/dim2/conforming_interface.hpp"
#include "conforming_interfaces/dim3/conforming_interface.hpp"
