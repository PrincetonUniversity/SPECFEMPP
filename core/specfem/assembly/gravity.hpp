#pragma once

#include "specfem/enums.hpp"

namespace specfem::assembly {

template <specfem::element::dimension_tag DimensionTag> struct Gravity;

} // namespace specfem::assembly

#include "specfem/assembly/gravity/dim2/gravity.hpp"
#include "specfem/assembly/gravity/dim3/gravity.hpp"
#include "specfem/assembly/gravity/load_on_device.hpp"
