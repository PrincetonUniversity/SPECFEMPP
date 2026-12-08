#pragma once

#include <cstddef>
#include <vector>

namespace specfem {
namespace io_backends {
namespace impl {

/**
 * @brief Number of elements in a dataset with the given extents.
 *
 * The count is accumulated in `std::size_t` so that datasets with more than
 * \f$ 2^{31} - 1 \f$ elements are counted correctly.
 *
 * @tparam ExtentType Integer type of the extents
 * @param extents Extent of the dataset along each axis
 * @return Product of the extents; 1 for a rank-0 dataset
 */
template <typename ExtentType>
std::size_t element_count(const std::vector<ExtentType> &extents) {
  std::size_t count = 1;
  for (const ExtentType extent : extents) {
    count *= static_cast<std::size_t>(extent);
  }
  return count;
}

} // namespace impl
} // namespace io_backends
} // namespace specfem
