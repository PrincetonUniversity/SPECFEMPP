#pragma once

#include "specfem/datatype.hpp"
#include "specfem/element.hpp"
#include "specfem/macros.hpp"
#include <boost/preprocessor.hpp>

namespace specfem::medium_container::impl {

/**
 * @brief Raw storage offset of a 2D quadrature point in a domain view.
 * @tparam ViewType Domain view type.
 * @tparam IndexType 2D point index type.
 * @param view View whose layout gives the offset.
 * @param index Point index.
 * @return Offset for at_offset() on views with the same layout.
 */
template <typename ViewType, typename IndexType>
KOKKOS_FORCEINLINE_FUNCTION
    std::enable_if_t<IndexType::dimension_tag ==
                         specfem::element::dimension_tag::dim2,
                     std::size_t>
    get_flat_index(const ViewType &view, const IndexType &index) {
  return view.offset(index.ispec, index.iz, index.ix);
}

/**
 * @brief Raw storage offset of a 3D quadrature point in a domain view.
 * @tparam ViewType Domain view type.
 * @tparam IndexType 3D point index type.
 * @param view View whose layout gives the offset.
 * @param index Point index.
 * @return Offset for at_offset() on views with the same layout.
 */
template <typename ViewType, typename IndexType>
KOKKOS_FORCEINLINE_FUNCTION
    std::enable_if_t<IndexType::dimension_tag ==
                         specfem::element::dimension_tag::dim3,
                     std::size_t>
    get_flat_index(const ViewType &view, const IndexType &index) {
  return view.offset(index.ispec, index.iz, index.iy, index.ix);
}

} // namespace specfem::medium_container::impl

namespace specfem::medium_container::properties {

/**
 * @brief Material properties storage container template.
 *
 * Base data container for storing material properties (density, elastic moduli,
 * wave speeds, etc.) at quadrature points within spectral elements. Uses the
 * DATA_CONTAINER macro to generate efficient Kokkos-based storage with
 * device/host synchronization capabilities.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::property_tag PropertyTag, typename Enable = void>
struct data_container;

} // namespace specfem::medium_container::properties

namespace specfem::medium_container::kernels {

/**
 * @brief Sensitivity kernel storage container template.
 *
 * Base data container for storing misfit kernels (Frechet derivatives)
 * representing gradients of the misfit function with respect to material
 * parameters and are accumulated during adjoint simulations from
 * forward/adjoint wavefield correlations.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::property_tag PropertyTag, typename Enable = void>
struct data_container;
} // namespace specfem::medium_container::kernels
