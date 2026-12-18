#pragma once

#include "specfem/medium_container/impl/domain_container.hpp"

namespace specfem::medium_container::gravity {

/**
 * @brief Element-wise gravity storage of one medium.
 *
 * Stores, at every GLL point of every element of the medium, the radial
 * coefficients from which kernels rebuild the gravity terms. Specialized for
 * each (medium, gravity) combination that carries gravity terms.
 *
 * @tparam DimensionTag Spatial dimension.
 * @tparam MediumTag Medium owning the elements.
 * @tparam GravityTag Gravity approximation.
 * @see DATA_CONTAINER macro for generated storage and access functions.
 */
template <specfem::element::dimension_tag DimensionTag,
          specfem::element::medium_tag MediumTag,
          specfem::element::gravity_tag GravityTag, typename Enable = void>
struct data_container;

/**
 * @brief Cowling gravity coefficients of 3D elastic elements.
 *
 * With \f$ \mathbf{x} \f$ the position of the GLL point and \f$ g \f$ the
 * signed inward gravity of the reference model, stores
 * \f$ b = \rho g / r \f$ (@c g_over_r) and
 * \f$ d = \rho (g' - g/r) / r^2 \f$ (@c slope_over_r2), so that
 * \f$ \rho\mathbf{g} = b\,\mathbf{x} \f$ and
 * \f$ \rho\nabla\mathbf{g} = b\,\mathbf{I} + d\,\mathbf{x}\mathbf{x}^T \f$.
 */
template <>
struct data_container<specfem::element::dimension_tag::dim3,
                      specfem::element::medium_tag::elastic,
                      specfem::element::gravity_tag::cowling> {
  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;
  constexpr static auto medium_tag = specfem::element::medium_tag::elastic;
  constexpr static auto gravity_tag = specfem::element::gravity_tag::cowling;

  DATA_CONTAINER(g_over_r, slope_over_r2)
};

/**
 * @brief Cowling gravity coefficient of 3D acoustic elements.
 *
 * Stores \f$ -\rho g / (\kappa r) \f$ (@c factor_over_r); the fluid gravity
 * vector \f$ -\rho g/\kappa\,\hat{\mathbf{r}} \f$ is this value times the
 * position of the GLL point.
 */
template <>
struct data_container<specfem::element::dimension_tag::dim3,
                      specfem::element::medium_tag::acoustic,
                      specfem::element::gravity_tag::cowling> {
  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;
  constexpr static auto medium_tag = specfem::element::medium_tag::acoustic;
  constexpr static auto gravity_tag = specfem::element::gravity_tag::cowling;

  DATA_CONTAINER(factor_over_r)
};

} // namespace specfem::medium_container::gravity
