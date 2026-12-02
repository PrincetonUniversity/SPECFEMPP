#pragma once

#include "specfem/element.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature/basis.hpp"
#include <Kokkos_Core.hpp>
#include <stdexcept>

namespace specfem {
namespace assembly {
namespace receivers_impl {

/**
 * @brief Fill one receiver's interpolation weights in a dim2 element.
 *
 * Writes \f$ l_{ix}(\xi) \, l_{iz}(\gamma) \f$ to `interpolant(iz, ix, ic)` for
 * every component `ic`. Coordinates outside the reference element are
 * extrapolated.
 *
 * @tparam NodeView Host-accessible rank-one node view (see
 * specfem::quadrature::evaluate_basis)
 * @tparam InterpolantView Host-accessible rank-three view indexed
 * `(iz, ix, component)`
 * @param lcoord Receiver location in its element
 * @param nodes Interpolation nodes shared by both axes
 * @param interpolant Output weights, extent `nodes.extent(0)` in each spatial
 * index
 * @throws std::invalid_argument if a local coordinate is not finite or an
 * interpolant spatial extent differs from the node count
 * @throws std::overflow_error if a basis value is too large to represent
 */
template <typename NodeView, typename InterpolantView>
void compute_interpolant(const specfem::point::local_coordinates<
                             specfem::element::dimension_tag::dim2> &lcoord,
                         const NodeView &nodes,
                         const InterpolantView &interpolant) {
  static_assert(InterpolantView::rank() == 3,
                "compute_interpolant: dim2 interpolant must be rank three");
  const auto basis_xi = specfem::quadrature::evaluate_basis(nodes, lcoord.xi);
  const auto basis_gamma =
      specfem::quadrature::evaluate_basis(nodes, lcoord.gamma);

  const int ngll = static_cast<int>(nodes.extent(0));
  if (interpolant.extent(0) != nodes.extent(0) ||
      interpolant.extent(1) != nodes.extent(0)) {
    throw std::invalid_argument(
        "compute_interpolant: interpolant spatial extents must equal the node "
        "count");
  }
  const int ncomponents = static_cast<int>(interpolant.extent(2));
  for (int iz = 0; iz < ngll; ++iz) {
    for (int ix = 0; ix < ngll; ++ix) {
      const auto weight = basis_xi.values(ix) * basis_gamma.values(iz);
      for (int ic = 0; ic < ncomponents; ++ic) {
        interpolant(iz, ix, ic) = weight;
      }
    }
  }
}

/**
 * @brief Fill one receiver's interpolation weights in a dim3 element.
 *
 * Writes \f$ l_{ix}(\xi) \, l_{iy}(\eta) \, l_{iz}(\gamma) \f$ to
 * `interpolant(iz, iy, ix, ic)` for every component `ic`. Coordinates outside
 * the reference element are extrapolated.
 *
 * @tparam NodeView Host-accessible rank-one node view (see
 * specfem::quadrature::evaluate_basis)
 * @tparam InterpolantView Host-accessible rank-four view indexed
 * `(iz, iy, ix, component)`
 * @param lcoord Receiver location in its element
 * @param nodes Interpolation nodes shared by all three axes
 * @param interpolant Output weights, extent `nodes.extent(0)` in each spatial
 * index
 * @throws std::invalid_argument if a local coordinate is not finite or an
 * interpolant spatial extent differs from the node count
 * @throws std::overflow_error if a basis value is too large to represent
 */
template <typename NodeView, typename InterpolantView>
void compute_interpolant(const specfem::point::local_coordinates<
                             specfem::element::dimension_tag::dim3> &lcoord,
                         const NodeView &nodes,
                         const InterpolantView &interpolant) {
  static_assert(InterpolantView::rank() == 4,
                "compute_interpolant: dim3 interpolant must be rank four");
  const auto basis_xi = specfem::quadrature::evaluate_basis(nodes, lcoord.xi);
  const auto basis_eta = specfem::quadrature::evaluate_basis(nodes, lcoord.eta);
  const auto basis_gamma =
      specfem::quadrature::evaluate_basis(nodes, lcoord.gamma);

  const int ngll = static_cast<int>(nodes.extent(0));
  if (interpolant.extent(0) != nodes.extent(0) ||
      interpolant.extent(1) != nodes.extent(0) ||
      interpolant.extent(2) != nodes.extent(0)) {
    throw std::invalid_argument(
        "compute_interpolant: interpolant spatial extents must equal the node "
        "count");
  }
  const int ncomponents = static_cast<int>(interpolant.extent(3));
  for (int iz = 0; iz < ngll; ++iz) {
    for (int iy = 0; iy < ngll; ++iy) {
      for (int ix = 0; ix < ngll; ++ix) {
        const auto weight =
            basis_xi.values(ix) * basis_eta.values(iy) * basis_gamma.values(iz);
        for (int ic = 0; ic < ncomponents; ++ic) {
          interpolant(iz, iy, ix, ic) = weight;
        }
      }
    }
  }
}

} // namespace receivers_impl
} // namespace assembly
} // namespace specfem
