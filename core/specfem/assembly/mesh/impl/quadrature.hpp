#pragma once

#include "specfem/enums.hpp"
#include "specfem/quadrature.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::assembly::mesh_impl {

/**
 * @brief GLL quadrature points and weights for spectral elements.
 *
 * Stores Gauss-Lobatto-Legendre quadrature data using Kokkos views
 * for device/host access.
 */
template <specfem::element::dimension_tag DimensionTag> struct GLLQuadrature {
  constexpr static auto dimension_tag = DimensionTag;

  using ViewType = Kokkos::View<type_real *, Kokkos::DefaultExecutionSpace>;
  using DViewType = Kokkos::View<type_real **, Kokkos::LayoutRight,
                                 Kokkos::DefaultExecutionSpace>;

  int N;                                ///< Number of GLL points
  ViewType xi;                          ///< Device GLL points on [-1,1]
  ViewType weights;                     ///< Device integration weights
  DViewType hprime;                     ///< Device Lagrange derivative matrix
  DViewType::host_mirror_type h_hprime; ///< Host Lagrange derivative matrix
  ViewType::host_mirror_type h_xi;      ///< Host GLL points
  ViewType::host_mirror_type h_weights; ///< Host weights

  GLLQuadrature() = default;

  /**
   * @brief Store the host rule in assembly-owned host and device views.
   * @param rule Host nodes, weights, and nodal derivatives to transfer.
   */
  explicit GLLQuadrature(const specfem::quadrature::GllRule<type_real> &rule)
      : N(rule.count()), xi("assembly GLL nodes", N),
        weights("assembly GLL weights", N),
        hprime("assembly GLL derivatives", N, N),
        h_hprime(Kokkos::create_mirror_view(hprime)),
        h_xi(Kokkos::create_mirror_view(xi)),
        h_weights(Kokkos::create_mirror_view(weights)) {
    Kokkos::deep_copy(h_xi, rule.nodes());
    Kokkos::deep_copy(h_weights, rule.weights());
    Kokkos::deep_copy(h_hprime, rule.derivatives());
    Kokkos::deep_copy(xi, h_xi);
    Kokkos::deep_copy(weights, h_weights);
    Kokkos::deep_copy(hprime, h_hprime);
  }

  /**
   * @brief Constructor from quadrature object.
   *
   * Copies GLL data from source quadrature to device/host views.
   */
  GLLQuadrature(const specfem::quadrature::quadratures &quadratures)
      : N(quadratures.gll.get_N()), xi(quadratures.gll.get_xi()),
        weights(quadratures.gll.get_w()), hprime(quadratures.gll.get_hprime()),
        h_hprime(quadratures.gll.get_hhprime()),
        h_xi(quadratures.gll.get_hxi()), h_weights(quadratures.gll.get_hw()) {}
};

/**
 * @brief Assembly quadrature wrapper for mesh integration.
 *
 * Inherits GLL quadrature functionality for use in assembly operations.
 */
template <specfem::element::dimension_tag DimensionTag>
struct quadrature
    : public specfem::assembly::mesh_impl::GLLQuadrature<DimensionTag> {
public:
  constexpr static auto dimension_tag = DimensionTag;

  using GLLQuadrature<DimensionTag>::GLLQuadrature;
};

} // namespace specfem::assembly::mesh_impl
