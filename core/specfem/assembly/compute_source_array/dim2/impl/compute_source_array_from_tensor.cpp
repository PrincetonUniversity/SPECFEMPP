#include "compute_source_array_from_tensor.hpp"

#include "specfem/algorithms.hpp"
#include "specfem/assembly/compute_source_array/impl/evaluate_source_basis.hpp"
#include "specfem/assembly/element_types.hpp"
#include "specfem/assembly/jacobian_matrix.hpp"
#include "specfem/assembly/mesh.hpp"
#include "specfem/macros.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/setup.hpp"
#include "specfem/source.hpp"
#include <Kokkos_Core.hpp>

namespace specfem::assembly::compute_source_array_impl {

void compute_source_array_from_tensor_and_element_jacobian(
    const specfem::sources::tensor_source<specfem::element::dimension_tag::dim2>
        &tensor_source,
    const JacobianViewType2D &element_jacobian_matrix,
    const specfem::assembly::mesh_impl::quadrature<
        specfem::element::dimension_tag::dim2> &quadrature,
    Kokkos::View<type_real ***, Kokkos::LayoutRight, Kokkos::HostSpace>
        source_array) {

  using ViewType =
      Kokkos::View<type_real **, Kokkos::LayoutRight, Kokkos::HostSpace>;

  const int ngllx = quadrature.N;
  const int ngllz = quadrature.N;

  // Create quadrature and compute xi/gamma arrays
  auto xi = quadrature.h_xi;
  auto gamma = quadrature.h_xi;

  // Evaluate the Lagrange basis and its reference derivatives at the local
  // source location
  const auto &local_coordinates = tensor_source.get_local_coordinates();
  const auto basis_xi =
      specfem::assembly::compute_source_array_impl::evaluate_source_basis(
          xi, local_coordinates.xi, local_coordinates);
  const auto basis_gamma =
      specfem::assembly::compute_source_array_impl::evaluate_source_basis(
          gamma, local_coordinates.gamma, local_coordinates);
  const auto &hxi_source = basis_xi.values;
  const auto &hpxi_source = basis_xi.derivatives;
  const auto &hgamma_source = basis_gamma.values;
  const auto &hpgamma_source = basis_gamma.derivatives;

  ViewType source_polynomial("source_polynomial", ngllz, ngllx);

  // Use pre-computed jacobian data instead of loading from jacobian_matrix
  for (int iz = 0; iz < ngllz; ++iz) {
    for (int ix = 0; ix < ngllx; ++ix) {
      type_real hlagrange = hxi_source(ix) * hgamma_source(iz);
      source_polynomial(iz, ix) = hlagrange;
    }
  }

  // Store the derivatives in a function object for interpolation
  auto derivatives_source = specfem::algorithms::interpolate_function(
      source_polynomial, element_jacobian_matrix);

  const auto source_tensor = tensor_source.get_source_tensor();

  int ncomponents = source_array.extent(0);

  // Sanity check
  if (ncomponents != source_tensor.extent(0)) {
    KOKKOS_ABORT_WITH_LOCATION(
        "source_array_components and tensor components do not match")
  }

  for (int iz = 0; iz < ngllz; ++iz) {
    for (int ix = 0; ix < ngllx; ++ix) {

      // Compute the derivatives at the source location
      type_real dsrc_dx =
          (hpxi_source(ix) * derivatives_source.xix()) * hgamma_source(iz) +
          hxi_source(ix) * (hpgamma_source(iz) * derivatives_source.gammax());
      type_real dsrc_dz =
          (hpxi_source(ix) * derivatives_source.xiz()) * hgamma_source(iz) +
          hxi_source(ix) * (hpgamma_source(iz) * derivatives_source.gammaz());

      for (int i = 0; i < ncomponents; ++i) {
        source_array(i, iz, ix) =
            source_tensor(i, 0) * dsrc_dx + source_tensor(i, 1) * dsrc_dz;
      }
    }
  }

  return;
}

} // namespace specfem::assembly::compute_source_array_impl

void specfem::assembly::compute_source_array_impl::from_tensor(
    const specfem::sources::tensor_source<specfem::element::dimension_tag::dim2>
        &tensor_source,
    const specfem::assembly::mesh<specfem::element::dimension_tag::dim2> &mesh,
    const specfem::assembly::jacobian_matrix<
        specfem::element::dimension_tag::dim2> &jacobian_matrix,
    Kokkos::View<type_real ***, Kokkos::LayoutRight, Kokkos::HostSpace>
        source_array) {

  const int ngllx = source_array.extent(2);
  const int ngllz = source_array.extent(1);

  specfem::assembly::compute_source_array_impl::JacobianViewType2D
      element_jacobian("element_jacobian", ngllz, ngllx);

  // Extract jacobian data from jacobian_matrix
  for (int iz = 0; iz < ngllz; ++iz) {
    for (int ix = 0; ix < ngllx; ++ix) {
      const specfem::point::index<specfem::element::dimension_tag::dim2> index(
          tensor_source.get_local_coordinates().ispec, iz, ix);
      specfem::assembly::compute_source_array_impl::PointJacobianMatrix2D
          derivatives;
      specfem::assembly::load_on_host(index, jacobian_matrix, derivatives);
      element_jacobian(iz, ix) = derivatives;
    }
  }
  const auto &quadrature =
      static_cast<const specfem::assembly::mesh_impl::quadrature<
          specfem::element::dimension_tag::dim2> &>(mesh);

  specfem::assembly::compute_source_array_impl::
      compute_source_array_from_tensor_and_element_jacobian(
          tensor_source, element_jacobian, quadrature, source_array);

  return;
}
