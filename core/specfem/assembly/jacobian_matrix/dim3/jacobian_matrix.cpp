#include "specfem/assembly/jacobian_matrix.hpp"
#include "specfem/datatype.hpp"
#include "specfem/jacobian.hpp"
#include "specfem/mesh.hpp"

#include <cmath>
#include <limits>

specfem::assembly::jacobian_matrix<
    specfem::element::dimension_tag::dim3>::jacobian_matrix(const int nspec,
                                                            const int ngllx,
                                                            const int nglly,
                                                            const int ngllz)
    : nspec(nspec), ngllx(ngllx), nglly(nglly), ngllz(ngllz),
      xix("specfem::assembly::jacobian_matrix::xix", nspec, ngllz, nglly,
          ngllx),
      xiy("specfem::assembly::jacobian_matrix::xiy", nspec, ngllz, nglly,
          ngllx),
      xiz("specfem::assembly::jacobian_matrix::xiz", nspec, ngllz, nglly,
          ngllx),
      etax("specfem::assembly::jacobian_matrix::etax", nspec, ngllz, nglly,
           ngllx),
      etay("specfem::assembly::jacobian_matrix::etay", nspec, ngllz, nglly,
           ngllx),
      etaz("specfem::assembly::jacobian_matrix::etaz", nspec, ngllz, nglly,
           ngllx),
      gammax("specfem::assembly::jacobian_matrix::gammax", nspec, ngllz, nglly,
             ngllx),
      gammay("specfem::assembly::jacobian_matrix::gammay", nspec, ngllz, nglly,
             ngllx),
      gammaz("specfem::assembly::jacobian_matrix::gammaz", nspec, ngllz, nglly,
             ngllx),
      jacobian("specfem::assembly::jacobian_matrix::jacobian", nspec, ngllz,
               nglly, ngllx),
      h_xix(specfem::experimental::layout::create_mirror_view(xix)),
      h_xiy(specfem::experimental::layout::create_mirror_view(xiy)),
      h_xiz(specfem::experimental::layout::create_mirror_view(xiz)),
      h_etax(specfem::experimental::layout::create_mirror_view(etax)),
      h_etay(specfem::experimental::layout::create_mirror_view(etay)),
      h_etaz(specfem::experimental::layout::create_mirror_view(etaz)),
      h_gammax(specfem::experimental::layout::create_mirror_view(gammax)),
      h_gammay(specfem::experimental::layout::create_mirror_view(gammay)),
      h_gammaz(specfem::experimental::layout::create_mirror_view(gammaz)),
      h_jacobian(specfem::experimental::layout::create_mirror_view(jacobian)) {}

template <typename ShapeFunctionView, typename CoordinateView>
void initialize_jacobian_matrix(
    const int nspec, const int ngllz, const int nglly, const int ngllx,
    specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>
        &jacobian_matrix,
    const ShapeFunctionView &shape_derivatives,
    const CoordinateView &coordinates) {

  constexpr static auto dimension_tag = specfem::element::dimension_tag::dim3;

  Kokkos::parallel_for(
      "specfem::assembly::jacobian_matrix::initialize_from_mesh",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({ 0, 0, 0, 0 },
                                             { nspec, ngllz, nglly, ngllx }),
      KOKKOS_LAMBDA(const int ispec, const int iz, const int iy, const int ix) {
        // compute jacobian matrix
        const auto point_jacobian = specfem::jacobian::compute_jacobian(
            Kokkos::subview(coordinates, ispec, Kokkos::ALL(), Kokkos::ALL()),
            Kokkos::subview(shape_derivatives, iz, iy, ix, Kokkos::ALL(),
                            Kokkos::ALL()));

        specfem::assembly::store_on_device(
            specfem::point::index<dimension_tag, false>(ispec, iz, iy, ix),
            jacobian_matrix, point_jacobian);
      });

  Kokkos::fence();
}

void specfem::assembly::jacobian_matrix<
    specfem::element::dimension_tag::dim3>::sync_views() {
  specfem::experimental::layout::deep_copy(xix, h_xix);
  specfem::experimental::layout::deep_copy(xiy, h_xiy);
  specfem::experimental::layout::deep_copy(xiz, h_xiz);
  specfem::experimental::layout::deep_copy(etax, h_etax);
  specfem::experimental::layout::deep_copy(etay, h_etay);
  specfem::experimental::layout::deep_copy(etaz, h_etaz);
  specfem::experimental::layout::deep_copy(gammax, h_gammax);
  specfem::experimental::layout::deep_copy(gammay, h_gammay);
  specfem::experimental::layout::deep_copy(gammaz, h_gammaz);
  specfem::experimental::layout::deep_copy(jacobian, h_jacobian);
}

std::tuple<bool,
           Kokkos::View<std::optional<specfem::assembly::BadJacobianPoint> *,
                        Kokkos::DefaultHostExecutionSpace>>
specfem::assembly::jacobian_matrix<
    specfem::element::dimension_tag::dim3>::check_small_jacobian() const {
  constexpr type_real relative_tolerance = 1.0e-6;
  const int points_per_element = ngllx * nglly * ngllz;

  Kokkos::View<std::optional<specfem::assembly::BadJacobianPoint> *,
               Kokkos::DefaultHostExecutionSpace>
      bad_points("specfem::assembly::jacobian_matrix::small", nspec);

  bool found = false;
  Kokkos::parallel_reduce(
      "specfem::assembly::jacobian_matrix::check_small_jacobian",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, nspec),
      [=, *this](const int ispec, bool &local_found) {
        bad_points(ispec) = std::nullopt;
        type_real minimum = std::numeric_limits<type_real>::max();
        type_real absolute_sum = 0;
        int minimum_ix = 0;
        int minimum_iy = 0;
        int minimum_iz = 0;
        bool finite = true;

        for (int iz = 0; iz < ngllz; ++iz) {
          for (int iy = 0; iy < nglly; ++iy) {
            for (int ix = 0; ix < ngllx; ++ix) {
              const type_real value = h_jacobian(ispec, iz, iy, ix);
              if (!std::isfinite(value)) {
                if (finite) {
                  minimum = value;
                  minimum_ix = ix;
                  minimum_iy = iy;
                  minimum_iz = iz;
                }
                finite = false;
                continue;
              }
              absolute_sum += std::abs(value);
              if (finite && value < minimum) {
                minimum = value;
                minimum_ix = ix;
                minimum_iy = iy;
                minimum_iz = iz;
              }
            }
          }
        }

        const type_real scale = absolute_sum / points_per_element;
        const bool invalid = !finite || scale <= 0 || minimum <= 0 ||
                             minimum < relative_tolerance * scale;
        if (invalid) {
          local_found = true;
          bad_points(ispec) =
              specfem::assembly::BadJacobianPoint{ minimum, scale, minimum_ix,
                                                   minimum_iy, minimum_iz };
        }
      },
      Kokkos::LOr<bool>(found));

  return std::make_tuple(found, bad_points);
}

specfem::assembly::jacobian_matrix<specfem::element::dimension_tag::dim3>::
    jacobian_matrix(const specfem::assembly::mesh<dimension_tag> &assembly_mesh)
    : nspec(assembly_mesh.nspec), ngllx(assembly_mesh.element_grid.ngllx),
      nglly(assembly_mesh.element_grid.nglly),
      ngllz(assembly_mesh.element_grid.ngllz),
      xix("specfem::assembly::jacobian_matrix::xix", assembly_mesh.nspec,
          assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
          assembly_mesh.element_grid.ngllx),
      xiy("specfem::assembly::jacobian_matrix::xiy", assembly_mesh.nspec,
          assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
          assembly_mesh.element_grid.ngllx),
      xiz("specfem::assembly::jacobian_matrix::xiz", assembly_mesh.nspec,
          assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
          assembly_mesh.element_grid.ngllx),
      etax("specfem::assembly::jacobian_matrix::etax", assembly_mesh.nspec,
           assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
           assembly_mesh.element_grid.ngllx),
      etay("specfem::assembly::jacobian_matrix::etay", assembly_mesh.nspec,
           assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
           assembly_mesh.element_grid.ngllx),
      etaz("specfem::assembly::jacobian_matrix::etaz", assembly_mesh.nspec,
           assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
           assembly_mesh.element_grid.ngllx),
      gammax("specfem::assembly::jacobian_matrix::gammax", assembly_mesh.nspec,
             assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
             assembly_mesh.element_grid.ngllx),
      gammay("specfem::assembly::jacobian_matrix::gammay", assembly_mesh.nspec,
             assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
             assembly_mesh.element_grid.ngllx),
      gammaz("specfem::assembly::jacobian_matrix::gammaz", assembly_mesh.nspec,
             assembly_mesh.element_grid.ngllz, assembly_mesh.element_grid.nglly,
             assembly_mesh.element_grid.ngllx),
      jacobian("specfem::assembly::jacobian_matrix::jacobian",
               assembly_mesh.nspec, assembly_mesh.element_grid.ngllz,
               assembly_mesh.element_grid.nglly,
               assembly_mesh.element_grid.ngllx),
      h_xix(specfem::experimental::layout::create_mirror_view(xix)),
      h_xiy(specfem::experimental::layout::create_mirror_view(xiy)),
      h_xiz(specfem::experimental::layout::create_mirror_view(xiz)),
      h_etax(specfem::experimental::layout::create_mirror_view(etax)),
      h_etay(specfem::experimental::layout::create_mirror_view(etay)),
      h_etaz(specfem::experimental::layout::create_mirror_view(etaz)),
      h_gammax(specfem::experimental::layout::create_mirror_view(gammax)),
      h_gammay(specfem::experimental::layout::create_mirror_view(gammay)),
      h_gammaz(specfem::experimental::layout::create_mirror_view(gammaz)),
      h_jacobian(specfem::experimental::layout::create_mirror_view(jacobian)) {

  nspec = assembly_mesh.nspec;
  ngllx = assembly_mesh.element_grid.ngllx;
  nglly = assembly_mesh.element_grid.nglly;
  ngllz = assembly_mesh.element_grid.ngllz;

  const auto &shape_derivatives = assembly_mesh.dshape3D;
  const auto &coordinates = assembly_mesh.control_node_coordinates;

  initialize_jacobian_matrix(nspec, ngllz, nglly, ngllx, *this,
                             shape_derivatives, coordinates);

  specfem::experimental::layout::deep_copy(h_xix, xix);
  specfem::experimental::layout::deep_copy(h_xiy, xiy);
  specfem::experimental::layout::deep_copy(h_xiz, xiz);
  specfem::experimental::layout::deep_copy(h_etax, etax);
  specfem::experimental::layout::deep_copy(h_etay, etay);
  specfem::experimental::layout::deep_copy(h_etaz, etaz);
  specfem::experimental::layout::deep_copy(h_gammax, gammax);
  specfem::experimental::layout::deep_copy(h_gammay, gammay);
  specfem::experimental::layout::deep_copy(h_gammaz, gammaz);
  specfem::experimental::layout::deep_copy(h_jacobian, jacobian);
  return;
}
