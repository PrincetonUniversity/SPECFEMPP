#include "specfem/algorithms.hpp"
#include "specfem/assembly/assembly.hpp"
#include "specfem/chunk_element.hpp"
#include "specfem/compute/impl/compute_coupling.hpp"
#include "specfem/compute/impl/compute_coupling.tpp"
#include "specfem/compute/impl/stiffness_kernels.hpp"
#include "specfem/compute/initialize_mass_matrix.hpp"
#include "specfem/element.hpp"
#include "specfem/element_connections.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/enums.hpp"
#include "specfem/execution.hpp"
#include "specfem/io.hpp"
#include "specfem/medium_physics.hpp"
#include "specfem/mesh.hpp"
#include "specfem/mesh_entity.hpp"
#include "specfem/parallel_configuration.hpp"
#include "specfem/point.hpp"
#include "specfem/quadrature.hpp"
#include "specfem/tags.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

namespace specfem::compute::cowling_gravity_test_impl {

constexpr auto dim3_tag = specfem::element::dimension_tag::dim3;
constexpr auto elastic_tag = specfem::element::medium_tag::elastic;
constexpr auto acoustic_tag = specfem::element::medium_tag::acoustic;
constexpr auto forward_tag = specfem::simulation::field_type::forward;
constexpr int NGLL = 5;

constexpr const char *database_path =
    "data/dim3_globe/GlobalSmallMesh/DATABASES_MPI/"
    "proc000000_specfempp_database.bin";

using AssemblyType = specfem::assembly::assembly<dim3_tag>;
using HostField = Kokkos::View<type_real **, Kokkos::LayoutLeft,
                               Kokkos::DefaultHostExecutionSpace>;

std::unique_ptr<AssemblyType> build_globe_assembly(const bool gravity,
                                                   const bool anisotropic) {
  auto mesh = specfem::io::read_globe_mesh(database_path,
                                           specfem::attenuation::Setup{});
  mesh.globe.model_config.gravity = gravity;
  if (anisotropic) {
    mesh.globe.model_config.model_name = "1D_transversely_isotropic_prem";
    mesh.globe.model_verification.codes.clear();
    mesh.globe.model_verification.flags.clear();
    for (int i = 0; i < mesh.nspec; ++i) {
      if (mesh.globe.element_context[i].region ==
          specfem::element::region_tag::crust_mantle) {
        mesh.tags.tags_container(i).property_tag =
            specfem::element::property_tag::anisotropic;
      }
    }
  }
  const specfem::quadrature::quadratures quadrature(
      specfem::quadrature::gll::gll{});
  std::vector<std::shared_ptr<specfem::sources::source<dim3_tag>>> sources;
  return std::make_unique<AssemblyType>(
      mesh, quadrature, sources,
      std::vector<std::shared_ptr<specfem::receivers::receiver<dim3_tag>>>{},
      std::vector<specfem::enums::wavefield>{}, 0.0, 0.1, 1, 1, 1,
      specfem::simulation::type::forward, false, nullptr);
}

template <specfem::element::medium_tag MediumTag>
void fill_smooth_field(const AssemblyType &assembly,
                       const bool fill_velocity = false,
                       const bool fill_acceleration = false) {
  const auto &field =
      assembly.fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<MediumTag>();
  const auto h_disp = field_impl.get_host_field();
  const auto h_vel = field_impl.get_host_field_dot();
  const auto h_acc = field_impl.get_host_field_dot_dot();
  const int nglob = static_cast<int>(h_disp.extent(0));
  const int ncomp = static_cast<int>(h_disp.extent(1));

  for (int i = 0; i < nglob; ++i) {
    for (int c = 0; c < ncomp; ++c) {
      const double phase = 0.017 * static_cast<double>(i + 1) +
                           0.73 * static_cast<double>(c + 1);
      h_disp(i, c) =
          static_cast<type_real>(std::sin(phase) + 0.3 * std::cos(2.3 * phase));
      h_vel(i, c) =
          fill_velocity
              ? static_cast<type_real>(0.5 * std::cos(1.4 * phase) - 0.2)
              : static_cast<type_real>(0);
      h_acc(i, c) =
          fill_acceleration
              ? static_cast<type_real>(-0.4 * std::sin(1.9 * phase) + 0.15)
              : static_cast<type_real>(0);
    }
  }

  Kokkos::deep_copy(field_impl.get_field(), h_disp);
  Kokkos::deep_copy(field_impl.get_field_dot(), h_vel);
  Kokkos::deep_copy(field_impl.get_field_dot_dot(), h_acc);
}

template <specfem::element::medium_tag MediumTag>
void zero_acceleration(const AssemblyType &assembly) {
  const auto &field =
      assembly.fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<MediumTag>();
  Kokkos::deep_copy(field_impl.get_field_dot_dot(), static_cast<type_real>(0));
}

template <specfem::element::medium_tag MediumTag>
HostField copy_acceleration(const AssemblyType &assembly) {
  const auto &field =
      assembly.fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<MediumTag>();
  const auto d_acc = field_impl.get_field_dot_dot();
  HostField host("host_acc", d_acc.extent(0), d_acc.extent(1));
  Kokkos::deep_copy(host, d_acc);
  return host;
}

template <template <int, typename, specfem::element::gravity_tag> class Kernel,
          typename Tags>
int run_stiffness_kernel(const AssemblyType &assembly) {
  const auto elements = assembly.element_types.get_elements_on_device(
      Tags::medium_tag, Tags::property_tag, Tags::attenuation_tag,
      Tags::boundary_tag, Tags::mpi_tag);
  const int nelements = elements.extent(0);
  if (nelements == 0) {
    return 0;
  }

  auto launch = [&]<specfem::element::gravity_tag GravityTag>() {
    using KernelType = Kernel<NGLL, Tags, GravityTag>;
    specfem::mesh_entity::element_grid<dim3_tag,
                                       specfem::mesh_entity::Grid<NGLL>>
        element_grid{};
    specfem::execution::ChunkedDomainIterator chunk(
        typename KernelType::ParallelConfig(), elements, element_grid);
    const int scratch_level =
        KernelType::shmem_size() <= chunk.scratch_size_max(0) ? 0 : 1;
    KernelType{ assembly, 0, scratch_level }(chunk.set_scratch_size(
        scratch_level, Kokkos::PerTeam(KernelType::shmem_size())));
  };

  if (assembly.gravity.is_enabled()) {
    launch.template operator()<specfem::element::gravity_tag::cowling>();
  } else {
    launch.template operator()<specfem::element::gravity_tag::none>();
  }
  Kokkos::fence();
  return nelements;
}

// Computes the physical gradient d(f)/dx_j (j=0,1,2) for a scalar GLL array
// values[iz][iy][ix] on one element using host quadrature and Jacobian data.
std::array<double, 3>
host_physical_gradient(const AssemblyType &assembly, const int ispec,
                       const int iz, const int iy, const int ix,
                       const double (&values)[NGLL][NGLL][NGLL]) {
  const auto &hprime = assembly.mesh.h_hprime;

  double df_dxi = 0.0;
  double df_deta = 0.0;
  double df_dgamma = 0.0;
  for (int l = 0; l < NGLL; ++l) {
    df_dxi += static_cast<double>(hprime(ix, l)) * values[iz][iy][l];
    df_deta += static_cast<double>(hprime(iy, l)) * values[iz][l][ix];
    df_dgamma += static_cast<double>(hprime(iz, l)) * values[l][iy][ix];
  }

  specfem::point::jacobian_matrix<dim3_tag, true, false> J;
  specfem::assembly::load_on_host(
      specfem::point::index<dim3_tag, false>(ispec, iz, iy, ix),
      assembly.jacobian_matrix, J);

  return { df_dxi * static_cast<double>(J.xix()) +
               df_deta * static_cast<double>(J.etax()) +
               df_dgamma * static_cast<double>(J.gammax()),
           df_dxi * static_cast<double>(J.xiy()) +
               df_deta * static_cast<double>(J.etay()) +
               df_dgamma * static_cast<double>(J.gammay()),
           df_dxi * static_cast<double>(J.xiz()) +
               df_deta * static_cast<double>(J.etaz()) +
               df_dgamma * static_cast<double>(J.gammaz()) };
}

double relative_l2_error(const HostField &actual, const HostField &expected) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (int i = 0; i < static_cast<int>(expected.extent(0)); ++i) {
    for (int c = 0; c < static_cast<int>(expected.extent(1)); ++c) {
      const double d = static_cast<double>(actual(i, c)) -
                       static_cast<double>(expected(i, c));
      const double r = static_cast<double>(expected(i, c));
      diff_sq += d * d;
      ref_sq += r * r;
    }
  }
  return ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
}

double field_l2_norm(const HostField &f) {
  double sq = 0.0;
  for (int i = 0; i < static_cast<int>(f.extent(0)); ++i) {
    for (int c = 0; c < static_cast<int>(f.extent(1)); ++c) {
      const double v = static_cast<double>(f(i, c));
      sq += v * v;
    }
  }
  return std::sqrt(sq);
}

HostField subtract_fields(const HostField &a, const HostField &b) {
  HostField out("diff", a.extent(0), a.extent(1));
  for (int i = 0; i < static_cast<int>(a.extent(0)); ++i) {
    for (int c = 0; c < static_cast<int>(a.extent(1)); ++c) {
      out(i, c) = a(i, c) - b(i, c);
    }
  }
  return out;
}

TEST(Dim3CowlingGravity, AcousticMassMatrixScaledByDensity) {
  auto nograv = build_globe_assembly(false, false);
  auto grav = build_globe_assembly(true, false);

  using ElasticMassInner =
      specfem::tags::Tags<dim3_tag, forward_tag, elastic_tag,
                          specfem::element::mpi_tag::inner>;
  using ElasticMassOuter =
      specfem::tags::Tags<dim3_tag, forward_tag, elastic_tag,
                          specfem::element::mpi_tag::outer>;
  using AcousticMassInner =
      specfem::tags::Tags<dim3_tag, forward_tag, acoustic_tag,
                          specfem::element::mpi_tag::inner>;
  using AcousticMassOuter =
      specfem::tags::Tags<dim3_tag, forward_tag, acoustic_tag,
                          specfem::element::mpi_tag::outer>;

  specfem::compute::compute_mass_matrix<NGLL, ElasticMassInner>(*nograv, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, ElasticMassOuter>(*nograv, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, AcousticMassInner>(*nograv, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, AcousticMassOuter>(*nograv, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, ElasticMassInner>(*grav, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, ElasticMassOuter>(*grav, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, AcousticMassInner>(*grav, 0.1);
  specfem::compute::compute_mass_matrix<NGLL, AcousticMassOuter>(*grav, 0.1);
  Kokkos::fence();

  const auto &e_no_c =
      nograv->fields.template get_simulation_field<forward_tag>()
          .template get_field<elastic_tag>();
  const auto &e_gr_c = grav->fields.template get_simulation_field<forward_tag>()
                           .template get_field<elastic_tag>();
  const auto h_e_no = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), e_no_c.get_mass_inverse());
  const auto h_e_gr = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), e_gr_c.get_mass_inverse());
  ASSERT_EQ(h_e_no.extent(0), h_e_gr.extent(0));
  ASSERT_GT(h_e_no.extent(0), 0);
  for (int i = 0; i < static_cast<int>(h_e_no.extent(0)); ++i) {
    for (int c = 0; c < static_cast<int>(h_e_no.extent(1)); ++c) {
      EXPECT_DOUBLE_EQ(h_e_no(i, c), h_e_gr(i, c));
    }
  }

  // Build host reference for acoustic mass matrix with and without gravity.
  const auto &a_field =
      grav->fields.template get_simulation_field<forward_tag>();
  const auto &a_no_c =
      nograv->fields.template get_simulation_field<forward_tag>()
          .template get_field<acoustic_tag>();
  const auto &a_gr_c = a_field.template get_field<acoustic_tag>();
  const auto h_a_no = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), a_no_c.get_mass_inverse());
  const auto h_a_gr = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), a_gr_c.get_mass_inverse());
  ASSERT_GT(h_a_gr.extent(0), 0);

  std::vector<double> ref_nograv(h_a_gr.extent(0), 0.0);
  std::vector<double> ref_grav(h_a_gr.extent(0), 0.0);

  const auto &w = grav->mesh.h_weights;

  using PointProp = specfem::point::properties<
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic, false>>;
  const auto elements = grav->element_types.get_elements_on_host(
      acoustic_tag, specfem::element::property_tag::isotropic);
  ASSERT_GT(elements.extent(0), 0);
  for (int e = 0; e < static_cast<int>(elements.extent(0)); ++e) {
    const int ispec = elements(e);
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const specfem::point::index<dim3_tag, false> idx(ispec, iz, iy, ix);
          specfem::point::jacobian_matrix<dim3_tag, true, false> J;
          specfem::assembly::load_on_host(idx, grav->jacobian_matrix, J);
          PointProp prop;
          specfem::assembly::load_on_host(idx, grav->properties, prop);
          const double wj =
              static_cast<double>(w(ix)) * static_cast<double>(w(iy)) *
              static_cast<double>(w(iz)) * static_cast<double>(J.jacobian());
          const int iglob =
              a_field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);
          ref_nograv[iglob] += wj / static_cast<double>(prop.kappa());
          ref_grav[iglob] += wj * static_cast<double>(prop.rho()) /
                             static_cast<double>(prop.kappa());
        }
      }
    }
  }

  const double tol = std::is_same_v<type_real, double> ? 1.e-12 : 1.e-5;
  for (std::size_t i = 0; i < ref_grav.size(); ++i) {
    ASSERT_GT(ref_nograv[i], 0.0);
    ASSERT_GT(ref_grav[i], 1000.0 * ref_nograv[i]);
    EXPECT_NEAR(h_a_no(i, 0), ref_nograv[i], tol * ref_nograv[i]);
    EXPECT_NEAR(h_a_gr(i, 0), ref_grav[i], tol * ref_grav[i]);
  }
}

template <specfem::element::property_tag PropertyTag>
void check_solid_stiffness(const bool anisotropic) {
  auto nograv = build_globe_assembly(false, anisotropic);
  auto grav = build_globe_assembly(true, anisotropic);

  fill_smooth_field<elastic_tag>(*nograv);
  fill_smooth_field<elastic_tag>(*grav);

  using TagsInner =
      specfem::tags::Tags<dim3_tag, elastic_tag, PropertyTag,
                          specfem::element::attenuation_tag::none,
                          specfem::element::boundary_tag::none, forward_tag,
                          specfem::element::mpi_tag::inner>;
  using TagsOuter =
      specfem::tags::Tags<dim3_tag, elastic_tag, PropertyTag,
                          specfem::element::attenuation_tag::none,
                          specfem::element::boundary_tag::none, forward_tag,
                          specfem::element::mpi_tag::outer>;

  zero_acceleration<elastic_tag>(*nograv);
  const int n_no =
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsInner>(
          *nograv) +
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsOuter>(
          *nograv);
  ASSERT_GT(n_no, 0);
  const auto acc_nograv_gather = copy_acceleration<elastic_tag>(*nograv);

  zero_acceleration<elastic_tag>(*nograv);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsInner>(
      *nograv);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsOuter>(
      *nograv);
  const auto acc_nograv_scatter = copy_acceleration<elastic_tag>(*nograv);

  zero_acceleration<elastic_tag>(*grav);
  const int n_gr =
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsInner>(
          *grav) +
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsOuter>(
          *grav);
  ASSERT_EQ(n_gr, n_no);
  const auto acc_grav_gather = copy_acceleration<elastic_tag>(*grav);

  zero_acceleration<elastic_tag>(*grav);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsInner>(
      *grav);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsOuter>(
      *grav);
  const auto acc_grav_scatter = copy_acceleration<elastic_tag>(*grav);

  const double tol = std::is_same_v<type_real, double> ? 1.e-12 : 2.e-5;
  EXPECT_LT(relative_l2_error(acc_nograv_gather, acc_nograv_scatter), tol);
  EXPECT_LT(relative_l2_error(acc_grav_gather, acc_grav_scatter), tol);

  // Compute independent host reference for pure Cowling gravity contribution:
  // delta_F_a = -integral(grad(phi_a) : G(s, rho*g)) + integral(phi_a * H*s)
  const auto &field = grav->fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<elastic_tag>();
  const auto h_disp = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), field_impl.get_field());
  const auto h_g = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), grav->gravity.solid_density_gravity);
  const auto h_H = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), grav->gravity.solid_density_gravity_gradient);

  HostField ref_delta("ref_delta", h_disp.extent(0), 3);
  Kokkos::deep_copy(ref_delta, static_cast<type_real>(0));

  const auto &w = grav->mesh.h_weights;
  const auto &hprime = grav->mesh.h_hprime;

  std::vector<int> element_ids;
  for (const auto mpi_t :
       { specfem::element::mpi_tag::inner, specfem::element::mpi_tag::outer }) {
    const auto part = grav->element_types.get_elements_on_host(
        elastic_tag, PropertyTag, specfem::element::attenuation_tag::none,
        specfem::element::boundary_tag::none, mpi_t);
    for (int e = 0; e < static_cast<int>(part.extent(0)); ++e) {
      element_ids.push_back(part(e));
    }
  }
  ASSERT_EQ(static_cast<int>(element_ids.size()), n_gr);

  for (const int ispec : element_ids) {
    // Precompute F(iz,iy,ix, comp, ref_dir) = J * T_grav(comp, phys) *
    // dxi_ref/dx_phys where T_grav(i, j) = G_ji = (s.g) delta_ij - s_j g_i
    // (wait: check G): T(0,0) = sy*gy + sz*gz, T(0,1) = -sy*gx, T(1,0) =
    // -sx*gy, etc.
    double F[NGLL][NGLL][NGLL][3][3];
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, elastic_tag>(ispec, iz, iy, ix);
          const double sx = static_cast<double>(h_disp(iglob, 0));
          const double sy = static_cast<double>(h_disp(iglob, 1));
          const double sz = static_cast<double>(h_disp(iglob, 2));
          const double gx = static_cast<double>(h_g(iglob, 0));
          const double gy = static_cast<double>(h_g(iglob, 1));
          const double gz = static_cast<double>(h_g(iglob, 2));

          const double T[3][3] = { { sy * gy + sz * gz, -sy * gx, -sz * gx },
                                   { -sx * gy, sx * gx + sz * gz, -sz * gy },
                                   { -sx * gz, -sy * gz, sx * gx + sy * gy } };

          specfem::point::jacobian_matrix<dim3_tag, true, false> J;
          specfem::assembly::load_on_host(
              specfem::point::index<dim3_tag, false>(ispec, iz, iy, ix),
              grav->jacobian_matrix, J);
          const double detJ = static_cast<double>(J.jacobian());
          const double Jmat[3][3] = {
            { static_cast<double>(J.xix()), static_cast<double>(J.etax()),
              static_cast<double>(J.gammax()) },
            { static_cast<double>(J.xiy()), static_cast<double>(J.etay()),
              static_cast<double>(J.gammay()) },
            { static_cast<double>(J.xiz()), static_cast<double>(J.etaz()),
              static_cast<double>(J.gammaz()) }
          };

          for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) {
              F[iz][iy][ix][c][r] =
                  detJ * (T[c][0] * Jmat[0][r] + T[c][1] * Jmat[1][r] +
                          T[c][2] * Jmat[2][r]);
            }
          }

          // Pass-2 body force: +w * detJ * (H . s)
          const double wj = static_cast<double>(w(ix)) *
                            static_cast<double>(w(iy)) *
                            static_cast<double>(w(iz)) * detJ;
          const double hxx = static_cast<double>(h_H(iglob, 0));
          const double hyy = static_cast<double>(h_H(iglob, 1));
          const double hzz = static_cast<double>(h_H(iglob, 2));
          const double hxy = static_cast<double>(h_H(iglob, 3));
          const double hxz = static_cast<double>(h_H(iglob, 4));
          const double hyz = static_cast<double>(h_H(iglob, 5));
          ref_delta(iglob, 0) +=
              static_cast<type_real>(wj * (sx * hxx + sy * hxy + sz * hxz));
          ref_delta(iglob, 1) +=
              static_cast<type_real>(wj * (sx * hxy + sy * hyy + sz * hyz));
          ref_delta(iglob, 2) +=
              static_cast<type_real>(wj * (sx * hxz + sy * hyz + sz * hzz));
        }
      }
    }

    // Pass-1 divergence: -sum_l w * hprime(l, i) * F
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, elastic_tag>(ispec, iz, iy, ix);
          for (int c = 0; c < 3; ++c) {
            double s_xi = 0.0;
            double s_eta = 0.0;
            double s_gamma = 0.0;
            for (int l = 0; l < NGLL; ++l) {
              s_xi += static_cast<double>(w(l)) *
                      static_cast<double>(hprime(l, ix)) * F[iz][iy][l][c][0];
              s_eta += static_cast<double>(w(l)) *
                       static_cast<double>(hprime(l, iy)) * F[iz][l][ix][c][1];
              s_gamma += static_cast<double>(w(l)) *
                         static_cast<double>(hprime(l, iz)) *
                         F[l][iy][ix][c][2];
            }
            const double div_c =
                static_cast<double>(w(iy)) * static_cast<double>(w(iz)) * s_xi +
                static_cast<double>(w(ix)) * static_cast<double>(w(iz)) *
                    s_eta +
                static_cast<double>(w(ix)) * static_cast<double>(w(iy)) *
                    s_gamma;
            ref_delta(iglob, c) -= static_cast<type_real>(div_c);
          }
        }
      }
    }
  }

  const auto actual_delta = subtract_fields(acc_grav_gather, acc_nograv_gather);
  ASSERT_GT(field_l2_norm(ref_delta), 0.0);
  // Gravity delta is ~O(1e-4) of elastic stiffness, so allow cancellation slack
  // in float precision while remaining strict in double precision.
  const double delta_tol = std::is_same_v<type_real, double> ? 1.e-8 : 5.e-2;
  EXPECT_LT(relative_l2_error(actual_delta, ref_delta), delta_tol);
}

TEST(Dim3CowlingGravity, SolidIsotropicStiffnessGatherScatterAndReference) {
  check_solid_stiffness<specfem::element::property_tag::isotropic>(false);
}

TEST(Dim3CowlingGravity, SolidAnisotropicStiffnessGatherScatterAndReference) {
  check_solid_stiffness<specfem::element::property_tag::anisotropic>(true);
}

TEST(Dim3CowlingGravity, FluidStiffnessGatherScatterAndReference) {
  auto nograv = build_globe_assembly(false, false);
  auto grav = build_globe_assembly(true, false);

  fill_smooth_field<acoustic_tag>(*nograv);
  fill_smooth_field<acoustic_tag>(*grav);

  using TagsInner =
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::none,
                          specfem::element::boundary_tag::none, forward_tag,
                          specfem::element::mpi_tag::inner>;
  using TagsOuter =
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::none,
                          specfem::element::boundary_tag::none, forward_tag,
                          specfem::element::mpi_tag::outer>;

  zero_acceleration<acoustic_tag>(*nograv);
  run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsInner>(
      *nograv);
  run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsOuter>(
      *nograv);
  const auto acc_nograv = copy_acceleration<acoustic_tag>(*nograv);

  zero_acceleration<acoustic_tag>(*grav);
  const int n_gr =
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsInner>(
          *grav) +
      run_stiffness_kernel<specfem::compute::impl::gather_kernel, TagsOuter>(
          *grav);
  ASSERT_GT(n_gr, 0);
  const auto acc_grav_gather = copy_acceleration<acoustic_tag>(*grav);

  zero_acceleration<acoustic_tag>(*grav);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsInner>(
      *grav);
  run_stiffness_kernel<specfem::compute::impl::scatter_kernel, TagsOuter>(
      *grav);
  const auto acc_grav_scatter = copy_acceleration<acoustic_tag>(*grav);

  const double tol = std::is_same_v<type_real, double> ? 1.e-11 : 5.e-5;
  EXPECT_LT(relative_l2_error(acc_grav_gather, acc_grav_scatter), tol);
  EXPECT_GT(relative_l2_error(acc_grav_gather, acc_nograv), 0.5);

  // Direct host reference for Cowling acoustic stiffness:
  // F_a = -integral(grad(phi_a) . grad(chi)) + integral(phi_a * (grad(chi) .
  // v))
  const auto &field = grav->fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<acoustic_tag>();
  const auto h_chi = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), field_impl.get_field());
  const auto h_v = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), grav->gravity.fluid_gravity_vector);

  HostField ref_acc("ref_fluid_acc", h_chi.extent(0), 1);
  Kokkos::deep_copy(ref_acc, static_cast<type_real>(0));

  const auto &w = grav->mesh.h_weights;
  const auto &hprime = grav->mesh.h_hprime;

  std::vector<int> element_ids;
  for (const auto mpi_t :
       { specfem::element::mpi_tag::inner, specfem::element::mpi_tag::outer }) {
    const auto part = grav->element_types.get_elements_on_host(
        acoustic_tag, specfem::element::property_tag::isotropic,
        specfem::element::attenuation_tag::none,
        specfem::element::boundary_tag::none, mpi_t);
    for (int e = 0; e < static_cast<int>(part.extent(0)); ++e) {
      element_ids.push_back(part(e));
    }
  }
  ASSERT_EQ(static_cast<int>(element_ids.size()), n_gr);

  for (const int ispec : element_ids) {
    double chi_elem[NGLL][NGLL][NGLL];
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);
          chi_elem[iz][iy][ix] = static_cast<double>(h_chi(iglob, 0));
        }
      }
    }

    double F[NGLL][NGLL][NGLL][3];
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);
          const auto grad =
              host_physical_gradient(*grav, ispec, iz, iy, ix, chi_elem);
          specfem::point::jacobian_matrix<dim3_tag, true, false> J;
          specfem::assembly::load_on_host(
              specfem::point::index<dim3_tag, false>(ispec, iz, iy, ix),
              grav->jacobian_matrix, J);
          const double detJ = static_cast<double>(J.jacobian());
          F[iz][iy][ix][0] = detJ * (grad[0] * static_cast<double>(J.xix()) +
                                     grad[1] * static_cast<double>(J.xiy()) +
                                     grad[2] * static_cast<double>(J.xiz()));
          F[iz][iy][ix][1] = detJ * (grad[0] * static_cast<double>(J.etax()) +
                                     grad[1] * static_cast<double>(J.etay()) +
                                     grad[2] * static_cast<double>(J.etaz()));
          F[iz][iy][ix][2] = detJ * (grad[0] * static_cast<double>(J.gammax()) +
                                     grad[1] * static_cast<double>(J.gammay()) +
                                     grad[2] * static_cast<double>(J.gammaz()));

          const double wj = static_cast<double>(w(ix)) *
                            static_cast<double>(w(iy)) *
                            static_cast<double>(w(iz)) * detJ;
          const double grad_dot_v =
              grad[0] * static_cast<double>(h_v(iglob, 0)) +
              grad[1] * static_cast<double>(h_v(iglob, 1)) +
              grad[2] * static_cast<double>(h_v(iglob, 2));
          ref_acc(iglob, 0) += static_cast<type_real>(wj * grad_dot_v);
        }
      }
    }

    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);
          double s_xi = 0.0;
          double s_eta = 0.0;
          double s_gamma = 0.0;
          for (int l = 0; l < NGLL; ++l) {
            s_xi += static_cast<double>(w(l)) *
                    static_cast<double>(hprime(l, ix)) * F[iz][iy][l][0];
            s_eta += static_cast<double>(w(l)) *
                     static_cast<double>(hprime(l, iy)) * F[iz][l][ix][1];
            s_gamma += static_cast<double>(w(l)) *
                       static_cast<double>(hprime(l, iz)) * F[l][iy][ix][2];
          }
          const double div_val =
              static_cast<double>(w(iy)) * static_cast<double>(w(iz)) * s_xi +
              static_cast<double>(w(ix)) * static_cast<double>(w(iz)) * s_eta +
              static_cast<double>(w(ix)) * static_cast<double>(w(iy)) * s_gamma;
          ref_acc(iglob, 0) -= static_cast<type_real>(div_val);
        }
      }
    }
  }

  ASSERT_GT(field_l2_norm(ref_acc), 0.0);
  EXPECT_LT(relative_l2_error(acc_grav_gather, ref_acc), tol);
  EXPECT_LT(relative_l2_error(acc_grav_scatter, ref_acc), tol);
}

using WavefieldHostView =
    Kokkos::View<type_real *****, Kokkos::LayoutRight, Kokkos::HostSpace>;

WavefieldHostView
eval_acoustic_wavefield(const AssemblyType &assembly,
                        const specfem::enums::wavefield wavefield_type,
                        const int n_eval_elements) {
  using Tags =
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic, false>;
  using no_simd = specfem::datatype::simd<type_real, false>;
  using ParallelConfig = specfem::parallel_configuration::chunk_config<
      dim3_tag, 1, 1, 1, 1, no_simd, Kokkos::DefaultExecutionSpace>;
  using ChunkDisp = specfem::chunk_element::displacement<1, NGLL, dim3_tag,
                                                         acoustic_tag, false>;
  using ChunkVel =
      specfem::chunk_element::velocity<1, NGLL, dim3_tag, acoustic_tag, false>;
  using ChunkAcc = specfem::chunk_element::acceleration<1, NGLL, dim3_tag,
                                                        acoustic_tag, false>;
  using QuadType = specfem::quadrature::lagrange_derivative<
      NGLL, dim3_tag, Kokkos::DefaultExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  const auto all_elements = assembly.element_types.get_elements_on_host(
      acoustic_tag, specfem::element::property_tag::isotropic);
  const int count =
      std::min(n_eval_elements, static_cast<int>(all_elements.extent(0)));
  Kokkos::View<int *, Kokkos::HostSpace> h_elements("h_eval_elems", count);
  for (int i = 0; i < count; ++i) {
    h_elements(i) = all_elements(i);
  }
  Kokkos::View<int *, Kokkos::DefaultExecutionSpace> elements("eval_elems",
                                                              count);
  Kokkos::deep_copy(elements, h_elements);

  const int ncomp =
      (wavefield_type == specfem::enums::wavefield::pressure) ? 1 : 3;
  Kokkos::View<type_real *****, Kokkos::LayoutRight,
               Kokkos::DefaultExecutionSpace>
      d_out("wf_out", count, NGLL, NGLL, NGLL, ncomp);

  specfem::mesh_entity::element_grid<dim3_tag, specfem::mesh_entity::Grid<NGLL>>
      element_grid{};
  specfem::execution::ChunkedDomainIterator chunk(ParallelConfig(), elements,
                                                  element_grid);
  const int scratch_size = ChunkDisp::shmem_size() + ChunkVel::shmem_size() +
                           ChunkAcc::shmem_size() + QuadType::shmem_size();
  const auto &field =
      assembly.fields.template get_simulation_field<forward_tag>();

  specfem::execution::for_each_level(
      "eval_cowling_wavefield",
      chunk.set_scratch_size(0, Kokkos::PerTeam(scratch_size)),
      KOKKOS_LAMBDA(const typename decltype(chunk)::index_type &chunk_iter) {
        const auto &chunk_index = chunk_iter.get_index();
        const auto team = chunk_index.get_policy_index();
        ChunkDisp disp(team.team_scratch(0));
        ChunkVel vel(team.team_scratch(0));
        ChunkAcc acc(team.team_scratch(0));
        QuadType lagrange_derivative(team);
        specfem::assembly::load_on_device(team, assembly.mesh,
                                          lagrange_derivative);
        specfem::assembly::load_on_device(chunk_index, field, disp, vel, acc);
        team.team_barrier();
        const int chunk_id = chunk_iter.get_policy_index().league_rank();
        auto elem_out =
            Kokkos::subview(d_out, std::make_pair(chunk_id, chunk_id + 1),
                            Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        specfem::medium_physics::compute_wavefield<Tags>(
            chunk_index, assembly, lagrange_derivative, disp, vel, acc,
            wavefield_type, elem_out);
      });
  Kokkos::fence();

  WavefieldHostView h_out("h_wf_out", count, NGLL, NGLL, NGLL, ncomp);
  Kokkos::deep_copy(h_out, d_out);
  return h_out;
}

TEST(Dim3CowlingGravity, FluidWavefieldMatchesPhysicalGradientsAndPressure) {
  auto nograv = build_globe_assembly(false, false);
  auto grav = build_globe_assembly(true, false);

  fill_smooth_field<acoustic_tag>(*nograv, true, true);
  fill_smooth_field<acoustic_tag>(*grav, true, true);

  constexpr int n_eval = 4;
  const auto disp_no = eval_acoustic_wavefield(
      *nograv, specfem::enums::wavefield::displacement, n_eval);
  const auto disp_gr = eval_acoustic_wavefield(
      *grav, specfem::enums::wavefield::displacement, n_eval);
  const auto vel_no = eval_acoustic_wavefield(
      *nograv, specfem::enums::wavefield::velocity, n_eval);
  const auto vel_gr = eval_acoustic_wavefield(
      *grav, specfem::enums::wavefield::velocity, n_eval);
  const auto acc_no = eval_acoustic_wavefield(
      *nograv, specfem::enums::wavefield::acceleration, n_eval);
  const auto acc_gr = eval_acoustic_wavefield(
      *grav, specfem::enums::wavefield::acceleration, n_eval);
  const auto pres_no = eval_acoustic_wavefield(
      *nograv, specfem::enums::wavefield::pressure, n_eval);
  const auto pres_gr = eval_acoustic_wavefield(
      *grav, specfem::enums::wavefield::pressure, n_eval);

  const auto &field = grav->fields.template get_simulation_field<forward_tag>();
  const auto &field_impl = field.template get_field<acoustic_tag>();
  const auto h_chi = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), field_impl.get_field());
  const auto h_vel = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), field_impl.get_field_dot());
  const auto h_acc = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), field_impl.get_field_dot_dot());
  const auto h_v = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), grav->gravity.fluid_gravity_vector);

  const auto elements = grav->element_types.get_elements_on_host(
      acoustic_tag, specfem::element::property_tag::isotropic);
  const int count = std::min(n_eval, static_cast<int>(elements.extent(0)));
  ASSERT_GT(count, 0);

  using PointProp = specfem::point::properties<
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic, false>>;
  const double rel_tol = std::is_same_v<type_real, double> ? 1.e-12 : 2.e-5;

  for (int e = 0; e < count; ++e) {
    const int ispec = elements(e);
    double chi_elem[NGLL][NGLL][NGLL];
    double vel_elem[NGLL][NGLL][NGLL];
    double acc_elem[NGLL][NGLL][NGLL];
    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const int iglob =
              field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);
          chi_elem[iz][iy][ix] = h_chi(iglob, 0);
          vel_elem[iz][iy][ix] = h_vel(iglob, 0);
          acc_elem[iz][iy][ix] = h_acc(iglob, 0);
        }
      }
    }

    for (int iz = 0; iz < NGLL; ++iz) {
      for (int iy = 0; iy < NGLL; ++iy) {
        for (int ix = 0; ix < NGLL; ++ix) {
          const specfem::point::index<dim3_tag, false> idx(ispec, iz, iy, ix);
          PointProp prop;
          specfem::assembly::load_on_host(idx, grav->properties, prop);
          const double rho = static_cast<double>(prop.rho());
          const double kappa = static_cast<double>(prop.kappa());
          const auto grad =
              host_physical_gradient(*grav, ispec, iz, iy, ix, chi_elem);
          const int iglob =
              field.get_iglob<false, acoustic_tag>(ispec, iz, iy, ix);

          const auto check_vector = [&](const auto &cowling, const auto &legacy,
                                        const auto &expected) {
            const double tol =
                rel_tol * std::max(1.e-6, std::hypot(expected[0], expected[1],
                                                     expected[2]));
            for (int c = 0; c < 3; ++c) {
              EXPECT_NEAR(cowling(e, iz, iy, ix, c), expected[c], tol);
              EXPECT_NEAR(legacy(e, iz, iy, ix, c), expected[c] / rho,
                          tol / rho);
            }
          };
          check_vector(disp_gr, disp_no, grad);
          check_vector(
              vel_gr, vel_no,
              host_physical_gradient(*grav, ispec, iz, iy, ix, vel_elem));
          check_vector(
              acc_gr, acc_no,
              host_physical_gradient(*grav, ispec, iz, iy, ix, acc_elem));

          const double acc_val = static_cast<double>(h_acc(iglob, 0));
          const double expected_p_no = -acc_val;
          const double grad_dot_v =
              grad[0] * static_cast<double>(h_v(iglob, 0)) +
              grad[1] * static_cast<double>(h_v(iglob, 1)) +
              grad[2] * static_cast<double>(h_v(iglob, 2));
          const double expected_p_gr = -rho * acc_val + kappa * grad_dot_v;
          EXPECT_NEAR(pres_no(e, iz, iy, ix, 0), expected_p_no,
                      rel_tol * std::max(1.0, std::abs(expected_p_no)));
          EXPECT_NEAR(pres_gr(e, iz, iy, ix, 0), expected_p_gr,
                      rel_tol * std::max(1.0, std::abs(expected_p_gr)));
        }
      }
    }
  }
}

TEST(Dim3CowlingGravity, CouplingKernelAppliesCowlingCMBandICBTerms) {
  auto nograv = build_globe_assembly(false, false);
  auto grav = build_globe_assembly(true, false);

  fill_smooth_field<elastic_tag>(*nograv, false, false);
  fill_smooth_field<acoustic_tag>(*nograv, false, true);
  fill_smooth_field<elastic_tag>(*grav, false, false);
  fill_smooth_field<acoustic_tag>(*grav, false, true);

  // Zero solid acceleration and keep fluid acceleration non-zero for
  // elastic_acoustic coupling (fluid -> solid).
  zero_acceleration<elastic_tag>(*nograv);
  zero_acceleration<elastic_tag>(*grav);

  using ElasticCouplingTags =
      specfem::tags::Tags<dim3_tag, forward_tag, elastic_tag>;

  specfem::compute::impl::compute_coupling<NGLL, ElasticCouplingTags>(*nograv);
  specfem::compute::impl::compute_coupling<NGLL, ElasticCouplingTags>(*grav);
  Kokkos::fence();

  const auto solid_acc_no = copy_acceleration<elastic_tag>(*nograv);
  const auto solid_acc_gr = copy_acceleration<elastic_tag>(*grav);

  // Build host reference for elastic_acoustic Cowling coupling on CMB & ICB.
  const auto &field = grav->fields.template get_simulation_field<forward_tag>();
  const auto &e_field_impl = field.template get_field<elastic_tag>();
  const auto &a_field_impl = field.template get_field<acoustic_tag>();
  const auto h_u_solid = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), e_field_impl.get_field());
  const auto h_a_fluid = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), a_field_impl.get_field_dot_dot());

  HostField ref_solid_no("ref_solid_no", h_u_solid.extent(0), 3);
  HostField ref_solid_gr("ref_solid_gr", h_u_solid.extent(0), 3);
  Kokkos::deep_copy(ref_solid_gr, static_cast<type_real>(0));

  const auto [self_faces, coupled_faces] =
      grav->element_intersections.get_intersections_on_host(
          specfem::element_connections::type::weakly_conforming,
          specfem::element_coupling::interface_tag::elastic_acoustic,
          specfem::element::boundary_tag::none,
          specfem::element_coupling::flux_scheme_tag::natural);
  ASSERT_GT(self_faces.N, 0);

  using PointInterface = specfem::point::conforming_interface<
      dim3_tag, specfem::element_coupling::interface_tag::elastic_acoustic,
      specfem::element::boundary_tag::none>;

  for (int iface = 0; iface < self_faces.N; ++iface) {
    const auto self_face = self_faces(iface);
    const auto coupled_face = coupled_faces(iface);

    for (int ip_i = 0; ip_i < NGLL; ++ip_i) {
      for (int ip_j = 0; ip_j < NGLL; ++ip_j) {
        const auto s_pt = self_face(ip_i, ip_j);
        const auto c_pt = coupled_face(ip_i, ip_j);
        const int iglob_s = field.get_iglob<false, elastic_tag>(
            s_pt.ispec, s_pt.iz, s_pt.iy, s_pt.ix);
        const int iglob_c = field.get_iglob<false, acoustic_tag>(
            c_pt.ispec, c_pt.iz, c_pt.iy, c_pt.ix);

        PointInterface pt;
        specfem::assembly::load_on_host(s_pt, grav->conforming_interfaces, pt);
        const double factor = static_cast<double>(pt.face_factor);
        const double nx = static_cast<double>(pt.face_normal(0));
        const double ny = static_cast<double>(pt.face_normal(1));
        const double nz = static_cast<double>(pt.face_normal(2));
        const double rho_oc = static_cast<double>(pt.pressure_density);
        const double g_factor = static_cast<double>(pt.gravity_factor);
        const double norm = std::hypot(nx, ny, nz);
        const double inv_norm = norm > 0.0 ? 1.0 / norm : 0.0;
        const double u_dot_n =
            (static_cast<double>(h_u_solid(iglob_s, 0)) * nx +
             static_cast<double>(h_u_solid(iglob_s, 1)) * ny +
             static_cast<double>(h_u_solid(iglob_s, 2)) * nz) *
            inv_norm;
        const double scalar =
            factor * (rho_oc * static_cast<double>(h_a_fluid(iglob_c, 0)) +
                      g_factor * u_dot_n);
        const double legacy = factor * h_a_fluid(iglob_c, 0);
        ref_solid_no(iglob_s, 0) += static_cast<type_real>(nx * legacy);
        ref_solid_no(iglob_s, 1) += static_cast<type_real>(ny * legacy);
        ref_solid_no(iglob_s, 2) += static_cast<type_real>(nz * legacy);
        ref_solid_gr(iglob_s, 0) += static_cast<type_real>(nx * scalar);
        ref_solid_gr(iglob_s, 1) += static_cast<type_real>(ny * scalar);
        ref_solid_gr(iglob_s, 2) += static_cast<type_real>(nz * scalar);
      }
    }
  }

  ASSERT_GT(field_l2_norm(ref_solid_gr), 0.0);
  ASSERT_GT(field_l2_norm(ref_solid_no), 0.0);
  const double tol = std::is_same_v<type_real, double> ? 1.e-12 : 1.e-5;
  EXPECT_LT(relative_l2_error(solid_acc_gr, ref_solid_gr), tol);
  EXPECT_LT(relative_l2_error(solid_acc_no, ref_solid_no), tol);

  // Verify acoustic_elastic (solid -> fluid) coupling is unaffected by gravity.
  zero_acceleration<acoustic_tag>(*nograv);
  zero_acceleration<acoustic_tag>(*grav);
  using AcousticCouplingTags =
      specfem::tags::Tags<dim3_tag, forward_tag, acoustic_tag>;
  specfem::compute::impl::compute_coupling<NGLL, AcousticCouplingTags>(*nograv);
  specfem::compute::impl::compute_coupling<NGLL, AcousticCouplingTags>(*grav);
  Kokkos::fence();
  const auto fluid_acc_no = copy_acceleration<acoustic_tag>(*nograv);
  const auto fluid_acc_gr = copy_acceleration<acoustic_tag>(*grav);
  ASSERT_GT(field_l2_norm(fluid_acc_gr), 0.0);
  EXPECT_LT(relative_l2_error(fluid_acc_gr, fluid_acc_no), tol);

  // Reconfigure just the interfaces. With the coefficients reset to 1 and 0,
  // the traction must not depend on solid displacement, even though gravity is
  // still enabled on the assembly.
  grav->conforming_interfaces.configure_gravity(grav->element_intersections,
                                                grav->element_types, {});
  fill_smooth_field<acoustic_tag>(*grav, false, true);
  zero_acceleration<elastic_tag>(*grav);
  Kokkos::deep_copy(e_field_impl.get_field(), static_cast<type_real>(1.0e6));
  specfem::compute::impl::compute_coupling<NGLL, ElasticCouplingTags>(*grav);
  EXPECT_LT(
      relative_l2_error(copy_acceleration<elastic_tag>(*grav), ref_solid_no),
      tol);
}

// With the Cowling potential the outer-core operator is the default acoustic
// one with rho -> 1 and kappa -> kappa / rho. Check that the effective
// properties give the Stacey coefficient 1/c (not 1/(rho c)) in the traction
// and the Newmark mass term, the mass rho/kappa, and the stress grad(chi_G).
TEST(Dim3CowlingGravity, EffectivePropertiesGiveCowlingAcousticTerms) {
  using PointTags =
      specfem::tags::Tags<dim3_tag, acoustic_tag,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::none, false>;
  using gravity = specfem::element::gravity_tag;

  constexpr type_real rho = 11000.0;
  constexpr type_real kappa = 1.0e12;
  const type_real c = std::sqrt(kappa / rho);

  specfem::point::properties<PointTags> property;
  property.rho_inverse() = 1.0 / rho;
  property.kappa() = kappa;

  specfem::point::boundary<specfem::element::boundary_tag::stacey, dim3_tag,
                           false>
      boundary;
  boundary.tag += specfem::element::boundary_tag::stacey;
  boundary.face_weight = 0.5;
  boundary.face_normal(0) = 3.0;
  boundary.face_normal(1) = 0.0;
  boundary.face_normal(2) = 4.0; // |n| = 5
  const type_real face = 0.5 * 5.0;

  specfem::point::velocity<PointTags> velocity;
  velocity(0) = 2.0;

  const auto traction = [&](const auto &boundary_property) {
    specfem::point::acceleration<PointTags> acceleration;
    acceleration(0) = 0.0;
    specfem::boundary_conditions::apply_boundary_conditions(
        boundary, boundary_property, velocity, acceleration);
    return static_cast<double>(acceleration(0));
  };
  const auto mass_term = [&](const auto &boundary_property) {
    constexpr type_real dt = 0.1;
    specfem::point::mass_inverse<PointTags> mass;
    mass(0) = 0.0;
    specfem::boundary_conditions::compute_mass_matrix_terms(
        dt, boundary, boundary_property, mass);
    return static_cast<double>(mass(0));
  };

  const auto none =
      specfem::medium_physics::effective_properties<gravity::none>(property);
  const auto cowling =
      specfem::medium_physics::effective_properties<gravity::cowling>(property);

  const double rel = std::is_same_v<type_real, double> ? 1e-12 : 1e-5;
  const double expected_none = -face / (rho * c) * 2.0;
  const double expected_cowling = -face / c * 2.0;
  EXPECT_NEAR(traction(none), expected_none, rel * std::abs(expected_none));
  EXPECT_NEAR(traction(cowling), expected_cowling,
              rel * std::abs(expected_cowling));

  // Mass term is face * coefficient * dt / 2.
  const double mass_none = face / (rho * c) * 0.05;
  const double mass_cowling = face / c * 0.05;
  EXPECT_NEAR(mass_term(none), mass_none, rel * mass_none);
  EXPECT_NEAR(mass_term(cowling), mass_cowling, rel * mass_cowling);

  // The same effective properties give the Cowling mass rho/kappa and the
  // stress grad(chi_G) (no 1/rho).
  EXPECT_NEAR(
      specfem::medium_physics::mass_matrix_component<PointTags>(cowling)(0),
      rho / kappa, rel * rho / kappa);
  EXPECT_NEAR(
      specfem::medium_physics::mass_matrix_component<PointTags>(none)(0),
      1.0 / kappa, rel / kappa);
  specfem::point::field_derivatives<PointTags> du;
  du.du(0, 0) = 1.0;
  du.du(0, 1) = -2.0;
  du.du(0, 2) = 3.0;
  const auto stress_cowling =
      specfem::medium_physics::compute_stress<PointTags>(cowling, du);
  const auto stress_none =
      specfem::medium_physics::compute_stress<PointTags>(none, du);
  for (int j = 0; j < 3; ++j) {
    EXPECT_NEAR(stress_cowling.T(0, j), du.du(0, j), rel);
    EXPECT_NEAR(stress_none.T(0, j), du.du(0, j) / rho, rel / rho);
  }

  // Media without the Cowling potential keep their physical properties.
  using ElasticTags =
      specfem::tags::Tags<dim3_tag, elastic_tag,
                          specfem::element::property_tag::isotropic,
                          specfem::element::attenuation_tag::none, false>;
  specfem::point::properties<ElasticTags> elastic;
  elastic.rho() = rho;
  elastic.kappa() = kappa;
  elastic.mu() = 0.5 * kappa;
  const auto elastic_cowling =
      specfem::medium_physics::effective_properties<gravity::cowling>(elastic);
  EXPECT_TRUE(elastic_cowling == elastic);
}

} // namespace specfem::compute::cowling_gravity_test_impl
