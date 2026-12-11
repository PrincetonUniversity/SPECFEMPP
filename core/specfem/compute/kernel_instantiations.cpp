// Build-time tool, called as `<tool> <kernel> <shard file>...`: writes the
// explicit instantiations of one compute kernel, for every medium in
// solver_combinations.hpp, into the shard files.

#include "specfem/solver/solver_combinations.hpp"
#include "specfem/tag_dispatch/instantiation_shards.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <string_view>
#include <tuple>

namespace specfem::compute::kernel_instantiations_impl {

/// The solver passes `Tags<dimension>`.
struct PerDimension {
  template <specfem::element::dimension_tag DimensionTag,
            specfem::simulation::field_type FieldType>
  static constexpr auto tags(const auto &) {
    return specfem::tag_dispatch::dimension_set<DimensionTag>{};
  }
};

/// The solver passes `Tags<dimension, wavefield>`.
struct PerWavefield {
  template <specfem::element::dimension_tag DimensionTag,
            specfem::simulation::field_type FieldType>
  static constexpr auto tags(const auto &) {
    return specfem::tag_dispatch::dimension_set<DimensionTag>{} *
           specfem::tag_dispatch::wavefield_set<FieldType>{};
  }
};

/// The solver passes `Tags<dimension, wavefield, medium>`.
struct PerMedium {
  template <specfem::element::dimension_tag DimensionTag,
            specfem::simulation::field_type FieldType>
  static constexpr auto tags(const auto &medium_group) {
    return specfem::solver::medium_combinations<DimensionTag, FieldType>(
        medium_group);
  }
};

/// The solver passes `Tags<dimension, wavefield, medium, mpi>`.
struct PerMediumSubset {
  template <specfem::element::dimension_tag DimensionTag,
            specfem::simulation::field_type FieldType>
  static constexpr auto tags(const auto &medium_group) {
    return specfem::solver::medium_combinations<DimensionTag, FieldType>(
               medium_group) *
           MPI_SET(inner, outer);
  }
};

/**
 * @brief One kernel: the function instantiated and the file that defines it.
 *
 * @tparam SolverTags Tags the solver passes to the kernel
 */
template <typename SolverTags> struct Kernel {
  std::string_view function;
  std::string_view definitions;
};

inline constexpr std::tuple kernels{
  Kernel<PerMedium>{ "specfem::compute::impl::compute_coupling",
                     "specfem/compute/impl/compute_coupling.tpp" },
  Kernel<PerMedium>{ "specfem::compute::impl::compute_source_interaction",
                     "specfem/compute/impl/compute_source_interaction.tpp" },
  Kernel<PerMediumSubset>{
      "specfem::compute::impl::compute_stiffness_interaction",
      "specfem/compute/impl/compute_stiffness_interaction.tpp" },
  Kernel<PerMedium>{ "specfem::compute::impl::divide_mass_matrix",
                     "specfem/compute/impl/divide_mass_matrix.tpp" },
  Kernel<PerMediumSubset>{ "specfem::compute::compute_mass_matrix",
                           "specfem/compute/initialize_mass_matrix.tpp" },
  Kernel<PerMedium>{ "specfem::compute::invert_mass",
                     "specfem/compute/initialize_mass_matrix.tpp" },
  Kernel<PerWavefield>{ "specfem::compute::compute_seismograms",
                        "specfem/compute/compute_seismograms.tpp" },
  Kernel<PerDimension>{ "specfem::compute::compute_derivatives",
                        "specfem/compute/compute_derivatives.tpp" },
};

/**
 * @brief Write one kernel for every NGLL, wavefield and medium group of a
 * dimension.
 *
 * @tparam DimensionTag Spatial dimension
 * @tparam SolverTags Tags the solver passes to the kernel
 * @param kernel Kernel to instantiate
 * @param shards Shard files being written
 */
template <specfem::element::dimension_tag DimensionTag, typename SolverTags>
void instantiate(const Kernel<SolverTags> &kernel,
                 specfem::tag_dispatch::InstantiationShards &shards) {
  const auto instantiate_wavefield =
      [&]<specfem::simulation::field_type FieldType>(const int ngll) {
        specfem::solver::for_each_medium_group<FieldType>(
            [&](const auto &medium_group) {
              shards.instantiate(
                  kernel.function, ngll,
                  SolverTags::template tags<DimensionTag, FieldType>(
                      medium_group));
            });
      };
  for (const int ngll : specfem::solver::solver_ngll<DimensionTag>) {
    instantiate_wavefield
        .template operator()<specfem::simulation::field_type::forward>(ngll);
    instantiate_wavefield
        .template operator()<specfem::simulation::field_type::adjoint>(ngll);
    instantiate_wavefield
        .template operator()<specfem::simulation::field_type::backward>(ngll);
  }
}

/// Unqualified name of a function, e.g. `invert_mass`.
constexpr std::string_view unqualified(const std::string_view function) {
  const auto separator = function.rfind("::");
  return separator == std::string_view::npos ? function
                                             : function.substr(separator + 2);
}

/**
 * @brief Write the shard files of the kernel named @p kernel_name.
 *
 * @param kernel_name Unqualified function name of a row in `kernels`
 * @param shard_paths Shard files to write
 * @return `EXIT_SUCCESS`, or `EXIT_FAILURE` if the name is unknown or a file
 *         could not be written
 */
int generate(const std::string_view kernel_name,
             const std::span<char *const> shard_paths) {
  int status = -1;
  std::apply(
      [&](const auto &...rows) {
        (
            [&](const auto &kernel) {
              if (status != -1 || unqualified(kernel.function) != kernel_name) {
                return;
              }
              specfem::tag_dispatch::InstantiationShards shards(
                  shard_paths, kernel.definitions);
              instantiate<specfem::element::dimension_tag::dim2>(kernel,
                                                                 shards);
              instantiate<specfem::element::dimension_tag::dim3>(kernel,
                                                                 shards);
              status = shards.close();
              if (status != EXIT_SUCCESS) {
                std::cerr << "Could not write the shard files of "
                          << kernel_name << "\n";
              }
            }(rows),
            ...);
      },
      kernels);
  if (status != -1) {
    return status;
  }

  std::cerr << "Unknown kernel '" << kernel_name << "'. Known kernels:";
  std::apply(
      [](const auto &...rows) {
        ((std::cerr << " " << unqualified(rows.function)), ...);
      },
      kernels);
  std::cerr << "\n";
  return EXIT_FAILURE;
}

} // namespace specfem::compute::kernel_instantiations_impl

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <kernel> <shard file>...\n";
    return EXIT_FAILURE;
  }
  try {
    return specfem::compute::kernel_instantiations_impl::generate(
        argv[1], std::span<char *const>(argv + 2, argv + argc));
  } catch (const std::exception &error) {
    std::cerr << argv[1] << ": " << error.what() << "\n";
    return EXIT_FAILURE;
  }
}
