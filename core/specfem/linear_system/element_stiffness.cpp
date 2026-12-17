#include "specfem/linear_system/element_stiffness.tpp"

#include "specfem/element/to_string.hpp"
#include "specfem/tags.hpp"
#include <sstream>
#include <stdexcept>

template <typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3)
void specfem::linear_system::validate_stiffness_scope(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3>
        &assembly,
    const specfem::linear_system::StiffnessScope scope) {

  if (assembly.mesh.element_grid != 5) {
    throw std::runtime_error(
        "specfem::linear_system::validate_stiffness_scope: only NGLL == 5 "
        "meshes are supported (the only 3D instantiation).");
  }

  if (assembly.element_types.get_number_of_elements(
          Tags::medium_tag, specfem::element::gravity_tag::cowling) > 0) {
    throw std::runtime_error(
        "specfem::linear_system::validate_stiffness_scope: the element "
        "stiffness does not include gravity terms.");
  }

  const auto &element_types = assembly.element_types;
  const auto elements = element_types.get_elements_on_host(Tags::medium_tag);

  for (int i = 0; i < elements.size(); ++i) {
    const int ispec = elements(i);

    if (element_types.get_property_tag(ispec) != Tags::property_tag) {
      std::ostringstream message;
      message << "specfem::linear_system::validate_stiffness_scope: element "
              << ispec << " has property tag '"
              << specfem::element::to_string(
                     element_types.get_property_tag(ispec))
              << "', expected '"
              << specfem::element::to_string(Tags::property_tag) << "'.";
      throw std::runtime_error(message.str());
    }

    if (element_types.get_attenuation_tag(ispec) != Tags::attenuation_tag) {
      std::ostringstream message;
      message << "specfem::linear_system::validate_stiffness_scope: element "
              << ispec << " has attenuation tag '"
              << specfem::element::to_string(
                     element_types.get_attenuation_tag(ispec))
              << "'; only '"
              << specfem::element::to_string(Tags::attenuation_tag)
              << "' is supported.";
      throw std::runtime_error(message.str());
    }

    const auto boundary_tag = element_types.get_boundary_tag(ispec);
    const bool boundary_admitted =
        boundary_tag == specfem::element::boundary_tag::none ||
        boundary_tag == specfem::element::boundary_tag::acoustic_free_surface ||
        (scope == specfem::linear_system::StiffnessScope::with_stacey &&
         boundary_tag == specfem::element::boundary_tag::stacey);
    if (!boundary_admitted) {
      std::ostringstream message;
      message << "specfem::linear_system::validate_stiffness_scope: element "
              << ispec << " has boundary tag '"
              << specfem::element::to_string(boundary_tag) << "'; ";
      if (scope == specfem::linear_system::StiffnessScope::with_stacey) {
        message << "only 'none', 'acoustic_free_surface', and 'stacey' are "
                   "supported in the with_stacey scope. Dirichlet masks "
                   "('composite_stacey_dirichlet') are not representable yet.";
      } else {
        message
            << "only natural boundary conditions ('none', "
               "'acoustic_free_surface') are supported. Stacey boundaries "
               "add a velocity-dependent term the stiffness matrix "
               "does not capture; opt in with StiffnessScope::with_stacey and "
               "assemble the damping matrix separately.";
      }
      throw std::runtime_error(message.str());
    }
  }
}

template <typename Tags>
  requires(Tags::dimension_tag == specfem::element::dimension_tag::dim3)
void specfem::linear_system::compute_element_stiffness(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3>
        &assembly,
    const specfem::datatype::ElementIndexRange &batch,
    const Kokkos::View<type_real ***, Kokkos::LayoutRight,
                       Kokkos::DefaultExecutionSpace> &k_e) {
  if (assembly.mesh.element_grid == 5) {
    specfem::linear_system::compute_element_stiffness<5, Tags>(assembly, batch,
                                                               k_e);
    return;
  }
  throw std::runtime_error(
      "specfem::linear_system::compute_element_stiffness: only NGLL == 5 is "
      "instantiated for 3D meshes.");
}

// Explicit instantiations: 3D elastic isotropic, NGLL = 5
template void specfem::linear_system::validate_stiffness_scope<
    specfem::linear_system_impl::elastic_isotropic_tags>(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3> &,
    const specfem::linear_system::StiffnessScope);

template void specfem::linear_system::compute_element_stiffness<
    5, specfem::linear_system_impl::elastic_isotropic_tags>(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3> &,
    const specfem::datatype::ElementIndexRange &,
    const Kokkos::View<type_real ***, Kokkos::LayoutRight,
                       Kokkos::DefaultExecutionSpace> &);

template void specfem::linear_system::compute_element_stiffness<
    specfem::linear_system_impl::elastic_isotropic_tags>(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3> &,
    const specfem::datatype::ElementIndexRange &,
    const Kokkos::View<type_real ***, Kokkos::LayoutRight,
                       Kokkos::DefaultExecutionSpace> &);

template specfem::linear_system::ElementStiffnessKernel
specfem::linear_system::make_element_stiffness_kernel<
    specfem::linear_system_impl::elastic_isotropic_tags>(
    const specfem::assembly::assembly<specfem::element::dimension_tag::dim3> &);
