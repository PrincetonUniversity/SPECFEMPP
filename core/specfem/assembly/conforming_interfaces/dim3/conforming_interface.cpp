
#include "impl/interface_container.tpp"
#include "specfem/assembly/conforming_interfaces.hpp"
#include "specfem/assembly/element_intersections.hpp"
#include "specfem/assembly/jacobian_matrix.hpp"
#include "specfem/assembly/mesh.hpp"
#include "specfem/enums.hpp"

specfem::assembly::conforming_interfaces<
    specfem::element::dimension_tag::dim3>::
    conforming_interfaces(
        const int ngllz, const int nglly, const int ngllx,
        const specfem::assembly::element_intersections<
            specfem::element::dimension_tag::dim3> &element_intersections,
        const specfem::assembly::jacobian_matrix<dimension_tag>
            &jacobian_matrix,
        const specfem::assembly::mesh<dimension_tag> &mesh)
    : interface_container([&]<typename TagsType>() {
        return InterfaceContainerTemplateType<TagsType>(
            ngllz, nglly, ngllx, element_intersections, jacobian_matrix, mesh);
      }){};

void specfem::assembly::conforming_interfaces<
    specfem::element::dimension_tag::dim3>::
    configure_gravity(
        const specfem::assembly::element_intersections<dimension_tag>
            &element_intersections,
        const specfem::assembly::element_types<dimension_tag> &element_types,
        const specfem::assembly::Gravity<dimension_tag> &gravity) {
  specfem::tag_dispatch::for_each(combinations, [&]<typename TagsType>() {
    interface_container.template get<TagsType>().configure_gravity(
        element_intersections, element_types, gravity);
  });
}
