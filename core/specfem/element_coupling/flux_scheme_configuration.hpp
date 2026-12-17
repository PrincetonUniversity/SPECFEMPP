#pragma once

#include "specfem/constants.hpp"
#include "specfem/element_coupling.hpp"
#include "specfem/quadrature/quadrature_rules.hpp"

#include <optional>
#include <vector>

namespace specfem::element_coupling {

/**
 * @brief Defines the (codimension-1) mesh of the interface for integration.
 *
 * The interfacial integrals are computed through composite quadrature. The
 * composite components are specified by a mesh, constructed according to one of
 * these rules.
 */
enum class interfacial_meshing_type {
  intersections, ///< integrals defined on intersections.
  acoustic_host, ///< integrals defined by element faces on acoustic side.
  elastic_host,  ///< integrals defined by element faces on elastic side.
  self_host      ///< integrals defined by element faces on self side.
};
struct flux_scheme_configuration {
private:
  // ====== acoustic-elastic ======
  specfem::element_coupling::flux_scheme_tag flux_scheme_tag;
  specfem::element_coupling::interfacial_meshing_type interfacial_meshing_type;
  std::optional<specfem::quadrature::GllRule<type_real>> interfacial_quadrature;
  // ==== end acoustic-elastic ====

  std::vector<type_real> scheme_parameters;

public:
  flux_scheme_configuration()
      : flux_scheme_tag(specfem::element_coupling::flux_scheme_tag::natural),
        interfacial_meshing_type(
            specfem::
                element_coupling:: // this may differ from defaults in
                                   // core/specfem/runtime_configuration/flux_schemes.hpp
            interfacial_meshing_type::intersections) {}

  /**
   * @brief Get the flux scheme tag for a given intersection. At the moment, the
   * flux scheme tag is global, so only one tag will ever be returned per
   * simulation.
   *
   * @return specfem::element_coupling::flux_scheme_tag the flux scheme
   * corresponding to the intersection.
   */
  specfem::element_coupling::flux_scheme_tag get_flux_scheme_tag() const {
    return flux_scheme_tag;
  }

  /**
   * @brief Sets the flux scheme tag for the acoustic-elastic interface.
   */
  void set_flux_scheme_tag(
      specfem::element_coupling::flux_scheme_tag flux_scheme_tag) {
    this->flux_scheme_tag = flux_scheme_tag;
  }

  /**
   * @brief Get the rule for interfacial integration.
   *
   * @return The rule, or an empty optional when none was set. Nonconforming
   * setup then uses the mesh rule. Copies share the rule's host views.
   */
  const std::optional<specfem::quadrature::GllRule<type_real>> &
  get_interfacial_quadrature() const {
    return interfacial_quadrature;
  }

  /**
   * @brief Report whether an interfacial rule was set.
   */
  bool was_interfacial_quadrature_set() const {
    return interfacial_quadrature.has_value();
  }

  /**
   * @brief Set the rule for interfacial integration.
   *
   * @param rule Host GLL rule. Its nodes, weights, and derivatives are shared,
   * not copied.
   */
  void set_interfacial_quadrature(
      const specfem::quadrature::GllRule<type_real> &rule) {
    interfacial_quadrature = rule;
  }

  /**
   * @brief Get the interfacial meshing type for the acoustic-elastic interface.
   *
   * @return specfem::element_coupling::interfacial_meshing_type the meshing
   * type
   */
  specfem::element_coupling::interfacial_meshing_type
  get_interfacial_meshing_type() const {
    return interfacial_meshing_type;
  }
  /**
   * @brief Set the interfacial meshing type for the acoustic-elastic interface
   *
   * @param interfacial_meshing_type the value to set to
   */
  void set_interfacial_meshing_type(
      specfem::element_coupling::interfacial_meshing_type
          interfacial_meshing_type) {
    this->interfacial_meshing_type = interfacial_meshing_type;
  }
};
} // namespace specfem::element_coupling
