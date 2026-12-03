#pragma once

#include "specfem/enums.hpp"
#include "specfem/mesh_entity/dim3/mesh_entity.hpp"
#include "specfem/point/properties.hpp"
#include "specfem/tags.hpp"

#include <type_traits>
#include <variant>

namespace specfem::mesh {

/** @brief Inputs for preparing an element's material. */
struct MaterialRequest {
  int mesh_ispec; ///< Element index in mesh order
  specfem::mesh_entity::element<specfem::element::dimension_tag::dim3>
      element_grid;
};

/** @brief Bulk and shear attenuation quality factors at a GLL point. */
struct QualityFactors {
  type_real Qkappa; ///< Bulk quality factor
  type_real Qmu;    ///< Shear quality factor
};

template <specfem::element::medium_tag MediumTag,
          specfem::element::property_tag PropertyTag,
          specfem::element::attenuation_tag AttenuationTag>
inline constexpr bool has_quality_factors_v =
    AttenuationTag == specfem::element::attenuation_tag::constant_isotropic &&
    MediumTag == specfem::element::medium_tag::elastic &&
    (PropertyTag == specfem::element::property_tag::isotropic ||
     PropertyTag == specfem::element::property_tag::anisotropic);

/**
 * @brief Physical material with constant values over one element.
 * @tparam MediumTag Element medium
 * @tparam PropertyTag Element material symmetry
 * @tparam AttenuationTag Element attenuation type
 */
template <specfem::element::medium_tag MediumTag,
          specfem::element::property_tag PropertyTag,
          specfem::element::attenuation_tag AttenuationTag>
class UniformElementMaterial {
public:
  using PointProperties = specfem::point::properties<specfem::tags::Tags<
      specfem::element::dimension_tag::dim3, MediumTag, PropertyTag, false>>;

private:
  static constexpr bool has_quality_factors =
      has_quality_factors_v<MediumTag, PropertyTag, AttenuationTag>;
  using StoredQualityFactors =
      std::conditional_t<has_quality_factors, QualityFactors, std::monostate>;

public:
  UniformElementMaterial(PointProperties properties) noexcept
    requires(!has_quality_factors)
      : properties_(properties) {}

  UniformElementMaterial(PointProperties properties,
                         QualityFactors quality_factors) noexcept
    requires has_quality_factors
      : properties_(properties), quality_factors_(quality_factors) {}

  PointProperties properties(int, int, int) const noexcept {
    return properties_;
  }

  QualityFactors quality_factors(int, int, int) const noexcept
    requires has_quality_factors
  {
    return quality_factors_;
  }

private:
  PointProperties properties_;
  [[no_unique_address]] StoredQualityFactors quality_factors_;
};

} // namespace specfem::mesh
