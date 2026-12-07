
#include <any>
#include <gtest/gtest.h>
#include <unordered_map>
#include <vector>

#include "specfem/enums.hpp"
#include "specfem/medium_container.hpp"
#include "specfem/mesh.hpp"
#include "specfem/setup.hpp"
#include "specfem/tag_dispatch.hpp"
#include "test_fixture.hpp"

namespace specfem::test_configuration {

/**
 * @brief Represents the total number of materials and elements in the mesh.
 *
 */
struct TotalMaterials {
  int nmaterials;
  int nelements;

  TotalMaterials(int nmaterials, int nelements)
      : nmaterials(nmaterials), nelements(nelements) {}
};

/**
 * @brief Represents a material associated with a specific element.
 *
 */
struct ElementMaterial {

  specfem::element::medium_tag medium_tag;     ///< Medium type of the material
  specfem::element::property_tag property_tag; ///< Property type of the
                                               ///< material

  int element_id;    ///< ID of the element associated with the material
  std::any material; ///< Material data (type-erased for flexibility)

  template <typename Material>
  ElementMaterial(specfem::element::medium_tag medium_tag,
                  specfem::element::property_tag property_tag, int element_id,
                  const Material &material)
      : medium_tag(medium_tag), property_tag(property_tag),
        element_id(element_id), material(material) {}
};

struct ExpectedMaterials3D {
  constexpr static specfem::element::dimension_tag dimension =
      specfem::element::dimension_tag::dim3;
  TotalMaterials total_materials; ///< Total materials and elements in the mesh
  std::vector<ElementMaterial> element_materials; ///< List of expected element
                                                  ///< materials

  ExpectedMaterials3D(TotalMaterials total_materials,
                      const std::initializer_list<ElementMaterial> &elements)
      : total_materials(total_materials), element_materials(elements) {}

  void check(const specfem::mesh::materials<dimension> &materials) const {
    // Verify total number of material
    if (materials.n_materials != total_materials.nmaterials) {
      FAIL() << "Total number of materials mismatch. "
             << "Expected: " << total_materials.nmaterials << ", "
             << "Got: " << materials.n_materials << std::endl;
    }

    // Verify total number of elements
    if (materials.nspec != total_materials.nelements) {
      FAIL() << "Total number of elements mismatch. "
             << "Expected: " << total_materials.nelements << ", "
             << "Got: " << materials.nspec << std::endl;
    }

    for (const auto &expected : element_materials) {
      // Check if the element ID is within valid range
      if (expected.element_id < 0 || expected.element_id >= materials.nspec) {
        FAIL() << "Element ID " << expected.element_id << " is out of range."
               << std::endl;
      }

      // Get the material type for the element and verify it matches expected
      const auto [medium_tag, property_tag, attenuation_tag] =
          materials.get_material_type(expected.element_id);

      if (medium_tag != expected.medium_tag ||
          property_tag != expected.property_tag) {
        FAIL() << "Material type mismatch for element " << expected.element_id
               << ". "
               << "Expected: ("
               << specfem::element::to_string(expected.medium_tag) << ", "
               << specfem::element::to_string(expected.property_tag) << "), "
               << "Got: (" << specfem::element::to_string(medium_tag) << ", "
               << specfem::element::to_string(property_tag) << ")" << std::endl;
      }

      // Retrieve the material and verify it matches expected
      // Note: Update this section when adding new material types
      specfem::tag_dispatch::for_each(
          DIMENSION_SET(dim3) * MEDIUM_SET(elastic, elastic_spin) *
              PROPERTY_SET(isotropic, isotropic_cosserat) *
              ATTENUATION_SET(none, constant_isotropic),
          [&]<typename ElementTags>() {
            if (medium_tag == ElementTags::medium_tag &&
                property_tag == ElementTags::property_tag &&
                attenuation_tag == ElementTags::attenuation_tag) {
              const auto computed_material =
                  materials.get_material<ElementTags::medium_tag,
                                         ElementTags::property_tag,
                                         ElementTags::attenuation_tag>(
                      expected.element_id);
              const auto expected_material =
                  std::any_cast<specfem::medium_container::material<
                      ElementTags::dimension_tag, ElementTags::medium_tag,
                      ElementTags::property_tag, ElementTags::attenuation_tag>>(
                      expected.material);
              if (computed_material != expected_material) {
                FAIL() << "Material mismatch for element "
                       << expected.element_id << ". "
                       << "Expected: " << expected_material.print() << ", "
                       << "Got: " << computed_material.print() << std::endl;
              }
            }
          });
    }

    SUCCEED() << "All expected materials are present and correct." << std::endl;

    return;
  }
};

} // namespace specfem::test_configuration

using namespace specfem::test_configuration;

static const std::unordered_map<std::string, ExpectedMaterials3D>
    expected_materials_map = {
      {
          "EightNodeElastic",
          ExpectedMaterials3D(
              TotalMaterials(1, 8),
              { // Element 0
                ElementMaterial(specfem::element::medium_tag::elastic,
                                specfem::element::property_tag::isotropic, 0,
                                specfem::medium_container::material<
                                    specfem::element::dimension_tag::dim3,
                                    specfem::element::medium_tag::elastic,
                                    specfem::element::property_tag::isotropic,
                                    specfem::element::attenuation_tag::none>(
                                    2300.0, 1500.0, 2800.0, 0.0)),
                // Element 5
                ElementMaterial(specfem::element::medium_tag::elastic,
                                specfem::element::property_tag::isotropic, 5,
                                specfem::medium_container::material<
                                    specfem::element::dimension_tag::dim3,
                                    specfem::element::medium_tag::elastic,
                                    specfem::element::property_tag::isotropic,
                                    specfem::element::attenuation_tag::none>(
                                    2300.0, 1500.0, 2800.0, 0.0)) }),
      },
      {
          "EightNodeElasticCosserat",
          ExpectedMaterials3D(
              TotalMaterials(1, 8),
              { // Element 0
                ElementMaterial(
                    specfem::element::medium_tag::elastic_spin,
                    specfem::element::property_tag::isotropic_cosserat, 0,
                    specfem::medium_container::material<
                        specfem::element::dimension_tag::dim3,
                        specfem::element::medium_tag::elastic_spin,
                        specfem::element::property_tag::isotropic_cosserat,
                        specfem::element::attenuation_tag::none>(
                        2300.0, 1500.0, 2800.0, 1e6, 1e4, 300.0, 25.0, 500.0)),
                // Element 5
                ElementMaterial(
                    specfem::element::medium_tag::elastic_spin,
                    specfem::element::property_tag::isotropic_cosserat, 5,
                    specfem::medium_container::material<
                        specfem::element::dimension_tag::dim3,
                        specfem::element::medium_tag::elastic_spin,
                        specfem::element::property_tag::isotropic_cosserat,
                        specfem::element::attenuation_tag::none>(
                        2300.0, 1500.0, 2800.0, 1e6, 1e4, 300.0, 25.0,
                        500.0)) }),
          // Add more test cases as needed
      }
    };

TEST_P(Mesh3DTest, Materials) {
  const auto &param_name = GetParam();
  if (expected_materials_map.find(param_name) == expected_materials_map.end()) {
    GTEST_SKIP() << "No ground truth defined for test case: " << param_name
                 << std::endl;
    return;
  }

  const auto &mesh = getMesh();
  const auto &materials = mesh.materials;
  const auto &expected = expected_materials_map.at(param_name);
  expected.check(materials);
}

TEST(CartesianTableMaterial, PhysicalPropertiesAreIndependentOfScaling) {
  constexpr auto dim = specfem::element::dimension_tag::dim3;
  constexpr auto medium = specfem::element::medium_tag::elastic;
  constexpr auto property = specfem::element::property_tag::isotropic;
  using Elastic = specfem::medium_container::material<
      dim, medium, property, specfem::element::attenuation_tag::none>;
  using Attenuating = specfem::medium_container::material<
      dim, medium, property,
      specfem::element::attenuation_tag::constant_isotropic>;
  const Elastic elastic(2, 3, 6, 0);
  Attenuating attenuating(2, 3, 6, 80, 40, 0);

  const auto check_physical = [](const auto &material) {
    const auto properties = material.get_physical_properties();
    EXPECT_NEAR(properties.rho(), 2, 0);
    EXPECT_NEAR(properties.mu(), 18, 0);
    EXPECT_NEAR(properties.kappa(), 48, 0);
  };
  check_physical(elastic);
  check_physical(attenuating);

  using specfem::units::unit_symbols::Hz;
  const specfem::utilities::Band<specfem::units::Hertz> band(0.1 * Hz, 10 * Hz);
  const auto sigma =
      specfem::attenuation::compute_tau_sigma<specfem::constants::N_SLS>(band);
  const auto scales =
      attenuating.compute_attenuation_properties(1, 1, band, sigma);

  check_physical(attenuating);
  const auto scaled = attenuating.get_properties();
  EXPECT_NEAR(scaled.mu(), static_cast<type_real>(18 * scales.mu_scale), 0);
  EXPECT_NEAR(scaled.kappa(), static_cast<type_real>(48 * scales.kappa_scale),
              0);
}
