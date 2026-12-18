#include "test_fixture.hpp"
#include "SPECFEM_Environment.hpp"
#include "specfem/io.hpp"
#include "specfem/runtime_configuration/sources.hpp"
#include "test_fixture.tpp"
// ------------------------------------------------------------------------
// Reading test config

template <specfem::element::dimension_tag DimensionType>
void parse_test_config(
    const YAML::Node &yaml,
    std::vector<test_configuration::Test<DimensionType>> &tests,
    const std::string &dimension) {
  YAML::Node all_tests = yaml["Tests"][dimension];
  assert(all_tests.IsSequence());

  for (auto N : all_tests)
    tests.push_back(test_configuration::Test<DimensionType>(N));

  return;
}

// Template specialization for dim2
template <> Assembly<specfem::element::dimension_tag::dim2>::Assembly() {

  std::string config_filename = "assembly/test_config.yaml";
  parse_test_config<specfem::element::dimension_tag::dim2>(
      YAML::LoadFile(config_filename), Tests, "2D");

  const specfem::quadrature::QuadratureRules<type_real> quadrature{
    specfem::quadrature::make_gll<type_real>(5)
  };

  for (auto &Test : Tests) {
    const auto [database_file, sources_file, stations_file] =
        Test.get_databases();

    const auto elastic_wave = Test.get_elastic_wave();
    const auto electromagnetic_wave = Test.get_electromagnetic_wave();
    auto mesh = specfem::io::read_2d_mesh(
        database_file, elastic_wave, electromagnetic_wave,
        specfem::attenuation::Setup{ Test.is_attenuation_enabled(),
                                     Test.get_attenuation_f0(),
                                     Test.get_attenuation_band() });

    this->Meshes.push_back(mesh);
    this->suffixes.push_back(Test.suffix);

    std::cout << sources_file << std::endl;

    std::vector<specfem::enums::source_file_entry> entries = {
      { specfem::enums::source_format::YAML, sources_file }
    };

    auto [sources, t0, starttime] =
        specfem::io::read_sources<specfem::element::dimension_tag::dim2>(
            entries, 1, 0, 0, specfem::simulation::type::forward);
    (void)starttime; // unused in test

    this->Sources.push_back(sources);

    const auto receivers = specfem::io::read_2d_receivers(stations_file, 0);

    this->Stations.push_back(receivers);

    std::vector<specfem::enums::wavefield> seismogram_types = {
      specfem::enums::wavefield::displacement
    };

    this->assemblies.push_back(
        specfem::assembly::assembly<specfem::element::dimension_tag::dim2>(
            mesh, quadrature, sources, receivers, seismogram_types, 1.0, 0.0, 1,
            1, 1, specfem::simulation::type::forward, false, nullptr));
  }
}

// Template specialization for dim3
template <> Assembly<specfem::element::dimension_tag::dim3>::Assembly() {

  std::string config_filename = "assembly/test_config.yaml";
  parse_test_config<specfem::element::dimension_tag::dim3>(
      YAML::LoadFile(config_filename), Tests, "3D");

  const auto quadrature = []() {
    specfem::quadrature::gll::gll gll{};
    return specfem::quadrature::quadratures(gll);
  }();

  for (auto &Test : Tests) {
    const auto [mesh_parameters_file, mesh_database_file, sources_file] =
        Test.get_databases();

    // For 3D, we need different mesh and source reading functions
    auto mesh = specfem::io::read_3d_mesh(
        mesh_database_file,
        specfem::attenuation::Setup{ Test.is_attenuation_enabled() });

    this->Meshes.push_back(mesh);
    this->suffixes.push_back(Test.suffix);

    std::cout << sources_file << std::endl;

    std::vector<specfem::enums::source_file_entry> entries = {
      { specfem::enums::source_format::YAML, sources_file }
    };

    auto [sources, t0, starttime3d] =
        specfem::io::read_sources<specfem::element::dimension_tag::dim3>(
            entries, 1, 0, 0, specfem::simulation::type::forward);
    (void)starttime3d; // unused in test

    this->Sources.push_back(sources);

    std::cout << "Number of sources: " << sources.size() << std::endl;

    // --------------------------------------------------------------
    //                   Get receivers
    // --------------------------------------------------------------

    auto receivers = specfem::io::read_3d_receivers(Test.database.stations);

    this->Stations.push_back(receivers);

    std::cout << "Number of receivers: " << receivers.size() << std::endl;

    std::vector<specfem::enums::wavefield> seismogram_types = {
      specfem::enums::wavefield::displacement
    };

    this->assemblies.push_back(
        specfem::assembly::assembly<specfem::element::dimension_tag::dim3>(
            mesh, quadrature, sources, receivers, seismogram_types, 1.0, 0.0, 1,
            1, 1, specfem::simulation::type::forward, false, nullptr));

    std::cout << "Created assembly for " << Test.name << std::endl;
  }
}

namespace specfem::assembly_tests_impl {
template <typename Mesh> static void check_gll_transfer(const Mesh &mesh);
} // namespace specfem::assembly_tests_impl

template <typename Mesh>
void specfem::assembly_tests_impl::check_gll_transfer(const Mesh &mesh) {
  const auto rule =
      specfem::quadrature::make_gll<type_real>(mesh.element_grid.ngllx);
  const auto expected_nodes = rule.nodes();
  const auto expected_weights = rule.weights();
  const auto expected_derivatives = rule.derivatives();
  const auto nodes =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mesh.xi);
  const auto weights =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mesh.weights);
  const auto derivatives =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mesh.hprime);

  for (int i = 0; i < rule.count(); ++i) {
    EXPECT_NEAR(mesh.h_xi(i), expected_nodes(i), 0.0);
    EXPECT_NEAR(nodes(i), expected_nodes(i), 0.0);
    EXPECT_NEAR(mesh.h_weights(i), expected_weights(i), 0.0);
    EXPECT_NEAR(weights(i), expected_weights(i), 0.0);
    for (int j = 0; j < rule.count(); ++j) {
      EXPECT_NEAR(mesh.h_hprime(i, j), expected_derivatives(i, j), 0.0);
      EXPECT_NEAR(derivatives(i, j), expected_derivatives(i, j), 0.0);
    }
  }
}

TEST_F(Assembly2D, CopiesGllRuleToAssemblyViews) {
  ASSERT_FALSE(assemblies.empty());
  specfem::assembly_tests_impl::check_gll_transfer(assemblies.front().mesh);
}

TEST(CartesianAssembly3D, CopiesGllRuleToAssemblyViews) {
  constexpr auto dimension = specfem::element::dimension_tag::dim3;
  const auto mesh = specfem::io::read_3d_mesh(
      "data/dim3/EightNodeElastic/database.bin", specfem::attenuation::Setup{});
  const specfem::quadrature::QuadratureRules<type_real> rules{
    specfem::quadrature::make_gll<type_real>(mesh.element_grid.ngllx)
  };
  std::vector<std::shared_ptr<specfem::sources::source<dimension>>> sources;
  const specfem::assembly::assembly<dimension> assembled(
      mesh, rules, sources, {}, {}, 0.0, 0.001, 1, 1, 1,
      specfem::simulation::type::forward, false, nullptr);
  specfem::assembly_tests_impl::check_gll_transfer(assembled.mesh);
}
