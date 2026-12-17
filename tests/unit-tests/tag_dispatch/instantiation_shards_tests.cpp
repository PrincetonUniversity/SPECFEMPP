// Unit tests for specfem/tag_dispatch/instantiation_shards.hpp

#include "specfem/tag_dispatch/element_combinations.hpp"
#include "specfem/tag_dispatch/instantiation_shards.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>

namespace specfem::tag_dispatch::instantiation_shards_tests_impl {

/// Shard files in a fresh temporary directory, removed after the test.
class InstantiationShardsTest : public ::testing::Test {
protected:
  void SetUp() override {
    directory_ =
        std::filesystem::temp_directory_path() /
        ("specfem_instantiation_shards_" +
         std::string(
             ::testing::UnitTest::GetInstance()->current_test_info()->name()));
    std::filesystem::remove_all(directory_);
    std::filesystem::create_directories(directory_);
  }

  void TearDown() override { std::filesystem::remove_all(directory_); }

  /// Paths of @p count shard files, as the generator receives them.
  std::vector<char *> shard_paths(const int count) {
    for (int shard = 0; shard < count; ++shard) {
      path_storage_.push_back(
          (directory_ / ("shard_" + std::to_string(shard) + ".cpp")).string());
    }
    std::vector<char *> paths;
    for (auto &path : path_storage_) {
      paths.push_back(path.data());
    }
    return paths;
  }

  static std::string read(const char *path) {
    std::ifstream stream(path);
    std::stringstream contents;
    contents << stream.rdbuf();
    return contents.str();
  }

  std::filesystem::path directory_;
  std::vector<std::string> path_storage_;
};

TEST_F(InstantiationShardsTest, WritesCombinationsRoundRobin) {
  const auto paths = shard_paths(2);
  specfem::tag_dispatch::InstantiationShards shards(paths, "kernel.tpp");
  shards.instantiate("specfem::kernel", 5,
                     specfem::tag_dispatch::dimension_set<
                         specfem::element::dimension_tag::dim2>{} *
                         specfem::tag_dispatch::medium_set<
                             specfem::element::medium_tag::acoustic,
                             specfem::element::medium_tag::elastic_psv>{});
  ASSERT_EQ(shards.close(), EXIT_SUCCESS);

  EXPECT_EQ(read(paths[0]),
            "#include \"kernel.tpp\"\n\n"
            "template decltype(specfem::kernel<5, specfem::tags::Tags<"
            "specfem::element::dimension_tag::dim2, "
            "specfem::element::medium_tag::acoustic> >) "
            "specfem::kernel<5, specfem::tags::Tags<"
            "specfem::element::dimension_tag::dim2, "
            "specfem::element::medium_tag::acoustic> >;\n");
  EXPECT_EQ(read(paths[1]),
            "#include \"kernel.tpp\"\n\n"
            "template decltype(specfem::kernel<5, specfem::tags::Tags<"
            "specfem::element::dimension_tag::dim2, "
            "specfem::element::medium_tag::elastic_psv> >) "
            "specfem::kernel<5, specfem::tags::Tags<"
            "specfem::element::dimension_tag::dim2, "
            "specfem::element::medium_tag::elastic_psv> >;\n");
}

TEST_F(InstantiationShardsTest, WritesSingleTagSet) {
  const auto paths = shard_paths(1);
  specfem::tag_dispatch::InstantiationShards shards(paths, "kernel.tpp");
  shards.instantiate("kernel", 8,
                     specfem::tag_dispatch::wavefield_set<
                         specfem::simulation::field_type::backward>{});
  ASSERT_EQ(shards.close(), EXIT_SUCCESS);

  EXPECT_EQ(read(paths[0]), "#include \"kernel.tpp\"\n\n"
                            "template decltype(kernel<8, specfem::tags::Tags<"
                            "specfem::simulation::field_type::backward> >) "
                            "kernel<8, specfem::tags::Tags<"
                            "specfem::simulation::field_type::backward> >;\n");
}

TEST_F(InstantiationShardsTest, SkipsDuplicateLines) {
  const auto paths = shard_paths(2);
  specfem::tag_dispatch::InstantiationShards shards(paths, "kernel.tpp");
  const auto dim2_set = specfem::tag_dispatch::dimension_set<
      specfem::element::dimension_tag::dim2>{};
  shards.instantiate("kernel", 5, dim2_set);
  shards.instantiate("kernel", 5, dim2_set);
  shards.instantiate("kernel", 8, dim2_set);
  ASSERT_EQ(shards.close(), EXIT_SUCCESS);

  // The repeated line is not written and does not take a shard's turn.
  EXPECT_EQ(read(paths[0]), "#include \"kernel.tpp\"\n\n"
                            "template decltype(kernel<5, specfem::tags::Tags<"
                            "specfem::element::dimension_tag::dim2> >) "
                            "kernel<5, specfem::tags::Tags<"
                            "specfem::element::dimension_tag::dim2> >;\n");
  EXPECT_EQ(read(paths[1]), "#include \"kernel.tpp\"\n\n"
                            "template decltype(kernel<8, specfem::tags::Tags<"
                            "specfem::element::dimension_tag::dim2> >) "
                            "kernel<8, specfem::tags::Tags<"
                            "specfem::element::dimension_tag::dim2> >;\n");
}

TEST_F(InstantiationShardsTest, UnopenablePathFails) {
  std::string path = (directory_ / "missing" / "shard_0.cpp").string();
  const std::vector<char *> paths{ path.data() };
  specfem::tag_dispatch::InstantiationShards shards(paths, "kernel.tpp");
  shards.instantiate("kernel", 5,
                     specfem::tag_dispatch::dimension_set<
                         specfem::element::dimension_tag::dim2>{});
  EXPECT_EQ(shards.close(), EXIT_FAILURE);
  EXPECT_FALSE(std::filesystem::exists(path));
}

} // namespace specfem::tag_dispatch::instantiation_shards_tests_impl
