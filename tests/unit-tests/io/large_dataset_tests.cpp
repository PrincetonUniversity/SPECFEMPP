#include "SPECFEM_Environment.hpp"
#include "specfem/io.hpp"
#include "specfem/io_backends/impl/element_count.hpp"
#include <Kokkos_Core.hpp>
#include <boost/filesystem.hpp>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Removes a per-test output directory or file on scope exit.
class OutputGuard {
public:
  explicit OutputGuard(std::string path) : path_(std::move(path)) { remove(); }
  ~OutputGuard() { remove(); }
  const std::string &path() const { return path_; }

private:
  void remove() {
    if (boost::filesystem::exists(path_))
      boost::filesystem::remove_all(path_);
  }
  std::string path_;
};

// Path of the single file with the given extension below a directory.
static boost::filesystem::path find_file(const std::string &directory,
                                         const std::string &extension) {
  for (boost::filesystem::recursive_directory_iterator entry(directory), end;
       entry != end; ++entry) {
    if (entry->path().extension() == extension) {
      return entry->path();
    }
  }
  throw std::runtime_error("no " + extension + " file in " + directory);
}

// Stacey boundary values that first exposed the 32-bit element count.
TEST(ElementCountTest, CountsBeyondInt32) {
  const std::vector<std::size_t> extents = { 5045, 5, 5, 5, 1300, 3 };
  EXPECT_EQ(specfem::io_backends::impl::element_count(extents),
            std::size_t{ 2459437500 });

  const std::vector<int> int_extents = { 5045, 5, 5, 5, 1300, 3 };
  EXPECT_EQ(specfem::io_backends::impl::element_count(int_extents),
            std::size_t{ 2459437500 });
}

TEST(ElementCountTest, RankZeroHasOneElement) {
  EXPECT_EQ(
      specfem::io_backends::impl::element_count(std::vector<std::size_t>{}),
      std::size_t{ 1 });
}

TEST(TruncatedDatasetTest, NPYReadThrows) {
  OutputGuard guard("test_truncated_dataset_npy");
  using ViewType = Kokkos::View<double *, Kokkos::HostSpace>;
  const std::size_t size = 100;
  ViewType data("data", size);

  {
    specfem::io_backends::NPY<specfem::io::write>::File file(guard.path());
    file.createDataset<ViewType>("data", data).write();
    file.flush();
  }

  const auto path = find_file(guard.path(), ".npy");
  boost::filesystem::resize_file(path, boost::filesystem::file_size(path) -
                                           sizeof(double));

  ViewType read_data("read_data", size);
  specfem::io_backends::NPY<specfem::io::read>::File file(guard.path());
  auto dataset = file.openDataset<ViewType>("data", read_data);
  EXPECT_THROW(dataset.read(), std::runtime_error);
}

TEST(TruncatedDatasetTest, ASCIIReadThrows) {
  OutputGuard guard("test_truncated_dataset_ascii");
  using ViewType = Kokkos::View<bool *, Kokkos::HostSpace>;
  const std::size_t size = 100;
  ViewType data("data", size);

  {
    specfem::io_backends::ASCII<specfem::io::write>::File file(guard.path());
    file.createDataset<ViewType>("data", data).write();
    file.flush();
  }

  const auto path = find_file(guard.path(), ".txt");
  boost::filesystem::resize_file(path, boost::filesystem::file_size(path) / 2);

  ViewType read_data("read_data", size);
  specfem::io_backends::ASCII<specfem::io::read>::File file(guard.path());
  auto dataset = file.openDataset<ViewType>("data", read_data);
  EXPECT_THROW(dataset.read(), std::runtime_error);
}

#ifndef NO_NPZ
// The size check runs before the payload is touched, so the extents may claim
// more data than the buffer holds.
TEST(OversizedDatasetTest, NPZWriteThrowsBeyond4GiB) {
  const std::string name = "test_oversized_dataset_npz";
  OutputGuard guard(name + ".npz");
  const double value = 0.0;
  const std::vector<std::size_t> extents = { std::size_t{ 1 } << 29 };

  specfem::io_backends::NPZ<specfem::io::write>::File file(name);
  EXPECT_THROW(file.write(&value, extents, "data.npy", false),
               std::runtime_error);
}
#endif

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  return RUN_ALL_TESTS();
}
