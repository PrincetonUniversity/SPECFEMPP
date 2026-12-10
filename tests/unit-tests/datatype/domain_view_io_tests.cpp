// Domain views with the interim checkpoint helpers and the sub-block staging
// used by the dataset backends. Linked into io_framework_tests, whose main
// initializes Kokkos.
#include "../collapse_failures.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/io.hpp"
#include "specfem/io/impl/sub_block.hpp"
#include <Kokkos_Core.hpp>
#include <boost/filesystem.hpp>
#include <cstddef>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace specfem::testing::domain_view_io_impl {

template <std::size_t B, std::size_t Rank = 3>
using HostDomainView = specfem::experimental::layout::ManagedView<
    double,
    specfem::datatype::DomainLayout<Kokkos::dextents<std::size_t, Rank>, B>,
    Kokkos::HostSpace>;

double value(std::size_t e, std::size_t z, std::size_t x);

template <typename View> void fill_logical(const View &view);

// Removes a per-test output directory on scope exit.
class OutputDirectory {
public:
  explicit OutputDirectory(std::string path);
  ~OutputDirectory();
  const std::string &path() const { return path_; }

private:
  std::string path_;
};

} // namespace specfem::testing::domain_view_io_impl

namespace io_impl = specfem::testing::domain_view_io_impl;

double specfem::testing::domain_view_io_impl::value(std::size_t e,
                                                    std::size_t z,
                                                    std::size_t x) {
  return 1000.0 * e + 10.0 * z + x + 1.0;
}

template <typename View>
void specfem::testing::domain_view_io_impl::fill_logical(const View &view) {
  for (std::size_t e = 0; e < view.extent(0); ++e)
    for (std::size_t z = 0; z < view.extent(1); ++z)
      for (std::size_t x = 0; x < view.extent(2); ++x)
        view(e, z, x) = value(e, z, x);
}

specfem::testing::domain_view_io_impl::OutputDirectory::OutputDirectory(
    std::string path)
    : path_(std::move(path)) {
  boost::filesystem::remove_all(path_);
}

specfem::testing::domain_view_io_impl::OutputDirectory::~OutputDirectory() {
  boost::filesystem::remove_all(path_);
}

TEST(DomainDatasetRoundTrip, TiledWriteReadsBackIntoUntiledView) {
  const io_impl::OutputDirectory directory("test_domain_view_sub_block");
  const io_impl::HostDomainView<4> tiled("tiled", 7, 3, 2);
  io_impl::fill_logical(tiled);
  {
    specfem::io_backends::NPY<specfem::io::write>::File file(directory.path());
    const auto block =
        specfem::io::impl::extract_sub_block(tiled, "kappa", 0, 7);
    file.createDataset("kappa", block).write();
    file.flush();
  }
  const io_impl::HostDomainView<1> untiled("untiled", 7, 3, 2);
  specfem::experimental::layout::fill(untiled, 0.0);
  {
    specfem::io_backends::NPY<specfem::io::read>::File file(directory.path());
    auto block = specfem::io::impl::make_sub_block(untiled, "kappa", 7);
    file.openDataset("kappa", block).read();
    specfem::io::impl::insert_sub_block(untiled, block, 0);
  }
  COLLAPSE_FAILURES("untiled read");
  for (std::size_t e = 0; e < 7; ++e)
    for (std::size_t z = 0; z < 3; ++z)
      for (std::size_t x = 0; x < 2; ++x)
        EXPECT_NEAR(untiled(e, z, x), io_impl::value(e, z, x), 1e-12)
            << "(" << e << ", " << z << ", " << x << ")";
}
