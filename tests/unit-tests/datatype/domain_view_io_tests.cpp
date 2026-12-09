// Domain views with the interim checkpoint helpers and the sub-block staging
// used by the dataset backends. Linked into io_framework_tests, whose main
// initializes Kokkos.
#include "../collapse_failures.hpp"
#include "specfem/datatype/domain_view.hpp"
#include "specfem/io.hpp"
#include "specfem/io/impl/checkpoint_tile_width.hpp"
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

TEST(DomainDatasetRoundTrip, StorageViewCoversThePhysicalSpan) {
  const io_impl::HostDomainView<4> tiled("tiled", 7, 3, 2);
  specfem::experimental::layout::fill(tiled, -1.0);
  io_impl::fill_logical(tiled);
  const auto storage = specfem::datatype::storage_view(tiled);
  static_assert(decltype(storage)::rank() == 1);
  static_assert(decltype(storage)::memory_traits::is_unmanaged);
  // Two tiles of 4 lanes over 3 x 2 points, padding included.
  EXPECT_EQ(storage.extent(0), 48u);
  EXPECT_EQ(storage.data(), tiled.flat_storage().data());
  COLLAPSE_FAILURES("tiled storage");
  std::size_t padding = 0;
  for (std::size_t i = 0; i < storage.extent(0); ++i) {
    padding += storage(i) == -1.0 ? 1 : 0;
  }
  EXPECT_EQ(padding, 6u);
  for (std::size_t e = 0; e < 7; ++e)
    for (std::size_t z = 0; z < 3; ++z)
      for (std::size_t x = 0; x < 2; ++x)
        EXPECT_NEAR(storage(e % 4 + 4 * (z + 3 * x) + 24 * (e / 4)),
                    io_impl::value(e, z, x), 1e-12);
}

TEST(DomainDatasetRoundTrip, TileWidthFollowsTheViewLayout) {
  const io_impl::HostDomainView<4> tiled("tiled", 7, 3, 2);
  const io_impl::HostDomainView<32> gpu_tile("gpu_tile", 7, 3, 2);
  const io_impl::HostDomainView<1> untiled("untiled", 7, 3, 2);
  // Explicit tiles keep their width on every backend, including CPU.
  EXPECT_EQ(specfem::datatype::storage_tile_width(tiled), 4u);
  EXPECT_EQ(specfem::datatype::storage_tile_width(gpu_tile), 32u);
  // Untiled LayoutLeft is one tile spanning every element, also on tiled
  // builds.
  EXPECT_EQ(specfem::datatype::storage_tile_width(untiled), 7u);
  // The production alias keeps the stamps of existing checkpoint files: the
  // element count on CPU, 32 on CUDA and 64 on HIP.
  const specfem::datatype::DomainView<double, 3, Kokkos::HostSpace> field(
      "field", 7, 3, 2);
  EXPECT_EQ(specfem::datatype::storage_tile_width(field),
            specfem::datatype::domain_tile_size > 1
                ? specfem::datatype::domain_tile_size
                : 7u);
}

TEST(DomainDatasetRoundTrip, WriterRejectsMixedTileWidths) {
  const io_impl::HostDomainView<4> first("first", 7, 3, 2);
  const io_impl::HostDomainView<4> second("second", 9, 3, 2);
  const io_impl::HostDomainView<1> untiled("untiled", 7, 3, 2);
  specfem::io::impl::CheckpointTileWidth width;
  EXPECT_EQ(width.value(), 0u);
  width.record("first", first);
  width.record("second", second);
  EXPECT_EQ(width.value(), 4u);
  EXPECT_THROW(width.record("untiled", untiled), std::runtime_error);

  // Untiled views stamp their element count, so counts must agree.
  specfem::io::impl::CheckpointTileWidth untiled_width;
  untiled_width.record("untiled", untiled);
  const io_impl::HostDomainView<1> fewer("fewer", 5, 3, 2);
  EXPECT_THROW(untiled_width.record("fewer", fewer), std::runtime_error);
}

TEST(DomainDatasetRoundTrip, RawStorageRoundTrip) {
  const io_impl::OutputDirectory directory("test_domain_view_raw_storage");
  const io_impl::HostDomainView<4> source("source", 7, 3, 2);
  specfem::experimental::layout::fill(source, -1.0);
  io_impl::fill_logical(source);
  {
    specfem::io_backends::NPY<specfem::io::write>::File file(directory.path());
    file.createDataset("raw", specfem::datatype::storage_view(source)).write();
    file.flush();
  }
  const io_impl::HostDomainView<4> restored("restored", source.layout());
  {
    specfem::io_backends::NPY<specfem::io::read>::File file(directory.path());
    file.openDataset("raw", specfem::datatype::storage_view(restored)).read();
  }
  COLLAPSE_FAILURES("raw storage");
  for (std::size_t offset = 0; offset < source.required_span_size(); ++offset)
    EXPECT_NEAR(restored.at_offset(offset), source.at_offset(offset), 1e-12)
        << offset;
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
