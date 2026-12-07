#include "specfem/seismogram/reader.hpp"
#include "specfem/source_time_functions/external.hpp"
#include <Kokkos_Core.hpp>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace seismogram_test_impl {

using Format = specfem::enums::seismogram_format;
using HostSamples = Kokkos::View<type_real **, Kokkos::LayoutRight,
                                 Kokkos::DefaultHostExecutionSpace>;

class ComponentFile {
public:
  ComponentFile(std::string filename, const std::string &contents)
      : path(std::move(filename)) {
    std::ofstream file(path);
    file << contents;
    if (!file)
      throw std::runtime_error("Could not write fixture " + path);
  }

  ~ComponentFile() {
    std::error_code error;
    std::filesystem::remove(path, error);
  }

  const std::string path;
};

TEST(SeismogramReader, FillsCallerHostView) {
  const ComponentFile file("reader_valid.semd", "-0.5 3\n0 -2\n");
  HostSamples samples("samples", 2, 2);
  specfem::seismogram::Reader(file.path, Format::ascii, samples).read();
  EXPECT_NEAR(samples(0, 0), -0.5, 1e-6);
  EXPECT_NEAR(samples(0, 1), 3.0, 1e-6);
  EXPECT_NEAR(samples(1, 0), 0.0, 1e-6);
  EXPECT_NEAR(samples(1, 1), -2.0, 1e-6);
}

TEST(SeismogramReader, AcceptsEmptyFileWithZeroRows) {
  const ComponentFile file("reader_empty.semd", "");
  HostSamples samples("samples", 0, 2);
  EXPECT_NO_THROW(
      specfem::seismogram::Reader(file.path, Format::ascii, samples).read());
}

TEST(SeismogramReader, RejectsMalformedRows) {
  const ComponentFile file("reader_malformed.semd", "0 invalid\n");
  HostSamples samples("samples", 1, 2);
  EXPECT_THROW(
      specfem::seismogram::Reader(file.path, Format::ascii, samples).read(),
      std::runtime_error);
}

TEST(SeismogramReader, RejectsWrongRowCount) {
  const ComponentFile file("reader_wrong_count.semd", "0 2\n");
  HostSamples samples("samples", 2, 2);
  EXPECT_THROW(
      specfem::seismogram::Reader(file.path, Format::ascii, samples).read(),
      std::runtime_error);
}

TEST(SeismogramReader, RejectsMissingFile) {
  HostSamples samples("samples", 1, 2);
  EXPECT_THROW(
      specfem::seismogram::Reader("missing/reader.semd", Format::ascii, samples)
          .read(),
      std::runtime_error);
}

TEST(SeismogramReader, RejectsUnsupportedFormats) {
  const ComponentFile file("reader_wrong_format.semd", "0 2\n");
  HostSamples samples("samples", 1, 2);
  for (const auto format : { Format::sac, Format::seismic_unix }) {
    EXPECT_THROW(specfem::seismogram::Reader(file.path, format, samples).read(),
                 std::runtime_error);
  }
}

TEST(ExternalSeismogram, LoadsPressureSamples) {
  const ComponentFile file("external_pressure.semp", "-0.5 3\n0 -2\n");

  YAML::Node config;
  config["format"] = "ASCII";
  config["stf"]["P-component"] = file.path;
  specfem::source_time_functions::external source(config, 2, 0.5);
  Kokkos::View<type_real **, Kokkos::LayoutRight, Kokkos::HostSpace> samples(
      "pressure", 2, 1);
  source.compute_source_time_function(-0.5, 0.5, 2, samples);

  EXPECT_NEAR(samples(0, 0), 3.0, 1e-6);
  EXPECT_NEAR(samples(1, 0), -2.0, 1e-6);
}

TEST(ExternalSeismogram, MapsVectorComponentsAndZerosMissingOnes) {
  const ComponentFile x("external_x.semd", "-0.5 1\n0 2\n");
  const ComponentFile z("external_z.semd", "-0.5 3\n0 4\n");
  YAML::Node config;
  config["format"] = "ASCII";
  config["stf"]["X-component"] = x.path;
  config["stf"]["Z-component"] = z.path;
  specfem::source_time_functions::external source(config, 2, 0.5);
  HostSamples plane("plane", 2, 2);
  HostSamples volume("volume", 2, 3);
  Kokkos::deep_copy(volume, type_real(99));
  source.compute_source_time_function(-0.5, 0.5, 2, plane);
  source.compute_source_time_function(-0.5, 0.5, 2, volume);
  for (int row = 0; row < 2; ++row) {
    EXPECT_NEAR(plane(row, 0), 1 + row, 1e-6);
    EXPECT_NEAR(plane(row, 1), 3 + row, 1e-6);
    EXPECT_NEAR(volume(row, 0), 1 + row, 1e-6);
    EXPECT_NEAR(volume(row, 1), 0, 1e-6);
    EXPECT_NEAR(volume(row, 2), 3 + row, 1e-6);
  }
}

TEST(ExternalSeismogram, RejectsTimingMismatch) {
  const ComponentFile file("external_timing.semp", "-0.5 3\n0 -2\n");
  YAML::Node config;
  config["format"] = "ASCII";
  config["stf"]["P-component"] = file.path;
  specfem::source_time_functions::external source(config, 2, 0.5);
  HostSamples samples("pressure", 2, 1);
  EXPECT_THROW(source.compute_source_time_function(0.0, 0.5, 2, samples),
               std::runtime_error);
  EXPECT_THROW(source.compute_source_time_function(-0.5, 1.0, 2, samples),
               std::runtime_error);
}

class KokkosEnvironment : public ::testing::Environment {
public:
  void SetUp() override { Kokkos::initialize(); }
  void TearDown() override { Kokkos::finalize(); }
};

} // namespace seismogram_test_impl

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new seismogram_test_impl::KokkosEnvironment);
  return RUN_ALL_TESTS();
}
