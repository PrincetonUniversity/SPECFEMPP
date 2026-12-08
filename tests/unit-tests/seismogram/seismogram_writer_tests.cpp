#include "specfem/element/tags.hpp"
#include "specfem/enums.hpp"
#include "specfem/enums/wavefield.hpp"
#include "specfem/program/context.hpp"
#include "specfem/runtime_configuration/writer/seismogram.hpp"
#include "specfem/seismogram.hpp"
#include "specfem/setup.hpp"
#include "specfem/utilities.hpp"
#include "test_macros.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace seismogram_test_impl {

struct MockSeismogramEntry {
  double time;
  std::vector<double> values;
};

struct MockStationInfo {
  std::string network_name;
  std::string station_name;
  int partition_index;
  std::vector<specfem::enums::wavefield> types;
  specfem::element::medium_tag medium =
      specfem::element::medium_tag::elastic_psv;

  const std::vector<specfem::enums::wavefield> &get_seismogram_types() const {
    return types;
  }
};

struct SeismogramRange {
  using value_type = std::pair<double, std::vector<double>>;

  const std::vector<MockSeismogramEntry> &entries;

  struct Iter {
    const std::vector<MockSeismogramEntry> *ptr;
    size_t idx;
    value_type operator*() const {
      return { ptr->at(idx).time, ptr->at(idx).values };
    }
    Iter &operator++() {
      ++idx;
      return *this;
    }
    bool operator!=(const Iter &o) const { return idx != o.idx; }
  };

  Iter begin() const { return { &entries, 0 }; }
  Iter end() const { return { &entries, entries.size() }; }
};

using StationRange = std::vector<MockStationInfo>;

template <specfem::element::dimension_tag DimTag> struct MockReceivers {
  static constexpr specfem::element::dimension_tag dimension_tag = DimTag;

  std::vector<MockStationInfo> station_list;
  std::map<std::string, std::vector<MockSeismogramEntry>> seismo_data;

  StationRange stations() const { return station_list; }

  SeismogramRange get_seismogram(const std::string &station_name,
                                 const std::string &network_name,
                                 specfem::enums::wavefield type) const {
    const std::string key = network_name + "." + station_name + "." +
                            std::to_string(static_cast<int>(type));
    auto it = seismo_data.find(key);
    if (it == seismo_data.end()) {
      static const std::vector<MockSeismogramEntry> empty;
      return { empty };
    }
    return { it->second };
  }

  void add_station(const std::string &net, const std::string &sta,
                   const std::vector<specfem::enums::wavefield> &types) {
    station_list.push_back({ net, sta, 0, types });
  }

  void add_seismogram(const std::string &net, const std::string &sta,
                      specfem::enums::wavefield type,
                      std::vector<MockSeismogramEntry> entries) {
    const std::string key =
        net + "." + sta + "." + std::to_string(static_cast<int>(type));
    seismo_data[key] = std::move(entries);
  }

  int get_nsteps() const {
    if (!seismo_data.empty())
      return static_cast<int>(seismo_data.begin()->second.size());
    return 0;
  }

  double get_t0() const {
    for (auto &[k, v] : seismo_data)
      if (!v.empty())
        return v.front().time;
    return 0.0;
  }

  double get_sample_interval() const {
    for (auto &[k, v] : seismo_data)
      if (v.size() >= 2)
        return v[1].time - v[0].time;
    return 1.0;
  }
};

std::vector<MockSeismogramEntry>
make_sinusoidal_seismogram(int npts, double dt, double omega, int ncomp) {
  std::vector<MockSeismogramEntry> entries;
  entries.reserve(npts);
  for (int i = 0; i < npts; ++i) {
    MockSeismogramEntry e;
    e.time = i * dt;
    e.values.resize(ncomp);
    for (int c = 0; c < ncomp; ++c)
      e.values[c] = std::sin((c + 1) * omega * e.time);
    entries.push_back(e);
  }
  return entries;
}

bool compare_files(const std::string &p1, const std::string &p2,
                   bool is_sac = false) {
  if (!is_sac) {
    // Parse ASCII seismogram columns and compare with is_close
    std::ifstream f1(p1);
    std::ifstream f2(p2);
    if (!f1.is_open() || !f2.is_open())
      return false;
    type_real t1, v1, t2, v2;
    while (f1 >> t1 >> v1) {
      if (!(f2 >> t2 >> v2))
        return false;
      if (!specfem::utilities::is_close(t1, t2) ||
          !specfem::utilities::is_close(v1, v2))
        return false;
    }
    type_real dummy;
    return !(f2 >> dummy);
  }

  // SAC: read binary and compare float samples with is_close
  std::ifstream f1(p1, std::ifstream::binary | std::ifstream::ate);
  std::ifstream f2(p2, std::ifstream::binary | std::ifstream::ate);

  if (f1.fail() || f2.fail())
    return false;
  if (f1.tellg() != f2.tellg())
    return false;
  size_t size = f1.tellg();

  f1.seekg(0, std::ifstream::beg);
  f2.seekg(0, std::ifstream::beg);

  std::vector<char> d1(size);
  std::vector<char> d2(size);
  f1.read(d1.data(), size);
  f2.read(d2.data(), size);

  const float *f1_data = reinterpret_cast<const float *>(d1.data());
  const float *f2_data = reinterpret_cast<const float *>(d2.data());
  for (size_t i = 0; i < size / sizeof(float); ++i) {
    if (i >= 110 && i <= 157) {
      // Ignore text header differences (e.g. KEVNM "SPECFEMPP" vs "-12345  ")
      continue;
    }
    // SAC integer header fields (-12345 undefined sentinel) reinterpreted as
    // float produce NaN; skip any position involving NaN.
    if (std::isnan(f1_data[i]) || std::isnan(f2_data[i]))
      continue;
    if (!specfem::utilities::is_close(f1_data[i], f2_data[i])) {
      std::cout << "Mismatch at float index " << i << ": " << f1_data[i]
                << " != " << f2_data[i] << "\n";
      return false;
    }
  }
  return true;
}

class SeismogramWriterEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
    context_ =
        std::make_unique<specfem::program::Context>(std::vector<std::string>{});
  }

  void TearDown() override { context_.reset(); }

private:
  std::unique_ptr<specfem::program::Context> context_;
};

class SeismogramWriterReferenceTest : public ::testing::Test {
protected:
  void SetUp() override {
    const auto *test = ::testing::UnitTest::GetInstance()->current_test_info();
    output_folder = std::filesystem::path("seismogram_writer_output") /
                    test->test_suite_name() / test->name();
    std::filesystem::remove_all(output_folder);
    std::filesystem::create_directories(output_folder);
    kOutDir = output_folder.string();
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(output_folder, error);
  }

  std::string kOutDir;
  std::filesystem::path output_folder;
};

TEST_F(SeismogramWriterReferenceTest, AsciiMatchesReference) {
  const int npts = 5;
  const double dt = 0.05;

  MockReceivers<specfem::element::dimension_tag::dim2> receivers;
  receivers.add_station("SY", "STA01",
                        { specfem::enums::wavefield::displacement });
  receivers.add_seismogram("SY", "STA01",
                           specfem::enums::wavefield::displacement,
                           make_sinusoidal_seismogram(npts, dt, 1.0, 2));

  specfem::seismogram::ChannelGenerator gen(dt);
  specfem::seismogram::write_seismogram<
      specfem::enums::seismogram_format::ascii>(receivers.stations(), receivers,
                                                gen, kOutDir);

  constexpr std::array<char, 2> kDim2 = { 'X', 'Z' };
  const auto files = gen.get_station_filenames(
      "SY", "STA01", "S2", specfem::enums::wavefield::displacement,
      std::span<const char>(kDim2));

  const std::vector<std::string> ref_files = {
    "seismogram/data/SY.STA01.S2.BXX.semd",
    "seismogram/data/SY.STA01.S2.BXZ.semd"
  };

  for (size_t comp = 0; comp < files.size(); ++comp) {
    const std::string written = kOutDir + "/" + files[comp];

    // For ASCII we compare file contents directly
    EXPECT_TRUE(compare_files(written, ref_files[comp]))
        << "Written file " << written << " does not match reference "
        << ref_files[comp];
  }
}

TEST_F(SeismogramWriterReferenceTest, AsciiRejectsInvalidOutputFolder) {
  MockReceivers<specfem::element::dimension_tag::dim2> receivers;
  receivers.add_station("SY", "INVALID_OUTPUT",
                        { specfem::enums::wavefield::displacement });
  receivers.add_seismogram("SY", "INVALID_OUTPUT",
                           specfem::enums::wavefield::displacement,
                           make_sinusoidal_seismogram(2, 0.05, 1.0, 2));
  specfem::seismogram::ChannelGenerator gen(0.05);

  // Avoid permission-based failures, which root can bypass.
  const auto blocked_folder =
      std::filesystem::path(kOutDir) / "ascii_invalid_output_folder";
  {
    std::ofstream blocker(blocked_folder);
    ASSERT_TRUE(blocker.is_open());
  }

  try {
    specfem::seismogram::write_seismogram<
        specfem::enums::seismogram_format::ascii>(
        receivers.stations(), receivers, gen, blocked_folder.string());
    ADD_FAILURE() << "Expected writing beneath a regular file to fail";
  } catch (const std::runtime_error &error) {
    EXPECT_NE(std::string(error.what())
                  .find("Could not open seismogram file: SY.INVALID_OUTPUT."),
              std::string::npos);
  }
  std::filesystem::remove(blocked_folder);
}

TEST_F(SeismogramWriterReferenceTest, AsciiRoundTripsTypeReal) {
  const int npts = 4;
  const double dt = 1.0 / 3.0;

  const type_real one_plus_eps =
      type_real(1) + std::numeric_limits<type_real>::epsilon();
  const type_real above_tenth = std::nextafter(type_real(0.1), type_real(1));

  std::vector<MockSeismogramEntry> entries(npts);
  for (int i = 0; i < npts; ++i) {
    entries[i].time = i * dt;
    entries[i].values = { static_cast<double>(one_plus_eps) * (i + 1),
                          static_cast<double>(above_tenth) / (i + 1) };
  }

  MockReceivers<specfem::element::dimension_tag::dim2> receivers;
  receivers.add_station("SY", "STA02",
                        { specfem::enums::wavefield::displacement });
  receivers.add_seismogram("SY", "STA02",
                           specfem::enums::wavefield::displacement, entries);

  specfem::seismogram::ChannelGenerator gen(dt);
  specfem::seismogram::write_seismogram<
      specfem::enums::seismogram_format::ascii>(receivers.stations(), receivers,
                                                gen, kOutDir);

  constexpr std::array<char, 2> kDim2 = { 'X', 'Z' };
  const auto files = gen.get_station_filenames(
      "SY", "STA02", "S2", specfem::enums::wavefield::displacement,
      std::span<const char>(kDim2));
  ASSERT_EQ(files.size(), 2);

  for (size_t comp = 0; comp < files.size(); ++comp) {
    const std::string written = kOutDir + "/" + files[comp];

    std::ifstream file(written);
    ASSERT_TRUE(file.is_open()) << "Could not open " << written;

    int step = 0;
    type_real time, value;
    while (file >> time >> value) {
      ASSERT_LT(step, npts) << written << " has too many rows";
      // A tolerance would hide the precision loss this test detects.
      EXPECT_EQ(time, static_cast<type_real>(entries[step].time))
          << written << ", row " << step;
      EXPECT_EQ(value, static_cast<type_real>(entries[step].values[comp]))
          << written << ", row " << step;
      ++step;
    }
    EXPECT_EQ(step, npts) << written << " has too few rows";
  }
}

TEST_F(SeismogramWriterReferenceTest, SacMatchesReference) {
  const int npts = 5;
  const double dt = 0.05;

  MockReceivers<specfem::element::dimension_tag::dim2> receivers;
  receivers.add_station("SY", "STA01",
                        { specfem::enums::wavefield::displacement });
  receivers.add_seismogram("SY", "STA01",
                           specfem::enums::wavefield::displacement,
                           make_sinusoidal_seismogram(npts, dt, 1.0, 2));

  specfem::seismogram::ChannelGenerator gen(dt);
  specfem::seismogram::write_seismogram<specfem::enums::seismogram_format::sac>(
      receivers.stations(), receivers, gen, kOutDir);

  constexpr std::array<char, 2> kDim2 = { 'X', 'Z' };
  const auto base_files = gen.get_station_filenames(
      "SY", "STA01", "S2", specfem::enums::wavefield::displacement,
      std::span<const char>(kDim2));

  const std::vector<std::string> ref_files = {
    "seismogram/data/SY.STA01.S2.BXX.sac", "seismogram/data/SY.STA01.S2.BXZ.sac"
  };

  for (size_t comp = 0; comp < base_files.size(); ++comp) {
    auto dot = base_files[comp].rfind('.');
    auto sac_fname =
        (dot == std::string::npos ? base_files[comp]
                                  : base_files[comp].substr(0, dot)) +
        ".sac";
    const std::string written = kOutDir + "/" + sac_fname;

    EXPECT_TRUE(compare_files(written, ref_files[comp], true))
        << "Written file " << written << " does not match reference "
        << ref_files[comp];
  }
}

TEST_F(SeismogramWriterReferenceTest, Dim3ChannelOrientationFollowsMesh) {
  const double dt = 0.05; // 20 Hz -> band code "B"

  const MockStationInfo station{
    "SY", "STA01", 0, { specfem::enums::wavefield::displacement }
  };

  // UTM-projected mesh -> geographic E/N/Z channels (X->E, Y->N, Z->Z).
  specfem::seismogram::ChannelGenerator utm_gen(
      dt, 1, /*frame=*/specfem::enums::coordinate_frame::geographic);
  const auto utm_files =
      utm_gen.get_station_filenames<specfem::element::dimension_tag::dim3>(
          station, specfem::enums::wavefield::displacement);
  const std::vector<std::string> expected_utm = { "SY.STA01.S3.BXE.semd",
                                                  "SY.STA01.S3.BXN.semd",
                                                  "SY.STA01.S3.BXZ.semd" };
  EXPECT_EQ(utm_files, expected_utm);

  // Cartesian mesh -> X/Y/Z channels.
  specfem::seismogram::ChannelGenerator cart_gen(
      dt, 1, /*frame=*/specfem::enums::coordinate_frame::cartesian);
  const auto cart_files =
      cart_gen.get_station_filenames<specfem::element::dimension_tag::dim3>(
          station, specfem::enums::wavefield::displacement);
  const std::vector<std::string> expected_cart = { "SY.STA01.S3.BXX.semd",
                                                   "SY.STA01.S3.BXY.semd",
                                                   "SY.STA01.S3.BXZ.semd" };
  EXPECT_EQ(cart_files, expected_cart);
}

TEST_F(SeismogramWriterReferenceTest, SacPreservesTimingAndOrientation) {
  using specfem::element::dimension_tag;
  using specfem::enums::coordinate_frame;
  using specfem::enums::seismogram_format;
  using specfem::enums::wavefield;

  MockReceivers<dimension_tag::dim3> receivers;
  receivers.add_station("SY", "STA", { wavefield::displacement });
  receivers.add_seismogram("SY", "STA", wavefield::displacement,
                           { { -0.5, { 1, 2, 3 } }, { -0.25, { 4, 5, 6 } } });

  specfem::seismogram::ChannelGenerator gen(0.125, 2,
                                            coordinate_frame::geographic);
  const auto utc = specfem::datetime::make(2024, 3, 1, 2, 3, 4.125);
  specfem::seismogram::write_seismogram<seismogram_format::sac>(
      receivers.stations(), receivers, gen, kOutDir, utc);

  const std::array<std::string, 3> channels{ "MXE", "MXN", "MXZ" };
  const std::array<float, 3> azimuths{ 90, 0, 0 };
  const std::array<float, 3> inclinations{ 90, 90, 0 };
  for (std::size_t component = 0; component < channels.size(); ++component) {
    std::ifstream file(output_folder /
                           ("SY.STA.S3." + channels[component] + ".sac"),
                       std::ios::binary);
    std::array<float, 70> floats{};
    std::array<std::int32_t, 40> integers{};
    std::array<char, 192> text{};
    std::array<float, 2> values{};
    file.read(reinterpret_cast<char *>(floats.data()), sizeof(floats));
    file.read(reinterpret_cast<char *>(integers.data()), sizeof(integers));
    file.read(text.data(), text.size());
    file.read(reinterpret_cast<char *>(values.data()), sizeof(values));
    ASSERT_TRUE(file);
    EXPECT_EQ(file.peek(), std::ifstream::traits_type::eof());
    EXPECT_FLOAT_EQ(floats[0], 0.25f);
    EXPECT_FLOAT_EQ(floats[5], -0.5f);
    EXPECT_FLOAT_EQ(floats[6], -0.25f);
    EXPECT_FLOAT_EQ(floats[57], azimuths[component]);
    EXPECT_FLOAT_EQ(floats[58], inclinations[component]);
    EXPECT_EQ(
        (std::array<std::int32_t, 6>{ integers[0], integers[1], integers[2],
                                      integers[3], integers[4], integers[5] }),
        (std::array<std::int32_t, 6>{ 2024, 61, 2, 3, 4, 125 }));
    EXPECT_EQ(integers[9], 2);
    EXPECT_EQ(std::string(text.data() + 160, 3), channels[component]);
    EXPECT_FLOAT_EQ(values[0], 1.0f + component);
    EXPECT_FLOAT_EQ(values[1], 4.0f + component);
  }
}

using Format = specfem::enums::seismogram_format;
using Ascii = std::integral_constant<Format, Format::ascii>;
using Sac = std::integral_constant<Format, Format::sac>;

template <typename FormatTag>
class SeismogramFormatTest : public SeismogramWriterReferenceTest {};

using Formats = ::testing::Types<Ascii, Sac>;
TYPED_TEST_SUITE(SeismogramFormatTest, Formats);

TYPED_TEST(SeismogramFormatTest, EmptyInputWritesNoFiles) {
  using specfem::element::dimension_tag;
  using specfem::enums::wavefield;

  MockReceivers<dimension_tag::dim2> receivers;
  specfem::seismogram::ChannelGenerator gen(0.05);
  specfem::seismogram::write_seismogram<TypeParam::value>(
      receivers.stations(), receivers, gen, this->kOutDir);
  receivers.add_station("SY", "NO_TYPES", {});
  receivers.add_station("SY", "NO_SAMPLES", { wavefield::pressure });
  specfem::seismogram::write_seismogram<TypeParam::value>(
      receivers.stations(), receivers, gen, this->kOutDir);
  EXPECT_TRUE(std::filesystem::is_empty(this->output_folder));
}

TYPED_TEST(SeismogramFormatTest, SingleSampleWritesOneFilePerScalarTrace) {
  using specfem::element::dimension_tag;
  using specfem::element::medium_tag;
  using specfem::enums::wavefield;

  MockReceivers<dimension_tag::dim2> receivers;
  receivers.add_station("SY", "PRESSURE", { wavefield::pressure });
  receivers.add_seismogram("SY", "PRESSURE", wavefield::pressure,
                           { { 0, { 4 } } });
  receivers.add_station("SY", "SH", { wavefield::displacement });
  receivers.station_list.back().medium = medium_tag::elastic_sh;
  receivers.add_seismogram("SY", "SH", wavefield::displacement,
                           { { 0, { 8 } } });
  specfem::seismogram::ChannelGenerator gen(0.05);
  specfem::seismogram::write_seismogram<TypeParam::value>(
      receivers.stations(), receivers, gen, this->kOutDir);

  std::map<std::string, std::uintmax_t> files;
  for (const auto &file :
       std::filesystem::directory_iterator(this->output_folder)) {
    files.emplace(file.path().filename().string(), file.file_size());
  }
  ASSERT_EQ(files.size(), 2);
  if constexpr (TypeParam::value == Format::ascii) {
    for (const auto &[filename, expected] :
         { std::pair{ "SY.PRESSURE.S2.BXP.semp", 4.0 },
           std::pair{ "SY.SH.S2.BXY.semd", 8.0 } }) {
      std::ifstream file(this->output_folder / filename);
      double time, value;
      ASSERT_TRUE(file >> time >> value);
      EXPECT_NEAR(time, 0.0, 1e-6);
      EXPECT_NEAR(value, expected, 1e-6);
      EXPECT_FALSE(file >> time);
    }
  } else {
    EXPECT_EQ(files["SY.PRESSURE.S2.BXP.sac"], 632 + sizeof(float));
    EXPECT_EQ(files["SY.SH.S2.BXY.sac"], 632 + sizeof(float));
  }
}

TEST_F(SeismogramWriterReferenceTest, AsciiWritesDim3CartesianComponents) {
  using specfem::element::dimension_tag;
  using specfem::enums::wavefield;

  MockReceivers<dimension_tag::dim3> receivers;
  receivers.add_station("SY", "STA", { wavefield::displacement });
  receivers.add_seismogram("SY", "STA", wavefield::displacement,
                           { { 0.125, { 1, 2, 3 } } });
  specfem::seismogram::ChannelGenerator gen(0.05);
  specfem::seismogram::write_seismogram<Format::ascii>(receivers.stations(),
                                                       receivers, gen, kOutDir);
  const std::array<std::string, 3> channels{ "BXX", "BXY", "BXZ" };
  for (std::size_t component = 0; component < channels.size(); ++component) {
    std::ifstream file(output_folder /
                       ("SY.STA.S3." + channels[component] + ".semd"));
    double time, value;
    ASSERT_TRUE(file >> time >> value);
    EXPECT_NEAR(time, 0.125, 1e-6);
    EXPECT_NEAR(value, 1.0 + component, 1e-6);
  }
}

TEST_F(SeismogramWriterReferenceTest, SacRejectsInvalidOutputFolder) {
  MockReceivers<specfem::element::dimension_tag::dim3> receivers;
  const auto pressure = specfem::enums::wavefield::pressure;
  receivers.add_station("SY", "INVALID", { pressure });
  receivers.add_seismogram("SY", "INVALID", pressure, { { 0, { 1 } } });
  specfem::seismogram::ChannelGenerator gen(0.05);
  EXPECT_THROW(specfem::seismogram::write_seismogram<Format::sac>(
                   receivers.stations(), receivers, gen,
                   (output_folder / "missing").string()),
               std::runtime_error);
}

TEST(SeismogramFactory, RejectsUnsupportedFormats) {
  for (const auto *format : { "SU", "unknown" }) {
    specfem::runtime_configuration::seismogram config(format, ".",
                                                      std::nullopt);
    EXPECT_THROW(config.instantiate_seismogram_writer(0.05, 0.0, 1),
                 std::runtime_error);
  }
}

TEST(ChannelGeneratorTest, Dim2ScalarSeismogramsWriteSingleYChannel) {
  const double dt = 0.05; // 20 Hz -> band code "B"
  specfem::seismogram::ChannelGenerator gen(dt);

  const MockStationInfo sh_station{ "SY",
                                    "STA01",
                                    0,
                                    { specfem::enums::wavefield::displacement },
                                    specfem::element::medium_tag::elastic_sh };
  const MockStationInfo psv_station{
    "SY", "STA01", 0, { specfem::enums::wavefield::displacement }
  };

  // SH: displacement is the out-of-plane scalar, curl lies in plane.
  EXPECT_EQ(gen.get_station_filenames<specfem::element::dimension_tag::dim2>(
                sh_station, specfem::enums::wavefield::displacement),
            (std::vector<std::string>{ "SY.STA01.S2.BXY.semd" }));
  EXPECT_EQ(gen.get_station_filenames<specfem::element::dimension_tag::dim2>(
                sh_station, specfem::enums::wavefield::curl),
            (std::vector<std::string>{ "SY.STA01.S2.BXX.semc",
                                       "SY.STA01.S2.BXZ.semc" }));

  // P-SV (default medium): displacement in plane, rotation out of plane.
  EXPECT_EQ(gen.get_station_filenames<specfem::element::dimension_tag::dim2>(
                psv_station, specfem::enums::wavefield::displacement),
            (std::vector<std::string>{ "SY.STA01.S2.BXX.semd",
                                       "SY.STA01.S2.BXZ.semd" }));
  EXPECT_EQ(gen.get_station_filenames<specfem::element::dimension_tag::dim2>(
                psv_station, specfem::enums::wavefield::rotation),
            (std::vector<std::string>{ "SY.STA01.S2.BXY.semr" }));
  EXPECT_EQ(gen.get_station_filenames<specfem::element::dimension_tag::dim2>(
                psv_station, specfem::enums::wavefield::pressure),
            (std::vector<std::string>{ "SY.STA01.S2.BXP.semp" }));
}

} // namespace seismogram_test_impl

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(
      new seismogram_test_impl::SeismogramWriterEnvironment);
  return RUN_ALL_TESTS();
}
