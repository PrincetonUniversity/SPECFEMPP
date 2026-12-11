#include "SPECFEM_Environment.hpp"
#include "test_macros.hpp"
#include <Kokkos_Core.hpp>
#include <boost/filesystem.hpp>
#include <gtest/gtest.h>

// Include all I/O framework headers
#include "../collapse_failures.hpp"
#include "layout_oracle.hpp"
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/io.hpp"
#include "specfem/io/impl/layout_view.hpp"

// Test utilities
#include <fstream>
#include <type_traits>
#include <vector>

namespace fs = boost::filesystem;

// Helper to get write type from read type
template <typename ReadType> struct GetWriteType;

template <>
struct GetWriteType<specfem::io_backends::ASCII<specfem::io::read>> {
  using type = specfem::io_backends::ASCII<specfem::io::write>;
};
template <> struct GetWriteType<specfem::io_backends::HDF5<specfem::io::read>> {
  using type = specfem::io_backends::HDF5<specfem::io::write>;
};
template <>
struct GetWriteType<specfem::io_backends::ADIOS2<specfem::io::read>> {
  using type = specfem::io_backends::ADIOS2<specfem::io::write>;
};
template <> struct GetWriteType<specfem::io_backends::NPY<specfem::io::read>> {
  using type = specfem::io_backends::NPY<specfem::io::write>;
};
template <> struct GetWriteType<specfem::io_backends::NPZ<specfem::io::read>> {
  using type = specfem::io_backends::NPZ<specfem::io::write>;
};

// Base test class
class IOFrameworkTestBase : public ::testing::Test {
protected:
  // Generate unique filename based on I/O type and test name to avoid conflicts
  // during parallel execution
  template <typename IOType>
  std::string getTestFileName(const std::string &test_name) {
    std::string base_name;
    if constexpr (std::is_same_v<IOType, specfem::io_backends::ASCII<
                                             specfem::io::write>>) {
      base_name = "test_ascii_write";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::ASCII<
                                                    specfem::io::read>>) {
      base_name = "test_ascii_read";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::HDF5<
                                                    specfem::io::write>>) {
      base_name = "test_hdf5_write";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::HDF5<
                                                    specfem::io::read>>) {
      base_name = "test_hdf5_read";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::ADIOS2<
                                                    specfem::io::write>>) {
      base_name = "test_adios2_write";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::ADIOS2<
                                                    specfem::io::read>>) {
      base_name = "test_adios2_read";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::NPY<
                                                    specfem::io::write>>) {
      base_name = "test_npy_write";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::NPY<
                                                    specfem::io::read>>) {
      base_name = "test_npy_read";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::NPZ<
                                                    specfem::io::write>>) {
      base_name = "test_npz_write";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::NPZ<
                                                    specfem::io::read>>) {
      base_name = "test_npz_read";
    } else {
      base_name = "test_unknown";
    }
    return base_name + "_" + test_name;
  }

  // Clean up files/directories for a specific test filename
  template <typename IOType> void cleanup(const std::string &test_name) {
    std::string base_name = getTestFileName<IOType>(test_name);
    std::vector<std::string> patterns = { base_name, base_name + ".h5",
                                          base_name + ".bp",
                                          base_name + ".npz" };

    for (const auto &pattern : patterns) {
      fs::path path(pattern);
      if (fs::exists(path)) {
        if (fs::is_directory(path)) {
          fs::remove_all(path);
        } else {
          fs::remove(path);
        }
      }
    }
  }

  // Generate test data
  template <typename T> std::vector<T> generateTestData(size_t size) {
    std::vector<T> data(size);

    if constexpr (std::is_same_v<T, bool>) {
      // Special case for bool - create alternating pattern
      for (size_t i = 0; i < size; ++i) {
        data[i] = (i % 2 == 0);
      }
    } else if constexpr (std::is_integral_v<T>) {
      // Integer types
      for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<T>(i * 7 + 42); // Deterministic pattern
      }
    } else if constexpr (std::is_floating_point_v<T>) {
      // Floating point types
      for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<T>(i * 3.14159 + 2.718);
      }
    }

    return data;
  }

  // Compare two vectors with tolerance for floating point
  template <typename T>
  bool compareData(const std::vector<T> &expected, const std::vector<T> &actual,
                   double tolerance = 1e-10) {
    if (expected.size() != actual.size())
      return false;

    for (size_t i = 0; i < expected.size(); ++i) {
      if constexpr (std::is_floating_point_v<T>) {
        if (std::abs(expected[i] - actual[i]) > tolerance) {
          return false;
        }
      } else {
        if (expected[i] != actual[i]) {
          return false;
        }
      }
    }
    return true;
  }
};

// Test fixture template
template <typename IOType> class IOFrameworkTest : public IOFrameworkTestBase {
protected:
  void SetUp() override {
    std::string test_name = getCurrentTestName();
    cleanup<IOType>(test_name); // Clean up any leftover files
  }

  void TearDown() override {
    std::string test_name = getCurrentTestName();
    cleanup<IOType>(test_name); // Clean up after test
  }

  std::string getTestFile() {
    return this->template getTestFileName<IOType>(getCurrentTestName());
  }

private:
  std::string getCurrentTestName() {
    const ::testing::TestInfo *const test_info =
        ::testing::UnitTest::GetInstance()->current_test_info();
    return test_info->name();
  }
};

// Type list for all I/O frameworks - conditionally include based on available
// packages
using IOTypes =
    ::testing::Types<specfem::io_backends::ASCII<specfem::io::write>,
                     specfem::io_backends::ASCII<specfem::io::read>,
                     specfem::io_backends::NPY<specfem::io::write>,
                     specfem::io_backends::NPY<specfem::io::read>
#ifndef NO_NPZ
                     ,
                     specfem::io_backends::NPZ<specfem::io::write>,
                     specfem::io_backends::NPZ<specfem::io::read>
#endif
#ifndef NO_HDF5
                     ,
                     specfem::io_backends::HDF5<specfem::io::write>,
                     specfem::io_backends::HDF5<specfem::io::read>
#endif
#ifndef NO_ADIOS2
                     ,
                     specfem::io_backends::ADIOS2<specfem::io::write>,
                     specfem::io_backends::ADIOS2<specfem::io::read>
#endif
                     >;

TYPED_TEST_SUITE(IOFrameworkTest, IOTypes);

// Test 1: Basic file operations
TYPED_TEST(IOFrameworkTest, BasicFileOperations) {
  using IOType = TypeParam;

  // Test file creation (write operations)
  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    typename IOType::File file(this->getTestFile());
    LOCAL_EXPECT_NO_THROW(file.flush());

    // Verify file/directory was created
    std::string expected_name = this->getTestFile();
    if constexpr (std::is_same_v<
                      IOType, specfem::io_backends::HDF5<specfem::io::write>>) {
      expected_name += ".h5";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::ADIOS2<
                                                    specfem::io::write>>) {
      expected_name += ".bp";
    } else if constexpr (std::is_same_v<IOType, specfem::io_backends::NPZ<
                                                    specfem::io::write>>) {
      expected_name += ".npz";
    }

    EXPECT_TRUE(fs::exists(expected_name));
  }
}

// Test 2: Group operations
TYPED_TEST(IOFrameworkTest, GroupOperations) {
  using IOType = TypeParam;

  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    // Create file and groups
    typename IOType::File file(this->getTestFile());
    auto group1 = file.createGroup("group1");
    auto group2 = file.createGroup("group2");
    auto nested_group = group1.createGroup("nested");
    LOCAL_EXPECT_NO_THROW(file.flush());
  } else {
    // For read operations, first create the file with groups
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());
      auto group1 = write_file.createGroup("group1");
      auto group2 = write_file.createGroup("group2");
      auto nested_group = group1.createGroup("nested");
      write_file.flush();
    }

    // Then read it back
    typename IOType::File file(this->getTestFile());
    auto group1 = file.openGroup("group1");
    auto group2 = file.openGroup("group2");
    auto nested_group = group1.openGroup("nested");
    // If we get here without exceptions, the groups were opened successfully
  }
}

// Test 3: Dataset operations with different data types
TYPED_TEST(IOFrameworkTest, DatasetOperations) {
  using IOType = TypeParam;

  const size_t data_size = 100;

  // Test with int data
  auto int_data = this->template generateTestData<int>(data_size);
  Kokkos::View<int *, Kokkos::HostSpace> int_view("test_int", data_size);
  for (size_t i = 0; i < data_size; ++i) {
    int_view(i) = int_data[i];
  }

  // Test with double data
  auto double_data = this->template generateTestData<double>(data_size);
  Kokkos::View<double *, Kokkos::HostSpace> double_view("test_double",
                                                        data_size);
  for (size_t i = 0; i < data_size; ++i) {
    double_view(i) = double_data[i];
  }

  // Test with float data
  auto float_data = this->template generateTestData<float>(data_size);
  Kokkos::View<float *, Kokkos::HostSpace> float_view("test_float", data_size);
  for (size_t i = 0; i < data_size; ++i) {
    float_view(i) = float_data[i];
  }

  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    // Write operations - create file and datasets
    typename IOType::File file(this->getTestFile());

    // Create datasets
    auto int_dataset =
        file.template createDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
            "int_data", int_view);
    auto double_dataset =
        file.template createDataset<Kokkos::View<double *, Kokkos::HostSpace>>(
            "double_data", double_view);
    auto float_dataset =
        file.template createDataset<Kokkos::View<float *, Kokkos::HostSpace>>(
            "float_data", float_view);

    // Write data
    LOCAL_EXPECT_NO_THROW(int_dataset.write());
    LOCAL_EXPECT_NO_THROW(double_dataset.write());
    LOCAL_EXPECT_NO_THROW(float_dataset.write());

    LOCAL_EXPECT_NO_THROW(file.flush());
  } else {
    // For read operations, first create the file with data
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());
      auto int_dataset =
          write_file
              .template createDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
                  "int_data", int_view);
      auto double_dataset = write_file.template createDataset<
          Kokkos::View<double *, Kokkos::HostSpace>>("double_data",
                                                     double_view);
      auto float_dataset =
          write_file
              .template createDataset<Kokkos::View<float *, Kokkos::HostSpace>>(
                  "float_data", float_view);

      int_dataset.write();
      double_dataset.write();
      float_dataset.write();
      write_file.flush();
    }

    // Read data back and verify
    // Read back and verify
    typename IOType::File file(this->getTestFile());

    // Create views for reading
    Kokkos::View<int *, Kokkos::HostSpace> read_int_view("read_int", data_size);
    Kokkos::View<double *, Kokkos::HostSpace> read_double_view("read_double",
                                                               data_size);
    Kokkos::View<float *, Kokkos::HostSpace> read_float_view("read_float",
                                                             data_size);

    // Open datasets and read
    auto int_dataset =
        file.template openDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
            "int_data", read_int_view);
    auto double_dataset =
        file.template openDataset<Kokkos::View<double *, Kokkos::HostSpace>>(
            "double_data", read_double_view);
    auto float_dataset =
        file.template openDataset<Kokkos::View<float *, Kokkos::HostSpace>>(
            "float_data", read_float_view);

    LOCAL_EXPECT_NO_THROW(int_dataset.read());
    LOCAL_EXPECT_NO_THROW(double_dataset.read());
    LOCAL_EXPECT_NO_THROW(float_dataset.read());

    // Verify data
    std::vector<int> read_int_data(data_size);
    std::vector<double> read_double_data(data_size);
    std::vector<float> read_float_data(data_size);

    for (size_t i = 0; i < data_size; ++i) {
      read_int_data[i] = read_int_view(i);
      read_double_data[i] = read_double_view(i);
      read_float_data[i] = read_float_view(i);
    }

    EXPECT_TRUE(this->compareData(int_data, read_int_data));
    EXPECT_TRUE(this->compareData(double_data, read_double_data));
    EXPECT_TRUE(this->compareData(float_data, read_float_data,
                                  1e-6)); // Float precision
  }
}

// Test 4: Bool conversion (especially important for ADIOS2)
TYPED_TEST(IOFrameworkTest, BoolDataOperations) {
  using IOType = TypeParam;

  const size_t data_size = 50;
  auto bool_data = this->template generateTestData<bool>(data_size);
  Kokkos::View<bool *, Kokkos::HostSpace> bool_view("test_bool", data_size);
  for (size_t i = 0; i < data_size; ++i) {
    bool_view(i) = bool_data[i];
  }

  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    typename IOType::File file(this->getTestFile());
    auto bool_dataset =
        file.template createDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
            "bool_data", bool_view);
    LOCAL_EXPECT_NO_THROW(bool_dataset.write());
    LOCAL_EXPECT_NO_THROW(file.flush());
  } else {
    // Create file with bool data
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());
      auto bool_dataset =
          write_file
              .template createDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
                  "bool_data", bool_view);
      bool_dataset.write();
      write_file.flush();
    }

    // Read back and verify
    typename IOType::File file(this->getTestFile());
    Kokkos::View<bool *, Kokkos::HostSpace> read_bool_view("read_bool",
                                                           data_size);
    auto bool_dataset =
        file.template openDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
            "bool_data", read_bool_view);
    LOCAL_EXPECT_NO_THROW(bool_dataset.read());

    // Verify data
    std::vector<bool> read_bool_data(data_size);
    for (size_t i = 0; i < data_size; ++i) {
      read_bool_data[i] = read_bool_view(i);
    }

    EXPECT_TRUE(this->compareData(bool_data, read_bool_data));
  }
}

// Test: String round trip. The wavefield writer stores medium tags as strings
// (issue #2120); a backend must not depend on the writer's memory.
TYPED_TEST(IOFrameworkTest, StringDataOperations) {
  using IOType = TypeParam;
  using StringView = Kokkos::View<std::string *, Kokkos::HostSpace>;

  // Empty, short (inline in the SSO buffer) and long (heap-allocated)
  const std::vector<std::string> string_data = {
    "", "elastic_psv", "acoustic",
    "a_medium_tag_longer_than_any_small_string_buffer"
  };
  const size_t data_size = string_data.size();
  StringView string_view("test_string", data_size);
  for (size_t i = 0; i < data_size; ++i) {
    string_view(i) = string_data[i];
  }

  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    typename IOType::File file(this->getTestFile());
    auto string_dataset =
        file.template createDataset<StringView>("string_data", string_view);
    LOCAL_EXPECT_NO_THROW(string_dataset.write());
    LOCAL_EXPECT_NO_THROW(file.flush());
  } else {
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());
      auto string_dataset = write_file.template createDataset<StringView>(
          "string_data", string_view);
      string_dataset.write();
      write_file.flush();
    }

    // Allocate the read view while the written one is still alive so the
    // two never share an address, then overwrite the written strings: the
    // file must hold the characters, not the writer's string objects.
    StringView read_string_view("read_string", data_size);
    for (size_t i = 0; i < data_size; ++i) {
      string_view(i) = std::string(64, 'x');
    }

    typename IOType::File file(this->getTestFile());
    auto string_dataset =
        file.template openDataset<StringView>("string_data", read_string_view);
    LOCAL_EXPECT_NO_THROW(string_dataset.read());

    for (size_t i = 0; i < data_size; ++i) {
      EXPECT_EQ(read_string_view(i), string_data[i]) << "index " << i;
    }

    if constexpr (std::is_same_v<IOType, specfem::io_backends::ADIOS2<
                                             specfem::io::read>>) {
      StringView wrong_count("wrong_count", 1);
      EXPECT_THROW(file.openDataset("string_data", wrong_count).read(),
                   std::runtime_error);
    }
  }
}

// Test: Multi-dimensional views keep their logical values in both layouts,
// and NPY/NPZ headers describe each view's storage order (issue #2121).
TYPED_TEST(IOFrameworkTest, LayoutDataOperations) {
  using IOType = TypeParam;
  using RightView =
      Kokkos::View<double ***, Kokkos::LayoutRight, Kokkos::HostSpace>;
  using LeftView =
      Kokkos::View<double ***, Kokkos::LayoutLeft, Kokkos::HostSpace>;

  constexpr bool is_npy =
      std::is_same_v<IOType, specfem::io_backends::NPY<specfem::io::write>> ||
      std::is_same_v<IOType, specfem::io_backends::NPY<specfem::io::read>>;
  constexpr bool is_npz =
      std::is_same_v<IOType, specfem::io_backends::NPZ<specfem::io::write>> ||
      std::is_same_v<IOType, specfem::io_backends::NPZ<specfem::io::read>>;

  const int n0 = 4, n1 = 3, n2 = 2;
  const auto value = [](int i, int j, int k) {
    return 100.0 * i + 10.0 * j + k;
  };
  RightView right_view("right", n0, n1, n2);
  LeftView left_view("left", n0, n1, n2);
  for (int i = 0; i < n0; ++i)
    for (int j = 0; j < n1; ++j)
      for (int k = 0; k < n2; ++k) {
        right_view(i, j, k) = value(i, j, k);
        left_view(i, j, k) = value(i, j, k);
      }

  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    typename IOType::File file(this->getTestFile());
    LOCAL_EXPECT_NO_THROW(
        file.template createDataset<RightView>("right", right_view).write());
    LOCAL_EXPECT_NO_THROW(
        file.template createDataset<LeftView>("left", left_view).write());
    LOCAL_EXPECT_NO_THROW(file.flush());

    if constexpr (is_npy) {
      const auto header_of = [&](const std::string &name) {
        std::ifstream stream(this->getTestFile() + "/" + name + ".npy",
                             std::ios::binary);
        std::string header(128, '\0');
        stream.read(&header[0], header.size());
        return header;
      };
      EXPECT_NE(header_of("right").find("'fortran_order': False"),
                std::string::npos);
      EXPECT_NE(header_of("left").find("'fortran_order': True"),
                std::string::npos);
    }
  } else {
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());
      write_file.template createDataset<RightView>("right", right_view).write();
      write_file.template createDataset<LeftView>("left", left_view).write();
      write_file.flush();
    }

    typename IOType::File file(this->getTestFile());
    RightView read_right("read_right", n0, n1, n2);
    LeftView read_left("read_left", n0, n1, n2);
    LOCAL_EXPECT_NO_THROW(
        file.template openDataset<RightView>("right", read_right).read());
    LOCAL_EXPECT_NO_THROW(
        file.template openDataset<LeftView>("left", read_left).read());

    {
      COLLAPSE_FAILURES("read back");
      for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
          for (int k = 0; k < n2; ++k) {
            EXPECT_NEAR(read_right(i, j, k), value(i, j, k), 1e-12)
                << "(" << i << ", " << j << ", " << k << ")";
            EXPECT_NEAR(read_left(i, j, k), value(i, j, k), 1e-12)
                << "(" << i << ", " << j << ", " << k << ")";
          }
    }

#ifndef NO_HDF5
    if constexpr (std::is_same_v<
                      IOType, specfem::io_backends::HDF5<specfem::io::read>>) {
      // The file stores the LayoutLeft dataset with reversed extents, so
      // reading it into a LayoutRight view of the logical shape must fail.
      RightView mismatch("mismatch", n0, n1, n2);
      EXPECT_THROW(
          file.template openDataset<RightView>("left", mismatch).read(),
          std::runtime_error);
    }
#endif

    // The payload is copied as is, so reading into a view of the other
    // layout would permute the values: NPY/NPZ must refuse it.
    if constexpr (is_npy || is_npz) {
      LeftView wrong_layout("wrong_layout", n0, n1, n2);
      EXPECT_THROW(
          file.template openDataset<LeftView>("right", wrong_layout).read(),
          std::runtime_error);
    }
  }
}

// Test 5: Complex workflow with groups and datasets
TYPED_TEST(IOFrameworkTest, ComplexWorkflow) {
  using IOType = TypeParam;

  const size_t small_data_size = 25;
  const size_t large_data_size = 200;

  std::cout << "==============================================================="
            << std::endl;
  std::cout << "START" << std::endl;
  std::cout << "==============================================================="
            << std::endl;
  if constexpr (std::is_same_v<typename IOType::IO_OpType,
                               specfem::io::write>) {
    typename IOType::File file(this->getTestFile());

    // Print file name
    std::cout << "WRITE: File name: " << this->getTestFile() << std::endl;

    // Create hierarchical structure
    auto physics_group = file.createGroup("physics");
    auto mesh_group = file.createGroup("mesh");
    auto results_group = physics_group.createGroup("results");

    std::cout << "WRITE: Created groups." << std::endl;

    // Create various datasets in different groups
    auto int_data = this->template generateTestData<int>(small_data_size);
    auto double_data = this->template generateTestData<double>(large_data_size);
    auto bool_data = this->template generateTestData<bool>(small_data_size);

    std::cout << "WRITE: Created test data." << std::endl;

    Kokkos::View<int *, Kokkos::HostSpace> int_view("mesh_ids",
                                                    small_data_size);
    Kokkos::View<double *, Kokkos::HostSpace> double_view("coordinates",
                                                          large_data_size);
    Kokkos::View<bool *, Kokkos::HostSpace> bool_view("active_elements",
                                                      small_data_size);

    std::cout << "WRITE: Created views." << std::endl;

    for (size_t i = 0; i < small_data_size; ++i) {
      int_view(i) = int_data[i];
      double_view(i) = double_data[i];
    }
    std::cout << "WRITE: Populated int/double view." << std::endl;

    for (size_t i = 0; i < small_data_size; ++i) {
      bool_view(i) = bool_data[i];
    }
    std::cout << "WRITE: Populated bool view." << std::endl;

    // Write datasets to different groups
    auto mesh_ids_dataset =
        mesh_group
            .template createDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
                "element_ids", int_view);

    auto coordinates_dataset =
        mesh_group
            .template createDataset<Kokkos::View<double *, Kokkos::HostSpace>>(
                "node_coordinates", double_view);
    auto active_dataset =
        results_group
            .template createDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
                "active_elements", bool_view);

    std::cout << "Created datasets." << std::endl;

    LOCAL_EXPECT_NO_THROW(mesh_ids_dataset.write());
    LOCAL_EXPECT_NO_THROW(coordinates_dataset.write());
    LOCAL_EXPECT_NO_THROW(active_dataset.write());

    std::cout << "WRITE: Wrote datasets." << std::endl;

    LOCAL_EXPECT_NO_THROW(file.flush());

    std::cout << "WRITE: Flushed file." << std::endl;

  } else {
    // Create the complex structure first
    {
      using WriteIOType = typename GetWriteType<IOType>::type;
      typename WriteIOType::File write_file(this->getTestFile());

      std::cout << "READ: Creating complex structure in file: "
                << this->getTestFile() << std::endl;

      auto physics_group = write_file.createGroup("physics");
      auto mesh_group = write_file.createGroup("mesh");
      auto results_group = physics_group.createGroup("results");

      std::cout << "READ: Created groups." << std::endl;

      auto int_data = this->template generateTestData<int>(small_data_size);
      auto double_data =
          this->template generateTestData<double>(large_data_size);
      auto bool_data = this->template generateTestData<bool>(small_data_size);

      std::cout << "READ: Created test data." << std::endl;

      Kokkos::View<int *, Kokkos::HostSpace> int_view("mesh_ids",
                                                      small_data_size);
      Kokkos::View<double *, Kokkos::HostSpace> double_view("coordinates",
                                                            large_data_size);
      Kokkos::View<bool *, Kokkos::HostSpace> bool_view("active_elements",
                                                        small_data_size);

      std::cout << "READ: Created views." << std::endl;

      for (size_t i = 0; i < small_data_size; ++i) {
        int_view(i) = int_data[i];
        double_view(i) = double_data[i];
      }

      std::cout << "READ: Populated int/double view." << std::endl;

      for (size_t i = 0; i < small_data_size; ++i) {
        bool_view(i) = bool_data[i];
      }

      std::cout << "READ: Populated bool view." << std::endl;

      auto mesh_ids_dataset =
          mesh_group
              .template createDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
                  "element_ids", int_view);
      auto coordinates_dataset = mesh_group.template createDataset<
          Kokkos::View<double *, Kokkos::HostSpace>>("node_coordinates",
                                                     double_view);
      auto active_dataset =
          results_group
              .template createDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
                  "active_elements", bool_view);

      std::cout << "READ: Created datasets." << std::endl;

      mesh_ids_dataset.write();
      coordinates_dataset.write();
      active_dataset.write();
      write_file.flush();

      std::cout << "Wrote datasets and flushed file." << std::endl;
    }

    // Read back the complex structure
    auto should_not_throw = [this]() {
      typename IOType::File file(this->getTestFile());

      std::cout << "READ: Opening file: " << this->getTestFile() << std::endl;

      auto physics_group = file.openGroup("physics");
      auto mesh_group = file.openGroup("mesh");
      auto results_group = physics_group.openGroup("results");

      std::cout << "READ: Opened groups." << std::endl;

      Kokkos::View<int *, Kokkos::HostSpace> read_int_view("read_mesh_ids",
                                                           small_data_size);
      Kokkos::View<double *, Kokkos::HostSpace> read_double_view(
          "read_coordinates", large_data_size);
      Kokkos::View<bool *, Kokkos::HostSpace> read_bool_view("read_active",
                                                             small_data_size);

      std::cout << "READ: Created views." << std::endl;

      auto mesh_ids_dataset =
          mesh_group
              .template openDataset<Kokkos::View<int *, Kokkos::HostSpace>>(
                  "element_ids", read_int_view);
      auto coordinates_dataset =
          mesh_group
              .template openDataset<Kokkos::View<double *, Kokkos::HostSpace>>(
                  "node_coordinates", read_double_view);
      auto active_dataset =
          results_group
              .template openDataset<Kokkos::View<bool *, Kokkos::HostSpace>>(
                  "active_elements", read_bool_view);

      std::cout << "READ: Opened datasets." << std::endl;

      mesh_ids_dataset.read();
      coordinates_dataset.read();
      active_dataset.read();

      std::cout << "READ: Read datasets." << std::endl;

      // Basic verification that read succeeded
      EXPECT_GT(read_int_view.extent(0), 0);
      EXPECT_GT(read_double_view.extent(0), 0);
      EXPECT_GT(read_bool_view.extent(0), 0);

      std::cout << "READ: Finished reading datasets." << std::endl;
    };

    // Ensure no exceptions are thrown during read
    LOCAL_EXPECT_NO_THROW(should_not_throw());
  }

  std::cout << "==============================================================="
            << std::endl;
  std::cout << "FINISHED" << std::endl;
  std::cout << "==============================================================="
            << std::endl;
}

// Test: the layout described by the file header matches the data, checked with
// a reader that is independent of the specfem readers.
TYPED_TEST(IOFrameworkTest, OracleMatchesLayoutHeader) {
  using IOType = TypeParam;
  using RightView =
      Kokkos::View<double ***, Kokkos::LayoutRight, Kokkos::HostSpace>;
  using LeftView =
      Kokkos::View<double ***, Kokkos::LayoutLeft, Kokkos::HostSpace>;

  constexpr bool is_write =
      std::is_same_v<typename IOType::IO_OpType, specfem::io::write>;
  constexpr bool is_npy =
      std::is_same_v<IOType, specfem::io_backends::NPY<specfem::io::write>>;
  constexpr bool is_hdf5 =
#ifndef NO_HDF5
      std::is_same_v<IOType, specfem::io_backends::HDF5<specfem::io::write>>;
#else
      false;
#endif
  constexpr bool is_adios2 =
#ifndef NO_ADIOS2
      std::is_same_v<IOType, specfem::io_backends::ADIOS2<specfem::io::write>>;
#else
      false;
#endif

  if constexpr (is_write && (is_npy || is_hdf5 || is_adios2)) {
    const std::size_t n0 = 5, n1 = 3, n2 = 2;
    const auto value = [](std::size_t i, std::size_t j, std::size_t k) {
      return 100.0 * i + 10.0 * j + k;
    };
    RightView right_view("right", n0, n1, n2);
    LeftView left_view("left", n0, n1, n2);
    for (std::size_t i = 0; i < n0; ++i)
      for (std::size_t j = 0; j < n1; ++j)
        for (std::size_t k = 0; k < n2; ++k) {
          right_view(i, j, k) = value(i, j, k);
          left_view(i, j, k) = value(i, j, k);
        }

    {
      typename IOType::File file(this->getTestFile());
      file.template createDataset<RightView>("right", right_view).write();
      file.template createDataset<LeftView>("left", left_view).write();
      file.flush();
    }

    const auto read_raw = [&](const std::string &name) {
      if constexpr (is_npy) {
        return specfem_test::layout_oracle::read_npy_raw<double>(
            this->getTestFile() + "/" + name + ".npy");
#ifndef NO_HDF5
      } else if constexpr (is_hdf5) {
        return specfem_test::layout_oracle::read_hdf5_raw<double>(
            this->getTestFile() + ".h5", name);
#endif
#ifndef NO_ADIOS2
      } else {
        return specfem_test::layout_oracle::read_adios2_raw<double>(
            this->getTestFile() + ".bp", name);
#endif
      }
    };

    const std::vector<std::size_t> logical_shape = { n0, n1, n2 };
    const std::vector<std::size_t> reversed_shape = { n2, n1, n0 };
    // HDF5/ADIOS2 are row-major: a column-major (n0,n1,n2) buffer is the
    // row-major (n2,n1,n0) array. NPY records fortran_order instead.
    constexpr bool reversed_left = is_hdf5 || is_adios2;
    for (const std::string name : { "right", "left" }) {
      const bool reversed = reversed_left && name == "left";
      const auto raw = read_raw(name);
      EXPECT_EQ(raw.shape, reversed ? reversed_shape : logical_shape) << name;
      ASSERT_EQ(raw.shape.size(), 3u) << name;
      ASSERT_EQ(raw.data.size(), n0 * n1 * n2) << name;
      COLLAPSE_FAILURES(name);
      for (std::size_t i = 0; i < n0; ++i)
        for (std::size_t j = 0; j < n1; ++j)
          for (std::size_t k = 0; k < n2; ++k) {
            const double stored =
                reversed ? raw.at({ k, j, i }) : raw.at({ i, j, k });
            EXPECT_NEAR(stored, value(i, j, k), 1e-12)
                << "(" << i << ", " << j << ", " << k << ")";
          }
    }
  }
}

// Main test runner
int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new SPECFEMEnvironment);
  int result = RUN_ALL_TESTS();
  return result;
}

namespace specfem::testing::checkpoint_io_impl {
namespace hl = specfem::experimental::layout;

template <typename ValueType, std::size_t TileSize>
auto make_view(int elements, int points) {
  return specfem::datatype::make_domain_view<ValueType, TileSize,
                                             Kokkos::HostSpace>(
      "checkpoint", elements, points);
}

template <typename Function>
void expect_layout_error(Function &&read, const std::string &message) {
  try {
    read();
    ADD_FAILURE() << "Expected an error containing " << message;
  } catch (const std::runtime_error &error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
        << error.what();
  }
}
} // namespace specfem::testing::checkpoint_io_impl

template <typename IOType>
class LayoutViewIOTest : public IOFrameworkTest<IOType> {};

using LayoutViewIOBackends =
    ::testing::Types<specfem::io_backends::ASCII<specfem::io::read>,
                     specfem::io_backends::NPY<specfem::io::read>
#ifndef NO_NPZ
                     ,
                     specfem::io_backends::NPZ<specfem::io::read>
#endif
#ifndef NO_HDF5
                     ,
                     specfem::io_backends::HDF5<specfem::io::read>
#endif
#ifndef NO_ADIOS2
                     ,
                     specfem::io_backends::ADIOS2<specfem::io::read>
#endif
                     >;

TYPED_TEST_SUITE(LayoutViewIOTest, LayoutViewIOBackends);

TYPED_TEST(LayoutViewIOTest, LayoutViewRoundTrip) {
  using ReadIO = TypeParam;
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = typename GetWriteType<ReadIO>::type;

  const auto tiled = impl::make_view<int, 4>(5, 2);
  const auto single_tile = impl::make_view<int, 32>(32, 2);
  for (std::size_t i = 0; i < tiled.required_span_size(); ++i)
    tiled.at_offset(i) = static_cast<int>(i) + 10;
  for (std::size_t i = 0; i < single_tile.required_span_size(); ++i)
    single_tile.at_offset(i) = static_cast<int>(i) + 100;
  {
    typename WriteIO::File file(this->getTestFile());
    auto group = file.createGroup("checkpoint");
    const Kokkos::View<const int *, Kokkos::HostSpace> backing =
        tiled.flat_storage().native;
    io::write_layout_view(group, "padded",
                          impl::hl::make_view(backing, tiled.layout()));
    io::write_layout_view(group, "single_tile", single_tile);
    file.flush();
  }

  typename ReadIO::File file(this->getTestFile());
  auto group = file.openGroup("checkpoint");
  const auto padded = impl::make_view<int, 4>(5, 2);
  const auto untiled = impl::make_view<int, 1>(32, 2);
  EXPECT_NE(impl::hl::encode(impl::hl::describe(single_tile)),
            impl::hl::encode(impl::hl::describe(untiled)));

  io::read_layout_view(group, "padded", padded);
  io::read_layout_view(group, "single_tile", untiled);
  ASSERT_EQ(padded.required_span_size(), 16u);
  for (int i = 0; i < 16; ++i)
    EXPECT_EQ(padded.at_offset(i), i + 10) << i;
  for (int point = 0; point < 2; ++point)
    for (int element = 0; element < 32; ++element)
      EXPECT_EQ(untiled(element, point), 100 + element + 32 * point);
}

TYPED_TEST(LayoutViewIOTest, LayoutViewRejectsMismatch) {
  using ReadIO = TypeParam;
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = typename GetWriteType<ReadIO>::type;

  const auto source = impl::make_view<int, 4>(7, 2);
  {
    typename WriteIO::File file(this->getTestFile());
    auto group = file.createGroup("checkpoint");
    io::write_layout_view(group, "state", source);
    file.flush();
  }

  typename ReadIO::File file(this->getTestFile());
  auto group = file.openGroup("checkpoint");
  const auto reject = [&](const auto &target, const std::string &field) {
    impl::hl::fill(target, 42);
    try {
      io::read_layout_view(group, "state", target);
      ADD_FAILURE() << "Expected mismatch in " << field;
    } catch (const std::runtime_error &error) {
      const std::string message = error.what();
      EXPECT_NE(message.find(field), std::string::npos) << message;
      EXPECT_NE(message.find(impl::hl::encode(impl::hl::describe(source))),
                std::string::npos)
          << message;
      EXPECT_NE(message.find(impl::hl::encode(impl::hl::describe(target))),
                std::string::npos)
          << message;
    }
    for (std::size_t i = 0; i < target.required_span_size(); ++i)
      EXPECT_EQ(target.at_offset(i), 42) << i;
  };
  reject(impl::make_view<int, 8>(7, 2), "mode_offsets");
  reject(impl::make_view<int, 4>(6, 2), "logical_extents");
  reject(impl::make_view<int, 4>(7, 3), "logical_extents");
  reject(impl::make_view<unsigned int, 4>(7, 2), "value_kind");
  reject(impl::make_view<short, 4>(7, 2), "value_size");
}

TYPED_TEST(LayoutViewIOTest, LayoutViewRejectsMissingOrMalformedDescriptor) {
  using ReadIO = TypeParam;
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = typename GetWriteType<ReadIO>::type;

  Kokkos::View<int *, Kokkos::HostSpace> payload("legacy", 4);
  Kokkos::View<std::string *, Kokkos::HostSpace> layout("invalid", 1);
  layout(0) = "hl1;invalid";
  {
    typename WriteIO::File file(this->getTestFile());
    auto group = file.createGroup("checkpoint");
    group.createDataset("legacy", payload).write();
    group.createDataset("malformed_layout", layout).write();
    file.flush();
  }

  const auto target = impl::make_view<int, 4>(3, 1);
  typename ReadIO::File file(this->getTestFile());
  auto group = file.openGroup("checkpoint");
  impl::expect_layout_error(
      [&] { io::read_layout_view(group, "legacy", target); },
      "Repeat the forward run");
  impl::expect_layout_error(
      [&] { io::read_layout_view(group, "malformed", target); },
      "Invalid checkpoint layout malformed_layout");
}

TYPED_TEST(LayoutViewIOTest, LayoutViewEmptyRoundTrip) {
  using ReadIO = TypeParam;
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = typename GetWriteType<ReadIO>::type;

  const auto empty = impl::make_view<int, 4>(0, 0);
  const decltype(empty) disabled;
  {
    typename WriteIO::File file(this->getTestFile());
    auto group = file.createGroup("checkpoint");
    io::write_layout_view(group, "empty", empty);
    io::write_layout_view(group, "disabled", disabled);
    file.flush();
  }

  typename ReadIO::File file(this->getTestFile());
  auto group = file.openGroup("checkpoint");
  io::read_layout_view(group, "empty", empty);
  io::read_layout_view(group, "disabled", disabled);
  impl::expect_layout_error(
      [&] { io::read_layout_view(group, "empty", disabled); }, "disabled");
}

TYPED_TEST(LayoutViewIOTest, LayoutViewChecksBackingRegion) {
  using ReadIO = TypeParam;
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = typename GetWriteType<ReadIO>::type;
  using Native = Kokkos::View<int *, Kokkos::LayoutStride, Kokkos::HostSpace,
                              Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  int values[] = { 10, 20, 30, 40, 50, 60 };
  int restored[] = { -1, -1, -1, -1, -1, -1 };
  const auto mapping =
      impl::hl::make_layout(impl::hl::make_tuple(4), impl::hl::make_tuple(1));
  const auto contiguous =
      impl::hl::make_view(Native(values, Kokkos::LayoutStride(4, 1)), mapping);
  const Native strided(values, Kokkos::LayoutStride(2, 2));
  ASSERT_FALSE(strided.span_is_contiguous());
  const auto gapped = impl::hl::make_view(
      strided, impl::hl::make_layout(impl::hl::make_tuple(strided.span()),
                                     impl::hl::make_tuple(1)));
  const auto oversized =
      impl::hl::make_view(Native(values, Kokkos::LayoutStride(6, 1)), mapping);
  const auto target = impl::hl::make_view(
      Native(restored, Kokkos::LayoutStride(4, 1)), mapping);
  {
    typename WriteIO::File file(this->getTestFile());
    auto group = file.createGroup("checkpoint");
    impl::expect_layout_error(
        [&] { io::write_layout_view(group, "state", gapped); }, "contiguous");
    impl::expect_layout_error(
        [&] { io::write_layout_view(group, "state", oversized); },
        "exact storage span");
    io::write_layout_view(group, "state", contiguous);
    file.flush();
  }

  typename ReadIO::File file(this->getTestFile());
  auto group = file.openGroup("checkpoint");
  impl::expect_layout_error(
      [&] { io::read_layout_view(group, "missing", gapped); }, "contiguous");
  impl::expect_layout_error(
      [&] { io::read_layout_view(group, "missing", oversized); },
      "exact storage span");
  io::read_layout_view(group, "state", target);
  EXPECT_EQ(restored[0], 10);
  EXPECT_EQ(restored[3], 40);
  EXPECT_EQ(restored[4], -1);
  EXPECT_EQ(values[0], 10);
}

#ifndef NO_ADIOS2
using AdiosCheckpointTest =
    IOFrameworkTest<specfem::io_backends::ADIOS2<specfem::io::read>>;

TEST_F(AdiosCheckpointTest, FlushCompletesLayoutViewWrite) {
  namespace impl = specfem::testing::checkpoint_io_impl;
  namespace io = specfem::io::impl;
  using WriteIO = specfem::io_backends::ADIOS2<specfem::io::write>;
  using ReadIO = specfem::io_backends::ADIOS2<specfem::io::read>;

  // A large array exercises BP5's deferred writes.
  const auto view = impl::make_view<int, 1>(2'000'000, 1);
  impl::hl::fill(view, 17);
  {
    WriteIO::File file(this->getTestFile());
    auto first = file.createGroup("Step000001");
    io::write_layout_view(first, "state", view);
    file.flush();

    impl::hl::fill(view, 23);
    auto second = file.createGroup("Step000002");
    io::write_layout_view(second, "state", view);
  }

  ReadIO::File file(this->getTestFile());
  auto first = file.openGroup("Step000001");
  io::read_layout_view(first, "state", view);
  EXPECT_EQ(view.at_offset(0), 17);
  EXPECT_EQ(view.at_offset(view.required_span_size() - 1), 17);
}
#endif
