#pragma once

#include "npy_header.hpp"
#include "specfem/io/operators.hpp"
#include "specfem/io_backends/impl/element_count.hpp"
#include <boost/filesystem.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace specfem::io_backends::impl::NPY {
template <typename OpType> class DatasetBase;

template <> class DatasetBase<specfem::io::write> {
protected:
  DatasetBase(const boost::filesystem::path &folder_path,
              const std::string &name, std::vector<size_t> dims)
      : data_path(folder_path / boost::filesystem::path(name + ".npy")),
        dims(dims) {}

  /**
   * @brief Write a contiguous buffer as an NPY array
   *
   * @tparam value_type Element type
   * @param data Buffer holding the dataset's elements
   * @param fortran_order Whether the buffer is column-major
   */
  template <typename value_type>
  void write(const value_type *data, const bool fortran_order) const {
    // Delete the file if it exists
    if (boost::filesystem::exists(data_path)) {
      std::ostringstream oss;
      oss << "WARNING : File " << data_path << " already exists. Deleting it.";
      std::cout << oss.str() << std::endl;
      boost::filesystem::remove(data_path);
    }

    std::ofstream file(data_path.string(), std::ios::out | std::ios::binary);
    if (!file.is_open()) {
      std::ostringstream oss;
      oss << "ERROR : Could not open file " << data_path;
      throw std::runtime_error(oss.str());
    }

    const std::size_t total_elements =
        specfem::io_backends::impl::element_count(dims);

    NPYString header = create_npy_header<value_type>(dims, fortran_order);
    file.write(&header[0], header.size());
    file.write(reinterpret_cast<const char *>(data),
               total_elements * sizeof(value_type));

    file.close();
    if (!file) {
      std::ostringstream oss;
      oss << "ERROR : Could not write file " << data_path;
      throw std::runtime_error(oss.str());
    }
  }

  /**
   * @brief Write strings as a NumPy byte-string (`|S<n>`) array
   *
   * The generic overload would copy the std::string object representation,
   * which holds process-local pointers.
   *
   * @param data Strings to write
   * @param fortran_order Whether the buffer is column-major
   */
  void write(const std::string *data, const bool fortran_order) const {
    if (boost::filesystem::exists(data_path)) {
      std::ostringstream oss;
      oss << "WARNING : File " << data_path << " already exists. Deleting it.";
      std::cout << oss.str() << std::endl;
      boost::filesystem::remove(data_path);
    }

    std::ofstream file(data_path.string(), std::ios::out | std::ios::binary);
    if (!file.is_open()) {
      std::ostringstream oss;
      oss << "ERROR : Could not open file " << data_path;
      throw std::runtime_error(oss.str());
    }

    size_t total_elements = 1;
    for (int i = 0; i < dims.size(); ++i) {
      total_elements *= dims[i];
    }

    const size_t width = string_record_width(data, total_elements);
    const std::vector<char> records =
        pack_string_records(data, total_elements, width);

    NPYString header =
        create_npy_header(dims, map_type<std::string>(), width, fortran_order);
    file.write(&header[0], header.size());
    file.write(records.data(), records.size());

    file.close();
  }

  void close() const {};

private:
  boost::filesystem::path data_path;
  const std::vector<size_t> dims;
};

template <> class DatasetBase<specfem::io::read> {
protected:
  DatasetBase(const boost::filesystem::path &folder_path,
              const std::string &name, const std::vector<size_t> &dims)
      : data_path(folder_path / boost::filesystem::path(name + ".npy")),
        dims(dims) {}

  /**
   * @brief Read an NPY array into a contiguous buffer
   *
   * @tparam value_type Element type
   * @param data Buffer receiving the dataset's elements
   * @param fortran_order Whether the buffer is column-major
   */
  template <typename value_type>
  void read(value_type *data, const bool fortran_order) const {
    std::ifstream file(data_path.string(), std::ios::in | std::ios::binary);
    if (!file.is_open()) {
      std::ostringstream oss;
      oss << "ERROR : Could not open file " << data_path;
      throw std::runtime_error(oss.str());
    }

    const std::size_t total_elements =
        specfem::io_backends::impl::element_count(dims);
    int rank = dims.size();

    const NPYHeader header = parse_npy_header<value_type>(file);
    const std::vector<size_t> &shape = header.shape;
    if (rank != shape.size()) {
      std::ostringstream oss;
      oss << "ERROR : Rank mismatch between dataset and file";
      throw std::runtime_error(oss.str());
    }

    for (int i = 0; i < rank; ++i) {
      if (dims[i] != shape[i]) {
        std::ostringstream oss;
        oss << "ERROR : Dimension mismatch between dataset and file";
        throw std::runtime_error(oss.str());
      }
    }
    check_fortran_order(header, fortran_order, data_path.string());

    const std::size_t total_bytes = total_elements * sizeof(value_type);
    file.read(reinterpret_cast<char *>(data), total_bytes);
    if (file.gcount() != static_cast<std::streamsize>(total_bytes)) {
      std::ostringstream oss;
      oss << "ERROR : Unexpected end of file " << data_path;
      throw std::runtime_error(oss.str());
    }

    file.close();
  }

  /**
   * @brief Read a NumPy byte-string (`|S<n>`) array into strings
   *
   * @param data Output strings
   * @param fortran_order Whether the buffer is column-major
   */
  void read(std::string *data, const bool fortran_order) const {
    std::ifstream file(data_path.string(), std::ios::in | std::ios::binary);
    if (!file.is_open()) {
      std::ostringstream oss;
      oss << "ERROR : Could not open file " << data_path;
      throw std::runtime_error(oss.str());
    }

    size_t total_elements = 1;
    for (int i = 0; i < dims.size(); ++i) {
      total_elements *= dims[i];
    }

    const NPYHeader header = read_npy_header(file, map_type<std::string>());
    if (header.shape != dims) {
      std::ostringstream oss;
      oss << "ERROR : Dimension mismatch between dataset and file";
      throw std::runtime_error(oss.str());
    }
    check_fortran_order(header, fortran_order, data_path.string());

    std::vector<char> records(total_elements * header.item_size);
    file.read(records.data(), records.size());
    if (file.gcount() != static_cast<std::streamsize>(records.size())) {
      std::ostringstream oss;
      oss << "ERROR : Unexpected end of file " << data_path;
      throw std::runtime_error(oss.str());
    }
    unpack_string_records(records, total_elements, header.item_size, data);

    file.close();
  }

  void close() const {}

private:
  boost::filesystem::path data_path;
  const std::vector<size_t> dims;
};

} // namespace specfem::io_backends::impl::NPY
