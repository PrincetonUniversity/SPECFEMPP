#pragma once

#ifndef NO_ADIOS2
#include <adios2.h>
#endif

#include "dataset.hpp"
#include "datasetbase.hpp"

#include "native_type.hpp"
#include "native_type.tpp"
#include "specfem/io/operators.hpp"
#include <string>
#include <type_traits>
#include <vector>

#ifndef NO_ADIOS2

// Constructor implementation for write operations
template <typename ViewType, typename OpType>
template <typename T>
specfem::io_backends::impl::ADIOS2::Dataset<ViewType, OpType>::Dataset(
    std::shared_ptr<adios2::IO> &io, std::shared_ptr<adios2::Engine> &engine,
    const std::string &name, const ViewType data,
    std::enable_if_t<std::is_same_v<T, specfem::io::write>, int>)
    : DatasetBase<OpType>(io, engine, name), data(data) {
  if constexpr (is_string) {
    static_assert(rank == 1 && std::is_same_v<MemSpace, Kokkos::HostSpace>,
                  "ADIOS2 string datasets require a rank-one host view");
    specfem::io_backends::impl::require_contiguous_storage_order(data, name);
  } else {
    const auto [shape, start, count] = this->convert_dimensions(data, name);
    variable = this->io_ptr->template DefineVariable<storage_type>(
        name, shape, start, count);
  }
}

// Constructor implementation for read operations
template <typename ViewType, typename OpType>
template <typename T>
specfem::io_backends::impl::ADIOS2::Dataset<ViewType, OpType>::Dataset(
    std::shared_ptr<adios2::IO> &io, std::shared_ptr<adios2::Engine> &engine,
    const std::string &name, const ViewType data,
    std::enable_if_t<std::is_same_v<T, specfem::io::read>, int>)
    : DatasetBase<OpType>(io, engine, name), data(data) {
  const auto [shape, start, count] = this->convert_dimensions(data, name);
  variable = this->io_ptr->template InquireVariable<storage_type>(name);
  if (!variable)
    throw std::runtime_error("Variable not found or has the wrong type: " +
                             name);

  const auto stored_shape = variable.Shape();
  if constexpr (is_string) {
    static_assert(rank == 1 && std::is_same_v<MemSpace, Kokkos::HostSpace>,
                  "ADIOS2 string datasets require a rank-one host view");
    if (stored_shape.size() != 1 || stored_shape[0] < 1 + sizeof(std::uint64_t))
      throw std::runtime_error("Invalid string dataset shape: " + name);
  } else {
    if (stored_shape.size() != shape.size())
      throw std::runtime_error("Rank mismatch for variable: " + name);
    if (stored_shape != shape)
      throw std::runtime_error("Dimension mismatch for variable: " + name);
  }
}

// SFINAE write method implementation
template <typename ViewType, typename OpType>
template <typename T>
std::enable_if_t<std::is_same_v<T, specfem::io::write>, void>
specfem::io_backends::impl::ADIOS2::Dataset<ViewType, OpType>::write() {

  using native_t = specfem::io_backends::impl::ADIOS2::native_type<value_type>;

  if constexpr (is_string) {
    // ADIOS2 supports scalar strings. Store a versioned byte array for the
    // rank-one string dataset, including a count and a length per string.
    std::vector<std::uint8_t> bytes{ 1 };
    append_string_size(bytes, data.extent(0));
    for (std::size_t i = 0; i < data.extent(0); ++i) {
      const auto &value = data(i);
      append_string_size(bytes, value.size());
      bytes.insert(bytes.end(), value.begin(), value.end());
    }
    variable = this->io_ptr->template DefineVariable<storage_type>(
        this->dataset_name, { bytes.size() }, { 0 }, { bytes.size() });
    this->engine_ptr->Put(variable, bytes.data(), adios2::Mode::Sync);
  } else if (data.size() == 0) {
    const storage_type placeholder{};
    this->engine_ptr->Put(variable, &placeholder, adios2::Mode::Sync);
  } else if constexpr (std::is_same_v<value_type, storage_type>) {
    // Direct write - no conversion needed
    if (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
      DatasetBase<specfem::io::write>::write(data.data(), variable);
    } else if (std::is_same_v<MemSpace,
                              Kokkos::DefaultExecutionSpace::memory_space>) {
      auto host_data = Kokkos::create_mirror_view(data);
      Kokkos::deep_copy(host_data, data);
      DatasetBase<specfem::io::write>::write(host_data.data(), variable);
    } else {
      throw std::runtime_error("Unknown memory space");
    }
  } else {
    // Convert then write
    native_t converter;
    if (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
      std::vector<storage_type> converted_data(data.size());
      for (size_t i = 0; i < data.size(); ++i) {
        converted_data[i] = converter(data.data()[i]);
      }
      DatasetBase<specfem::io::write>::write(converted_data.data(), variable);
    } else if (std::is_same_v<MemSpace,
                              Kokkos::DefaultExecutionSpace::memory_space>) {
      auto host_data = Kokkos::create_mirror_view(data);
      Kokkos::deep_copy(host_data, data);
      std::vector<storage_type> converted_data(host_data.size());
      for (size_t i = 0; i < host_data.size(); ++i) {
        converted_data[i] = converter(host_data.data()[i]);
      }
      DatasetBase<specfem::io::write>::write(converted_data.data(), variable);
    } else {
      throw std::runtime_error("Unknown memory space");
    }
  }
}

// SFINAE read method implementation
template <typename ViewType, typename OpType>
template <typename T>
std::enable_if_t<std::is_same_v<T, specfem::io::read>, void>
specfem::io_backends::impl::ADIOS2::Dataset<ViewType, OpType>::read() {

  if constexpr (is_string) {
    const auto &name = this->dataset_name;
    std::vector<std::uint8_t> bytes(variable.Shape()[0]);
    this->engine_ptr->Get(variable, bytes.data(), adios2::Mode::Sync);
    if (bytes.front() != 1)
      throw std::runtime_error("Unsupported string dataset version: " + name);

    auto remaining = std::span<const std::uint8_t>(bytes).subspan(1);
    if (take_string_size(remaining, name) != data.extent(0))
      throw std::runtime_error("String count does not match dataset: " + name);

    std::vector<std::string> strings;
    strings.reserve(data.extent(0));
    for (std::size_t i = 0; i < data.extent(0); ++i) {
      const auto length = take_string_size(remaining, name);
      if (length > remaining.size())
        throw std::runtime_error("Truncated string dataset: " + name);
      strings.emplace_back(reinterpret_cast<const char *>(remaining.data()),
                           length);
      remaining = remaining.subspan(length);
    }
    if (!remaining.empty())
      throw std::runtime_error("Trailing bytes in string dataset: " + name);
    for (std::size_t i = 0; i < strings.size(); ++i)
      data(i) = std::move(strings[i]);
  } else if (data.size() == 0) {
    storage_type placeholder{};
    variable.SetSelection({ adios2::Dims(rank, 0), variable.Shape() });
    this->engine_ptr->Get(variable, &placeholder, adios2::Mode::Sync);
  } else if constexpr (std::is_same_v<value_type, storage_type>) {
    // Direct read - no conversion needed
    if (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
      DatasetBase<specfem::io::read>::read(data.data(), variable);
    } else if (std::is_same_v<MemSpace,
                              Kokkos::DefaultExecutionSpace::memory_space>) {
      auto host_data = Kokkos::create_mirror_view(data);
      DatasetBase<specfem::io::read>::read(host_data.data(), variable);
      Kokkos::deep_copy(data, host_data);
    } else {
      throw std::runtime_error("Unknown memory space");
    }
  } else {
    // Read native type, then convert back
    if (std::is_same_v<MemSpace, Kokkos::HostSpace>) {
      std::vector<storage_type> converted_data(data.size());
      DatasetBase<specfem::io::read>::read(converted_data.data(), variable);
      for (size_t i = 0; i < data.size(); ++i) {
        data.data()[i] =
            (converted_data[i] != 0); // Convert back from storage type
      }
    } else if (std::is_same_v<MemSpace,
                              Kokkos::DefaultExecutionSpace::memory_space>) {
      auto host_data = Kokkos::create_mirror_view(data);
      std::vector<storage_type> converted_data(host_data.size());
      DatasetBase<specfem::io::read>::read(converted_data.data(), variable);
      for (size_t i = 0; i < host_data.size(); ++i) {
        host_data.data()[i] =
            (converted_data[i] != 0); // Convert back from storage type
      }
      Kokkos::deep_copy(data, host_data);
    } else {
      throw std::runtime_error("Unknown memory space");
    }
  }
}
#endif
