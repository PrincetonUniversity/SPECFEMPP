#pragma once

#include "specfem/element/to_string.hpp"
#include "specfem/simulation.hpp"
#include "specfem/tag_dispatch/instantiation_shards.hpp"
#include <cstdlib>
#include <cxxabi.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>

template <typename EnumType>
std::string specfem::tag_dispatch::qualified_enumerator(const EnumType value) {
  int status = 0;
  const std::unique_ptr<char, decltype(&std::free)> type_name(
      abi::__cxa_demangle(typeid(EnumType).name(), nullptr, nullptr, &status),
      &std::free);
  if (status != 0 || !type_name) {
    throw std::runtime_error(std::string("Could not demangle ") +
                             typeid(EnumType).name());
  }
  const std::string name = to_string(value);
  if (name == "unknown") {
    throw std::runtime_error("to_string has no name for value " +
                             std::to_string(static_cast<int>(value)) + " of " +
                             type_name.get());
  }
  return std::string(type_name.get()) + "::" + name;
}

inline specfem::tag_dispatch::InstantiationShards::InstantiationShards(
    std::span<char *const> paths, std::string_view definitions) {
  for (const char *const path : paths) {
    std::ofstream &stream = streams_.emplace_back(path);
    stream << "#include \"" << definitions << "\"\n\n";
  }
}

template <typename... Sets>
void specfem::tag_dispatch::InstantiationShards::instantiate(
    std::string_view function, const int ngll,
    specfem::tag_dispatch::element_combinations<Sets...>) {
  using Combinations = specfem::tag_dispatch::element_combinations<Sets...>;
  for (const auto &combination : Combinations::combos) {
    std::string tags;
    [&]<std::size_t... Slots>(std::index_sequence<Slots...>) {
      ((tags += std::string(Slots == 0 ? "" : ", ") +
                qualified_enumerator(combination.template get<Slots>())),
       ...);
    }(std::index_sequence_for<Sets...>{});
    const std::string specialization = std::string(function) + "<" +
                                       std::to_string(ngll) +
                                       ", specfem::tags::Tags<" + tags + "> >";
    write("template decltype(" + specialization + ") " + specialization +
          ";\n");
  }
}

template <typename TagSet>
void specfem::tag_dispatch::InstantiationShards::instantiate(
    std::string_view function, const int ngll, TagSet) {
  instantiate(function, ngll,
              specfem::tag_dispatch::element_combinations<TagSet>{});
}

inline int specfem::tag_dispatch::InstantiationShards::close() {
  bool success = !streams_.empty();
  for (auto &stream : streams_) {
    stream.close();
    success = success && !stream.fail();
  }
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

inline void
specfem::tag_dispatch::InstantiationShards::write(const std::string &line) {
  if (streams_.empty() || !written_.insert(line).second) {
    return;
  }
  streams_[next_stream_++ % streams_.size()] << line;
}
