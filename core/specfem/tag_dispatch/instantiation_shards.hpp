#pragma once

#include "specfem/tag_dispatch/element_combinations.hpp"
#include <cstddef>
#include <fstream>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Kokkos-free: used by build-time generators that run before any kernel is
// compiled.

namespace specfem::tag_dispatch {

/**
 * @brief Spell a tag value as a fully-qualified enumerator.
 *
 * The enumerator name comes from the tag's `to_string` (found by ADL).
 *
 * @tparam EnumType Tag enum type
 * @param value Tag value
 * @return Fully-qualified enumerator, e.g. `specfem::element::mpi_tag::inner`
 * @throws std::runtime_error if the type cannot be demangled or `to_string`
 *         has no name for @p value
 */
template <typename EnumType>
std::string qualified_enumerator(const EnumType value);

/**
 * @brief Source files that receive explicit template instantiations.
 *
 * Each instantiation is one line; lines go to the files round-robin, so the
 * files compile in parallel as separate translation units. A line written
 * before is skipped.
 */
class InstantiationShards {
public:
  /**
   * @brief Open the shard files.
   *
   * Each file starts with an include of @p definitions.
   *
   * @param paths Shard file paths
   * @param definitions Header that defines the instantiated templates
   */
  InstantiationShards(std::span<char *const> paths,
                      std::string_view definitions);

  /**
   * @brief Write the explicit instantiation of
   * `function<ngll, specfem::tags::Tags<...>>` for every combination.
   *
   * @tparam Sets Tag-set types of the combinations
   * @param function Fully-qualified name of the function template
   * @param ngll Number of GLL points, the first template argument
   * @param combinations Valid tag combinations, one `Tags` type each
   */
  template <typename... Sets>
  void instantiate(
      std::string_view function, int ngll,
      specfem::tag_dispatch::element_combinations<Sets...> combinations);

  /**
   * @brief Write the explicit instantiation of
   * `function<ngll, specfem::tags::Tags<value>>` for every value of a tag set.
   *
   * @tparam TagSet Single tag-set type, e.g. `dimension_set<...>`
   * @param function Fully-qualified name of the function template
   * @param ngll Number of GLL points, the first template argument
   * @param tag_set Tag values, one `Tags` type each
   */
  template <typename TagSet>
  void instantiate(std::string_view function, int ngll, TagSet tag_set);

  /**
   * @brief Flush and close all files.
   *
   * @return `EXIT_SUCCESS`, or `EXIT_FAILURE` if a file could not be opened
   *         or written
   */
  int close();

private:
  /// Append @p line to the next file unless it was written before.
  void write(const std::string &line);

  std::vector<std::ofstream> streams_;
  std::set<std::string> written_;
  std::size_t next_stream_ = 0;
};

} // namespace specfem::tag_dispatch

#include "specfem/tag_dispatch/instantiation_shards.tpp"
