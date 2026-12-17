// Unit tests for specfem/solver/solver_combinations.hpp
//
// Covers:
//   medium_groups<FieldType>        — group order and contents per wavefield
//   for_each_medium_group<...>(f)   — visits the groups in update order
//   for_each_medium<dim, ...>(f)    — visits each valid medium once, in group
//                                     order

#include "specfem/solver/solver_combinations.hpp"
#include <algorithm>
#include <gtest/gtest.h>
#include <tuple>
#include <type_traits>
#include <vector>

namespace specfem::test::solver_combinations_impl {

template <specfem::simulation::field_type FieldType>
std::vector<std::vector<specfem::element::medium_tag>> visited_groups() {
  std::vector<std::vector<specfem::element::medium_tag>> groups;
  specfem::solver::for_each_medium_group<FieldType>([&](const auto &group) {
    groups.emplace_back(group.values.begin(), group.values.end());
  });
  return groups;
}

template <specfem::simulation::field_type FieldType>
bool has_repeated_medium() {
  std::vector<specfem::element::medium_tag> media;
  for (const auto &group : visited_groups<FieldType>())
    media.insert(media.end(), group.begin(), group.end());
  std::sort(media.begin(), media.end());
  return std::adjacent_find(media.begin(), media.end()) != media.end();
}

template <specfem::element::dimension_tag DimensionTag,
          specfem::simulation::field_type FieldType>
std::vector<specfem::element::medium_tag> visited_media() {
  std::vector<specfem::element::medium_tag> media;
  specfem::solver::for_each_medium<DimensionTag, FieldType>(
      [&]<typename TagsType>() {
        static_assert(TagsType::dimension_tag == DimensionTag);
        static_assert(TagsType::wavefield_tag == FieldType);
        media.push_back(TagsType::medium_tag);
      });
  return media;
}

} // namespace specfem::test::solver_combinations_impl

// ── Group order and contents ──────────────────────────────────────────

TEST(SolverCombinations, MediumGroups_ForwardOrderAndContents) {
  constexpr auto forward = specfem::simulation::field_type::forward;
  constexpr auto &groups = specfem::solver::medium_groups<forward>;
  static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(groups)>> == 3);

  EXPECT_EQ(specfem::test::solver_combinations_impl::visited_groups<forward>(),
            (std::vector<std::vector<specfem::element::medium_tag>>{
                { specfem::element::medium_tag::acoustic },
                { specfem::element::medium_tag::elastic,
                  specfem::element::medium_tag::elastic_psv,
                  specfem::element::medium_tag::elastic_sh,
                  specfem::element::medium_tag::elastic_psv_t,
                  specfem::element::medium_tag::elastic_spin },
                { specfem::element::medium_tag::poroelastic } }));
}

TEST(SolverCombinations, MediumGroups_AdjointOrderAndContents) {
  constexpr auto adjoint = specfem::simulation::field_type::adjoint;
  EXPECT_EQ(specfem::test::solver_combinations_impl::visited_groups<adjoint>(),
            (std::vector<std::vector<specfem::element::medium_tag>>{
                { specfem::element::medium_tag::poroelastic },
                { specfem::element::medium_tag::elastic,
                  specfem::element::medium_tag::elastic_psv,
                  specfem::element::medium_tag::elastic_sh },
                { specfem::element::medium_tag::acoustic } }));
}

TEST(SolverCombinations, MediumGroups_BackwardOrderAndContents) {
  constexpr auto backward = specfem::simulation::field_type::backward;
  EXPECT_EQ(specfem::test::solver_combinations_impl::visited_groups<backward>(),
            (std::vector<std::vector<specfem::element::medium_tag>>{
                { specfem::element::medium_tag::acoustic },
                { specfem::element::medium_tag::elastic,
                  specfem::element::medium_tag::elastic_psv,
                  specfem::element::medium_tag::elastic_sh },
                { specfem::element::medium_tag::poroelastic } }));
}

TEST(SolverCombinations, MediumGroups_NoMediumInTwoGroups) {
  EXPECT_FALSE(specfem::test::solver_combinations_impl::has_repeated_medium<
               specfem::simulation::field_type::forward>());
  EXPECT_FALSE(specfem::test::solver_combinations_impl::has_repeated_medium<
               specfem::simulation::field_type::adjoint>());
  EXPECT_FALSE(specfem::test::solver_combinations_impl::has_repeated_medium<
               specfem::simulation::field_type::backward>());
}

// ── Visited media per dimension and wavefield ─────────────────────────

TEST(SolverCombinations, ForEachMedium_Dim2Forward) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim2,
                specfem::simulation::field_type::forward>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::acoustic,
                specfem::element::medium_tag::elastic_psv,
                specfem::element::medium_tag::elastic_sh,
                specfem::element::medium_tag::elastic_psv_t,
                specfem::element::medium_tag::poroelastic }));
}

TEST(SolverCombinations, ForEachMedium_Dim3Forward) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim3,
                specfem::simulation::field_type::forward>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::acoustic,
                specfem::element::medium_tag::elastic,
                specfem::element::medium_tag::elastic_spin }));
}

TEST(SolverCombinations, ForEachMedium_Dim2Adjoint) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim2,
                specfem::simulation::field_type::adjoint>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::poroelastic,
                specfem::element::medium_tag::elastic_psv,
                specfem::element::medium_tag::elastic_sh,
                specfem::element::medium_tag::acoustic }));
}

TEST(SolverCombinations, ForEachMedium_Dim3Adjoint) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim3,
                specfem::simulation::field_type::adjoint>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::elastic,
                specfem::element::medium_tag::acoustic }));
}

TEST(SolverCombinations, ForEachMedium_Dim2Backward) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim2,
                specfem::simulation::field_type::backward>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::acoustic,
                specfem::element::medium_tag::elastic_psv,
                specfem::element::medium_tag::elastic_sh,
                specfem::element::medium_tag::poroelastic }));
}

TEST(SolverCombinations, ForEachMedium_Dim3Backward) {
  EXPECT_EQ((specfem::test::solver_combinations_impl::visited_media<
                specfem::element::dimension_tag::dim3,
                specfem::simulation::field_type::backward>()),
            (std::vector<specfem::element::medium_tag>{
                specfem::element::medium_tag::acoustic,
                specfem::element::medium_tag::elastic }));
}
