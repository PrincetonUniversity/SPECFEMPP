#ifdef SPECFEM_LAYOUT_FORCE_DEBUG
#undef NDEBUG
#define DESCRIPTOR_SUITE LayoutDescriptorDebug
#else
#define DESCRIPTOR_SUITE LayoutDescriptor
#endif

#include "restricted_mapping.hpp"
#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/descriptor.hpp"
#include "specfem/experimental/layout/transform.hpp"
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>

namespace hl = specfem::experimental::layout;
namespace sd = specfem::datatype;

namespace specfem::testing::descriptor_impl {

template <typename T = double, typename Mapping>
hl::LayoutDescriptor describe(const Mapping &mapping);

template <std::size_t Tile, typename T = double, typename... Extents>
hl::LayoutDescriptor domain(Extents... extents);

void check_pair(const hl::LayoutDescriptor &first,
                const hl::LayoutDescriptor &second, bool expected);

template <typename View>
concept Describable = requires(const View &view) { hl::describe(view); };

} // namespace specfem::testing::descriptor_impl

namespace di = specfem::testing::descriptor_impl;

template <typename T, typename Mapping>
hl::LayoutDescriptor di::describe(const Mapping &mapping) {
  std::array<T, 2048> storage{};
  return hl::describe(hl::make_view(mapping.empty() ? nullptr : storage.data(),
                                    storage.size(), mapping));
}

template <std::size_t Tile, typename T, typename... Extents>
hl::LayoutDescriptor di::domain(Extents... extents) {
  return describe<T>(sd::make_domain_layout<Tile>(extents...));
}

void di::check_pair(const hl::LayoutDescriptor &first,
                    const hl::LayoutDescriptor &second, bool expected) {
  const auto first_text = hl::encode(first);
  const auto second_text = hl::encode(second);
  SCOPED_TRACE(first_text);
  SCOPED_TRACE(second_text);
  EXPECT_EQ(hl::decode(first_text), first);
  EXPECT_EQ(hl::decode(second_text), second);
  EXPECT_EQ(hl::compatible(first, second), expected);
  EXPECT_EQ(hl::compatible(second, first), expected);
}

TEST(DESCRIPTOR_SUITE, DescribeRoots) {
  const auto fixed =
      hl::make_layout(hl::make_tuple(hl::c<2>), hl::make_tuple(hl::c<1>));
  const auto dynamic = hl::make_layout(hl::make_tuple(2), hl::make_tuple(1));
  const hl::ManagedView<int, decltype(fixed), Kokkos::HostSpace> managed("root",
                                                                         fixed);
  const auto borrowed =
      hl::make_view(managed.flat_storage().data(), 2, dynamic);
  const auto readonly = hl::make_view(
      static_cast<const int *>(managed.flat_storage().data()), 2, dynamic);
  EXPECT_EQ(hl::describe(managed), hl::describe(borrowed));
  EXPECT_EQ(hl::describe(managed), hl::describe(readonly));
  EXPECT_EQ(hl::encode(hl::describe(managed)),
            "hl1;int" + std::to_string(sizeof(int) * CHAR_BIT) +
                ";empty=0;disabled=0;disp=0;shape=(2);strides=(1);logical=(2)");
  const auto transformed = hl::permute<hl::ModePath<>, 0>(managed);
  static_assert(!di::Describable<decltype(transformed)>);
  struct Opaque {
    int value;
  };
  EXPECT_TRUE(hl::encode(di::describe<Opaque>(fixed))
                  .starts_with("hl1;bytes" + std::to_string(sizeof(Opaque))));
}

TEST(DESCRIPTOR_SUITE, RejectsCustomValidity) {
  using Restricted = specfem::testing::layout_transform_impl::RestrictedMapping;
  std::array<int, 12> storage{};
  const Restricted mapping;
  const auto view = hl::make_view(storage.data(), storage.size(), mapping);
  EXPECT_FALSE(view.valid(1, 0));
  static_assert(decltype(view)::is_physical_root);
  static_assert(!di::Describable<decltype(view)>);
}

TEST(DESCRIPTOR_SUITE, MovesPreserveTheDescriptorInvariant) {
  static_assert(std::is_nothrow_move_constructible_v<hl::LayoutDescriptor>);
  static_assert(std::is_nothrow_move_assignable_v<hl::LayoutDescriptor>);
  const auto moved_from = hl::decode(
      "hl1;bytes1;empty=1;disabled=1;disp=0;shape=();strides=();logical=()");
  const auto scalar = hl::decode(
      "hl1;int32;empty=0;disabled=0;disp=0;shape=();strides=();logical=()");
  for (const auto &original :
       { di::domain<32>(32, 5), scalar, di::domain<1>(0, 5), moved_from }) {
    auto source = original;
    auto destination = std::move(source);
    EXPECT_EQ(destination, original);
    EXPECT_EQ(source, moved_from);
    EXPECT_EQ(hl::decode(hl::encode(source)), source);
    EXPECT_TRUE(hl::compatible(source, moved_from));

    auto assigned = di::domain<1>(3);
    assigned = std::move(destination);
    EXPECT_EQ(hl::encode(assigned), hl::encode(original));
    EXPECT_EQ(destination, moved_from);
    EXPECT_TRUE(hl::compatible(destination, destination));

    const auto *saved = &assigned;
    source = *saved;
    EXPECT_EQ(source, original);
    auto *same = &assigned;
    assigned = std::move(*same);
    EXPECT_EQ(assigned, original);
  }
}

TEST(DESCRIPTOR_SUITE, FirstMismatchUsesCanonicalCompatibility) {
  using Mismatch = hl::LayoutMismatch;
  const auto check = [](const auto &first, const auto &second,
                        Mismatch expected) {
    EXPECT_EQ(hl::first_layout_mismatch(first, second), expected);
    EXPECT_EQ(hl::first_layout_mismatch(second, first), expected);
    EXPECT_FALSE(hl::compatible(first, second));
  };
  check(di::domain<1, float>(13), di::domain<1, int>(14), Mismatch::value_kind);
  check(di::domain<1, float>(13), di::domain<1, double>(13),
        Mismatch::value_size);
  check(di::domain<1>(13), di::domain<1>(13, 1), Mismatch::logical_rank);
  check(di::domain<4>(13, 5), di::domain<4>(13, 6), Mismatch::logical_extents);
  check(di::domain<1>(13), di::domain<16>(13), Mismatch::span);

  const auto disabled = hl::decode("hl1;float64;empty=1;disabled=1;disp=0;"
                                   "shape=(0);strides=(1);logical=(0)");
  check(di::domain<1>(0), disabled, Mismatch::disabled);

  const auto flat = hl::decode("hl1;int32;empty=0;disabled=0;disp=0;shape=(2,2)"
                               ";strides=(1,2);logical=(2,2)");
  const auto shifted = hl::decode("hl1;int32;empty=0;disabled=0;disp=1;shape=("
                                  "2,2);strides=(1,2);logical=(2,2)");
  const auto transposed = hl::decode("hl1;int32;empty=0;disabled=0;disp=0;"
                                     "shape=(2,2);strides=(2,1);logical=(2,2)");
  check(flat, shifted, Mismatch::displacement);
  check(flat, transposed, Mismatch::mode_offsets);

  const auto tiled = di::domain<32>(32, 5);
  const auto linear = di::domain<1>(32, 5);
  EXPECT_NE(hl::encode(tiled), hl::encode(linear));
  EXPECT_FALSE(hl::first_layout_mismatch(tiled, linear).has_value());
  EXPECT_TRUE(hl::compatible(tiled, linear));
}

TEST(DESCRIPTOR_SUITE, NamedCompatibilityAndRoundTrip) {
  const auto five = hl::c<5>;
  const auto flat = di::describe(
      hl::make_layout(hl::make_tuple(32, 5), hl::make_tuple(1, 32)));
  const auto nested =
      di::describe(hl::make_layout(hl::make_tuple(hl::make_tuple(4, 8), 5),
                                   hl::make_tuple(hl::make_tuple(1, 4), 32)));
  di::check_pair(di::domain<32>(32, 5, 5), di::domain<1>(32, 5, 5), true);
  di::check_pair(di::domain<32>(hl::c<32>, five, five), di::domain<1>(32, 5, 5),
                 true);
  di::check_pair(di::domain<16>(16), di::domain<1>(16), true);
  di::check_pair(di::domain<4>(hl::c<64>, five, five), di::domain<4>(64, 5, 5),
                 true);
  di::check_pair(di::domain<4>(13, 5, 5), di::domain<4>(13, 5, 5), true);
  di::check_pair(nested, flat, true);
  di::check_pair(di::domain<4>(13, 5, 5), di::domain<1>(13, 5, 5), false);
  di::check_pair(di::domain<4>(64, 5, 5), di::domain<1>(64, 5, 5), false);
  di::check_pair(di::domain<32>(64, 5, 5), di::domain<1>(64, 5, 5), false);
  di::check_pair(di::domain<16>(13), di::domain<1>(13), false);
  di::check_pair(di::domain<16>(13, 5, 5), di::domain<1>(13, 5, 5), false);
  di::check_pair(di::domain<32>(1, 5, 5), di::domain<1>(1, 5, 5), false);
  di::check_pair(di::domain<16>(13), di::domain<16>(14), false);
  di::check_pair(di::domain<4>(13, 5), di::domain<4>(16, 5), false);
  di::check_pair(di::domain<1>(8, 5, 5), di::domain<1>(8, 5, 6), false);
  di::check_pair(di::domain<1>(8, 5, 5), di::domain<1>(8, 5, 5, 1), false);
  di::check_pair(di::domain<1, float>(8, 5), di::domain<1>(8, 5), false);
  di::check_pair(di::domain<1, std::int64_t>(8, 5),
                 di::domain<1, std::uint64_t>(8, 5), false);
  const auto row =
      di::describe(hl::make_layout(hl::make_tuple(4, 8), hl::make_tuple(8, 1)));
  const auto column =
      di::describe(hl::make_layout(hl::make_tuple(4, 8), hl::make_tuple(1, 4)));
  di::check_pair(row, column, false);
  const auto split = di::describe(hl::make_layout(
      hl::make_tuple(hl::make_tuple(4), hl::make_tuple(8, 5)),
      hl::make_tuple(hl::make_tuple(1), hl::make_tuple(4, 32))));
  di::check_pair(split, nested, false);
  di::check_pair(di::domain<64>(64, 5), di::domain<1>(64, 5), true);
}

TEST(DESCRIPTOR_SUITE, EmptyAndDisabled) {
  di::check_pair(di::domain<4>(0, 5, 5), di::domain<1>(0, 5, 5), true);
  di::check_pair(di::domain<4>(0, 5, 5), di::domain<1>(0, 5, 6), false);
  di::check_pair(di::domain<4>(13, 0, 5), di::domain<1>(13, 0, 5), true);
  const auto empty = hl::make_layout(hl::make_tuple(0), hl::make_tuple(0));
  using Mapping = std::remove_cv_t<decltype(empty)>;
  const auto disabled = di::describe(Mapping{});
  const auto enabled_empty = di::describe(empty);
  EXPECT_TRUE(empty.enabled());
  EXPECT_FALSE(Mapping{}.enabled());
  EXPECT_TRUE(hl::encode(disabled).find(";empty=1;disabled=1;") !=
              std::string::npos);
  EXPECT_TRUE(hl::encode(enabled_empty).find(";empty=1;disabled=0;") !=
              std::string::npos);
  di::check_pair(disabled, enabled_empty, false);
  di::check_pair(disabled, disabled, true);
  using Extents = Kokkos::extents<std::size_t, 32, 5, 5>;
  di::check_pair(di::describe(sd::DomainLayout<Extents, 4>{}),
                 di::describe(sd::DomainLayout<Extents, 1>{}), true);
  di::check_pair(di::describe(sd::DomainLayout<Extents, 4>{}),
                 di::domain<4>(hl::c<32>, hl::c<5>, hl::c<5>), false);
  const auto scalar = hl::make_layout(hl::make_tuple(), hl::make_tuple());
  di::check_pair(di::describe(scalar), di::describe(scalar), true);
  di::check_pair(di::describe(scalar),
                 di::describe(std::remove_cv_t<decltype(scalar)>{}), false);
}

TEST(DESCRIPTOR_SUITE, RepeatedClipAndDisplacement) {
  constexpr std::string_view prefix = "hl1;int32;empty=0;disabled=0;disp=";
  const auto first =
      hl::decode(std::string(prefix) +
                 "0;shape=((3,4,4),1);strides=((1,10,100),0);logical=(3,1)");
  const auto second = hl::decode(std::string(prefix) +
                                 "0;shape=(3,2);strides=(1,330);logical=(3,1)");
  const auto displaced = hl::decode(
      std::string(prefix) + "1;shape=(3,2);strides=(1,329);logical=(3,1)");
  di::check_pair(first, second, true);
  di::check_pair(first, displaced, false);
}

TEST(DESCRIPTOR_SUITE, ArithmeticBoundaries) {
  constexpr auto max = std::numeric_limits<std::size_t>::max();
  // One-byte elements keep the byte count equal to the span.
  const std::string prefix = "hl1;bytes1;empty=0;disabled=0;disp=";
  const auto max_span = hl::decode(prefix + std::to_string(max - 1) +
                                   ";shape=();strides=();logical=()");
  di::check_pair(max_span, max_span, true);
  // The first extent times its stride overflows during a merge check.
  // The span still fits because the second leaf has a smaller stride.
  const auto large_stride =
      hl::decode(prefix + "0;shape=((2,2));strides=((" +
                 std::to_string(max / 2 + 1) + ",1));logical=(3)");
  di::check_pair(large_stride, large_stride, true);
  EXPECT_THROW(hl::decode(prefix + std::to_string(max) +
                          ";shape=();strides=();logical=()"),
               std::runtime_error);
  EXPECT_THROW(hl::decode(prefix + "0;shape=((" + std::to_string(max) +
                          ",2));strides=((1,1));logical=(2)"),
               std::runtime_error);
  // The span fits and its size in bytes does not.
  const std::string half = std::to_string(max / 2 + 1);
  const std::string tail = ";shape=(" + half + ");strides=(1);logical=(1)";
  EXPECT_NO_THROW(hl::decode(prefix + "0" + tail));
  EXPECT_THROW(hl::decode("hl1;int16;empty=0;disabled=0;disp=0" + tail),
               std::runtime_error);
  EXPECT_THROW(hl::decode("hl1;bytes" + std::to_string(max) +
                          ";empty=0;disabled=0;disp=0;shape=(2);strides=(1)"
                          ";logical=(2)"),
               std::runtime_error);
}

TEST(DESCRIPTOR_SUITE, DecodeRejectsMalformed) {
  const std::string prefix = "hl1;int32;empty=0;disabled=0;disp=0;";
  const std::string tail = "shape=(2);strides=(1);logical=(2)";
  const auto max = std::to_string(std::numeric_limits<std::size_t>::max());
  for (const auto &text :
       { "hl2;" + prefix.substr(4) + tail, prefix, prefix + tail.substr(0, 25),
         prefix + "shape=(2;strides=(1);logical=(2)",
         prefix + "shape=(a);strides=(1);logical=(2)",
         prefix + "shape=(" + max + "0);strides=(1);logical=(2)",
         prefix + "shape=(" + max + ");strides=(2);logical=(2)",
         prefix + "shape=(0);strides=(1);logical=(0)",
         prefix + "shape=((2));strides=(1);logical=(2)",
         prefix + "shape=(2);strides=(1);logical=(3)",
         prefix + "shape=(2,);strides=(1);logical=(2)",
         prefix + "shape=(02);strides=(1);logical=(2)",
         "hl1;int32;empty=0;disabled=1;disp=0;" + tail,
         "hl1;int32;empty=0;disp=0;" + tail, prefix + tail + ";" }) {
    SCOPED_TRACE(text);
    EXPECT_THROW(hl::decode(text), std::runtime_error);
  }
}

// Well-formed text that no Layout can produce.
TEST(DESCRIPTOR_SUITE, DecodeRejectsImpossibleLayouts) {
  const std::string enabled = ";empty=0;disabled=0;disp=0;";
  const std::string flat = "shape=(2,2);strides=(1,2);logical=(2,2)";
  const auto accepts = [](const std::string &text) {
    SCOPED_TRACE(text);
    EXPECT_EQ(hl::encode(hl::decode(text)), text);
  };
  const auto rejects = [](const std::string &text) {
    SCOPED_TRACE(text);
    EXPECT_THROW(hl::decode(text), std::runtime_error);
  };
  accepts("hl1;int32" + enabled + flat);
  // A zero stride broadcasts and equal strides overlap.
  rejects("hl1;int32" + enabled + "shape=(2);strides=(0);logical=(2)");
  rejects("hl1;int32" + enabled + "shape=(2,2);strides=(1,1);logical=(2,2)");
  accepts("hl1;int32" + enabled + "shape=(2,1);strides=(1,0);logical=(2,1)");
  // An enabled layout is empty only if a logical extent is zero.
  rejects("hl1;int32;empty=1;disabled=0;disp=7;" + flat);
  rejects("hl1;int32;empty=1;disabled=0;disp=0;shape=();strides=();logical=()");
  accepts("hl1;int32;empty=1;disabled=0;disp=0;shape=(2,2);strides=(1,2);"
          "logical=(0,2)");
  accepts("hl1;int32;empty=1;disabled=1;disp=0;" + flat);
  // Widths no arithmetic type has.
  for (const auto *type :
       { "float8", "float24", "float256", "int24", "uint40", "int256" }) {
    rejects("hl1;" + std::string(type) + enabled + flat);
  }
  for (const auto *type :
       { "float16", "float128", "int8", "uint128", "bytes3" }) {
    accepts("hl1;" + std::string(type) + enabled + flat);
  }
}

TEST(DESCRIPTOR_SUITE, DecodeDeepRoundTrip) {
  const std::string open(5000, '(');
  const std::string close(5000, ')');
  const std::string text = "hl1;int32;empty=0;disabled=0;disp=0;shape=" + open +
                           "2" + close + ";strides=" + open + "1" + close +
                           ";logical=(2)";
  EXPECT_EQ(hl::encode(hl::decode(text)), text);
}

TEST(DESCRIPTOR_SUITE, DecodeMutations) {
  const std::array seeds{ hl::encode(di::domain<4>(13, 5)),
                          hl::encode(di::domain<1>(0, 5)),
                          hl::encode(di::domain<32, float>(32)),
                          hl::encode(di::describe(hl::make_layout(
                              hl::make_tuple(), hl::make_tuple()))) };
  constexpr std::string_view chars = "0123456789=;,()hfxyz \t";
  std::mt19937 random(2361);
  for (int i = 0; i < 20'000; ++i) {
    std::string text = seeds[random() % seeds.size()];
    const auto pos = random() % text.size();
    const auto value = chars[random() % chars.size()];
    switch (random() % 3) {
    case 0:
      text[pos] = value;
      break;
    case 1:
      text.insert(pos, 1, value);
      break;
    case 2:
      text.erase(pos, 1);
      break;
    }
    try {
      EXPECT_EQ(hl::encode(hl::decode(text)), text) << text;
    } catch (const std::runtime_error &) {
      // Invalid encodings must throw this exception type.
    }
  }
}

TEST(DESCRIPTOR_SUITE, CompatibilityOffsetOracle) {
  struct Sample {
    hl::LayoutDescriptor descriptor;
    std::size_t span;
    std::vector<std::size_t> offsets;
  };
  for (int logical = 1; logical <= 3; ++logical) {
    for (int rank = 1; rank <= 3; ++rank) {
      std::vector<Sample> samples;
      const auto sample = [&samples, logical, rank](const auto &mapping) {
        std::vector<std::size_t> offsets;
        for (int i = 0; i < logical; ++i) {
          for (int j = 0; j < (rank > 1 ? 2 : 1); ++j) {
            for (int k = 0; k < (rank > 2 ? 2 : 1); ++k) {
              if constexpr (std::remove_cvref_t<decltype(mapping)>::rank() ==
                            1) {
                offsets.push_back(mapping.offset(hl::make_tuple(i)));
              } else if constexpr (std::remove_cvref_t<
                                       decltype(mapping)>::rank() == 2) {
                offsets.push_back(mapping.offset(hl::make_tuple(i, j)));
              } else {
                offsets.push_back(mapping.offset(hl::make_tuple(i, j, k)));
              }
            }
          }
        }
        samples.push_back(
            { di::describe(mapping), mapping.required_span_size(), offsets });
      };
      const auto add = [&](auto shape, auto strides, auto bounds) {
        sample(hl::Layout<decltype(shape), decltype(strides),
                          specfem::experimental::layout_impl::static_zero,
                          decltype(bounds)>(shape, strides, bounds));
      };
      for (int inner = 1; inner <= 3; ++inner) {
        for (int outer = 1; outer <= 3; ++outer) {
          if (inner * outer < logical) {
            continue;
          }
          for (int stride = 1; stride <= 3; ++stride) {
            for (int gap = 0; gap <= 2; ++gap) {
              const int outer_stride = inner * stride + gap;
              const int span =
                  (inner - 1) * stride + (outer - 1) * outer_stride + 1;
              const auto shape = hl::make_tuple(inner, outer);
              const auto steps = hl::make_tuple(stride, outer_stride);
              if (rank == 1) {
                add(hl::make_tuple(shape), hl::make_tuple(steps),
                    hl::make_tuple(logical));
                if (inner * outer <= 3) {
                  add(hl::make_tuple(inner * outer), hl::make_tuple(stride),
                      hl::make_tuple(logical));
                }
              } else if (rank == 2) {
                add(hl::make_tuple(shape, 2), hl::make_tuple(steps, span),
                    hl::make_tuple(logical, 2));
              } else {
                add(hl::make_tuple(shape, 2, 2),
                    hl::make_tuple(steps, span, 2 * span),
                    hl::make_tuple(logical, 2, 2));
              }
            }
          }
        }
      }
      for (const auto &first : samples) {
        for (const auto &second : samples) {
          EXPECT_EQ(hl::compatible(first.descriptor, second.descriptor),
                    first.span == second.span &&
                        first.offsets == second.offsets)
              << hl::encode(first.descriptor) << '\n'
              << hl::encode(second.descriptor);
        }
      }
    }
  }
}
