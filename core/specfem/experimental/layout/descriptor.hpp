#pragma once

#include "specfem/experimental/layout/view.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <climits>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

/** @cond */
namespace specfem::experimental::layout_impl {

// Shared by the runtime description and the device-side exact comparison.
template <typename Mapping>
KOKKOS_INLINE_FUNCTION constexpr auto physical_descriptor(const Mapping &m) {
  const auto logical_extents =
      [&]<std::size_t... I>(std::index_sequence<I...>) {
        return layout::make_tuple(m.template extent<I>()...);
      }(std::make_index_sequence<Mapping::rank()>{});
  return layout::make_tuple(m.shape(), m.strides(), m.displacement(),
                            logical_extents);
}

template <typename View>
concept DescribableRoot =
    View::is_physical_root && is_layout_v<typename View::mapping_type>;

enum class DescriptorTokenKind { open, close, leaf };

struct DescriptorToken {
  DescriptorTokenKind kind;
  std::size_t extent = 0;
  std::size_t stride = 0;
  bool operator==(const DescriptorToken &) const = default;
};

template <typename Shape, typename Strides>
void append_descriptor_tree(const Shape &shape, const Strides &strides,
                            std::vector<DescriptorToken> &out) {
  if constexpr (layout::is_tuple_v<Shape>) {
    out.push_back({ DescriptorTokenKind::open });
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (append_descriptor_tree(layout::get<I>(shape), layout::get<I>(strides),
                              out),
       ...);
    }(std::make_index_sequence<layout::tuple_size_v<Shape>>{});
    out.push_back({ DescriptorTokenKind::close });
  } else {
    out.push_back(
        { DescriptorTokenKind::leaf, integer(shape), integer(strides) });
  }
}

[[noreturn]] inline void descriptor_error(std::string_view problem) {
  throw std::runtime_error("layout descriptor: " + std::string(problem));
}

inline bool descriptor_product_fits(std::size_t a, std::size_t b) {
  return a == 0 || b <= std::numeric_limits<std::size_t>::max() / a;
}

inline std::size_t descriptor_product(std::size_t a, std::size_t b) {
  if (!descriptor_product_fits(a, b)) {
    descriptor_error("arithmetic overflow");
  }
  return a * b;
}

inline std::size_t descriptor_sum(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    descriptor_error("span overflow");
  }
  return a + b;
}

inline std::size_t descriptor_number(std::string_view &text) {
  std::size_t value = 0;
  if (text.empty()) {
    descriptor_error("expected a decimal number");
  }
  const char *first = text.data();
  const auto result = std::from_chars(first, first + text.size(), value);
  if (result.ec == std::errc::result_out_of_range) {
    descriptor_error("decimal overflow");
  }
  if (result.ec != std::errc{} || (*first == '0' && result.ptr != first + 1)) {
    descriptor_error("expected a canonical decimal number");
  }
  text.remove_prefix(result.ptr - first);
  return value;
}

inline bool consume_descriptor_char(std::string_view &text, char c) {
  if (!text.starts_with(c)) {
    return false;
  }
  text.remove_prefix(1);
  return true;
}

// The closing tokens track tuple boundaries without recursive parsing.
inline std::vector<DescriptorToken>
parse_descriptor_tree(std::string_view text) {
  using enum DescriptorTokenKind;
  std::vector<DescriptorToken> tree;
  if (!text.starts_with('(')) {
    descriptor_error("expected a tuple");
  }
  std::size_t depth = 0;
  do {
    while (consume_descriptor_char(text, '(')) {
      tree.push_back({ open });
      ++depth;
      if (text.starts_with(')')) {
        break;
      }
    }
    if (tree.back().kind != open || !text.starts_with(')')) {
      tree.push_back({ leaf, descriptor_number(text) });
    }
    while (depth != 0 && consume_descriptor_char(text, ')')) {
      tree.push_back({ close });
      --depth;
    }
    if (depth != 0 && !consume_descriptor_char(text, ',')) {
      descriptor_error("expected a comma or closing parenthesis");
    }
  } while (depth != 0);
  if (!text.empty()) {
    descriptor_error("trailing tree characters");
  }
  // The descriptor stores the top-level modes. The outer delimiters are
  // implicit, so rank zero requires no tokens.
  tree.pop_back();
  tree.erase(tree.begin());
  return tree;
}

inline void render_descriptor_tree(std::span<const DescriptorToken> tree,
                                   bool strides, std::string &out) {
  using enum DescriptorTokenKind;
  out += '(';
  auto previous = open;
  for (const auto &token : tree) {
    if (previous != open && token.kind != close) {
      out += ',';
    }
    switch (token.kind) {
    case open:
      out += '(';
      break;
    case close:
      out += ')';
      break;
    case leaf:
      out += std::to_string(strides ? token.stride : token.extent);
      break;
    }
    previous = token.kind;
  }
  out += ')';
}

inline std::span<const DescriptorToken>
take_descriptor_mode(std::span<const DescriptorToken> &remaining) {
  using enum DescriptorTokenKind;
  std::size_t depth = 0;
  std::size_t length = 0;
  do {
    const auto kind = remaining[length++].kind;
    depth += kind == open;
    depth -= kind == close;
  } while (depth != 0);
  const auto mode = remaining.first(length);
  remaining = remaining.subspan(length);
  return mode;
}

inline std::vector<DescriptorToken>
canonical_descriptor_mode(std::span<const DescriptorToken> mode,
                          std::size_t logical_extent) {
  std::vector<DescriptorToken> result;
  std::size_t extent = 1;
  for (const auto &leaf : mode) {
    if (leaf.kind != DescriptorTokenKind::leaf || leaf.extent == 1) {
      continue;
    }
    extent *= leaf.extent;
    if (!result.empty() &&
        descriptor_product_fits(result.back().extent, result.back().stride) &&
        leaf.stride == result.back().extent * result.back().stride) {
      result.back().extent *= leaf.extent;
    } else {
      result.push_back(leaf);
    }
  }
  while (!result.empty()) {
    auto &outer = result.back();
    extent /= outer.extent;
    const auto clipped =
        logical_extent / extent + (logical_extent % extent != 0);
    if (clipped > 1) {
      outer.extent = clipped;
      break;
    }
    result.pop_back();
  }
  return result;
}

} // namespace specfem::experimental::layout_impl
/** @endcond */

namespace specfem::experimental::layout {

/** @brief First field that differs under the layout compatibility rules. */
enum class LayoutMismatch {
  value_kind,
  value_size,
  logical_rank,
  logical_extents,
  disabled,
  empty,
  displacement,
  span,
  mode_offsets,
};

/**
 * @brief Owning host metadata for a physical root's element and mapping.
 *
 * Moving a descriptor leaves its source as a disabled rank-zero descriptor
 * for one-byte opaque elements. Self-move preserves the original descriptor.
 */
class LayoutDescriptor {
public:
  LayoutDescriptor(const LayoutDescriptor &) = default;

  LayoutDescriptor(LayoutDescriptor &&other) noexcept : LayoutDescriptor() {
    swap(other);
  }

  LayoutDescriptor &operator=(LayoutDescriptor other) noexcept {
    swap(other);
    return *this;
  }

  /** @brief Compare raw metadata, including tree topology. */
  bool operator==(const LayoutDescriptor &) const = default;

private:
  enum class ValueKind { signed_integer, unsigned_integer, floating, opaque };

  LayoutDescriptor() = default;

  void swap(LayoutDescriptor &other) noexcept {
    std::swap(kind_, other.kind_);
    std::swap(value_size_, other.value_size_);
    std::swap(empty_, other.empty_);
    std::swap(disabled_, other.disabled_);
    std::swap(displacement_, other.displacement_);
    tree_.swap(other.tree_);
    logical_.swap(other.logical_);
    std::swap(span_, other.span_);
  }

  template <typename RootView>
    requires layout_impl::DescribableRoot<RootView>
  friend LayoutDescriptor describe(const RootView &view);
  friend std::string encode(const LayoutDescriptor &descriptor);
  friend LayoutDescriptor decode(std::string_view text);
  friend std::optional<LayoutMismatch>
  first_layout_mismatch(const LayoutDescriptor &first,
                        const LayoutDescriptor &second);

  void validate() {
    const auto envelope = std::span<const layout_impl::DescriptorToken>(tree_);
    auto modes = envelope;
    std::size_t envelope_extent = 1;
    if (disabled_ && !empty_) {
      layout_impl::descriptor_error("disabled layout must be empty");
    }
    if (kind_ != ValueKind::opaque) {
      // Arithmetic types have power-of-two sizes of at most 16 bytes, and
      // no floating-point type is one byte wide.
      const std::size_t minimum = kind_ == ValueKind::floating ? 2 : 1;
      if (!std::has_single_bit(value_size_) || value_size_ < minimum ||
          value_size_ > 16) {
        layout_impl::descriptor_error("unsupported numeric width");
      }
    }
    bool zero_extent = false;
    for (const auto logical_extent : logical_) {
      if (modes.empty()) {
        layout_impl::descriptor_error("logical rank exceeds shape rank");
      }
      const auto mode = layout_impl::take_descriptor_mode(modes);
      const auto zero_leaf = [](const layout_impl::DescriptorToken &token) {
        return token.kind == layout_impl::DescriptorTokenKind::leaf &&
               token.extent == 0;
      };
      std::size_t mode_extent = 0;
      if (std::none_of(mode.begin(), mode.end(), zero_leaf)) {
        mode_extent = 1;
        for (const auto &token : mode) {
          if (token.kind == layout_impl::DescriptorTokenKind::leaf) {
            mode_extent =
                layout_impl::descriptor_product(mode_extent, token.extent);
          }
        }
      }
      if (logical_extent > mode_extent) {
        layout_impl::descriptor_error("logical extent exceeds its shape");
      }
      zero_extent = zero_extent || logical_extent == 0;
      if (!empty_) {
        if (logical_extent == 0) {
          layout_impl::descriptor_error("zero extent with empty=0");
        }
        envelope_extent =
            layout_impl::descriptor_product(envelope_extent, mode_extent);
      }
    }
    if (!modes.empty()) {
      layout_impl::descriptor_error("logical rank is smaller than shape rank");
    }
    // A Layout is empty exactly when it is disabled or an extent is zero.
    if (empty_ && !disabled_ && !zero_extent) {
      layout_impl::descriptor_error(
          "empty=1 requires disabled=1 or a zero logical extent");
    }
    if (!empty_) {
      span_ = layout_impl::descriptor_sum(displacement_, 1);
      for (const auto &token : envelope) {
        if (token.kind == layout_impl::DescriptorTokenKind::leaf) {
          span_ = layout_impl::descriptor_sum(
              span_,
              layout_impl::descriptor_product(token.extent - 1, token.stride));
        }
      }
      // Readers size buffers from the byte count, so it must be representable.
      (void)layout_impl::descriptor_product(span_, value_size_);
      // Root layouts certify this at construction only in debug builds. The
      // span above bounds every sum in the certificate, so it cannot overflow.
      std::vector<layout_impl::Leaf> leaves;
      for (const auto &token : envelope) {
        if (token.kind == layout_impl::DescriptorTokenKind::leaf &&
            token.extent > 1) {
          leaves.push_back({ token.extent, token.stride });
        }
      }
      switch (layout_impl::certify_leaves(leaves.data(), leaves.size())) {
      case layout_impl::Uniqueness::broadcast:
        layout_impl::descriptor_error("zero stride on a nonsingleton leaf");
      case layout_impl::Uniqueness::overlap:
        layout_impl::descriptor_error("stride separation failed");
      case layout_impl::Uniqueness::certified:
        break;
      }
    }
  }

  ValueKind kind_ = ValueKind::opaque;
  std::size_t value_size_ = 1;
  bool empty_ = true;
  bool disabled_ = true;
  std::size_t displacement_ = 0;
  std::vector<layout_impl::DescriptorToken> tree_;
  std::vector<std::size_t> logical_;
  std::size_t span_ = 0;
};

/**
 * @brief Describe a physical root without accessing its backing allocation.
 * @tparam RootView Physical root over Layout or a named mapping that
 * promises equivalent state, validity, offsets and span.
 * @param view View to describe through its host handle.
 * @return Owning descriptor with static and dynamic leaf values normalized.
 * @throws std::runtime_error If the root's span differs from the encoded
 * envelope span, metadata arithmetic overflows, or a nonempty root fails the
 * uniqueness certificate of Layout.
 */
template <typename RootView>
  requires layout_impl::DescribableRoot<RootView>
LayoutDescriptor describe(const RootView &view) {
  using T = typename RootView::non_const_value_type;
  using Kind = LayoutDescriptor::ValueKind;
  LayoutDescriptor descriptor;
  if constexpr (std::is_floating_point_v<T>) {
    descriptor.kind_ = Kind::floating;
  } else if constexpr (std::is_integral_v<T>) {
    descriptor.kind_ =
        std::is_signed_v<T> ? Kind::signed_integer : Kind::unsigned_integer;
  }
  descriptor.value_size_ = sizeof(T);
  descriptor.empty_ = view.layout().empty();
  descriptor.disabled_ = !view.layout().enabled();
  const auto parts = layout_impl::physical_descriptor(view.layout());
  static_assert(tuple_size_v<decltype(parts)> == 4);
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (layout_impl::append_descriptor_tree(
         get<I>(get<0>(parts)), get<I>(get<1>(parts)), descriptor.tree_),
     ...);
  }(std::make_index_sequence<RootView::rank()>{});
  descriptor.displacement_ = layout_impl::integer(get<2>(parts));
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (descriptor.logical_.push_back(layout_impl::integer(get<I>(get<3>(parts)))),
     ...);
  }(std::make_index_sequence<RootView::rank()>{});
  descriptor.validate();
  if (descriptor.span_ != view.required_span_size()) {
    layout_impl::descriptor_error("root span differs from its envelope span");
  }
  return descriptor;
}

/**
 * @brief Encode the raw descriptor in the hl1 format.
 * @param descriptor Metadata to encode.
 * @return Text with the original shape and stride trees.
 */
inline std::string encode(const LayoutDescriptor &descriptor) {
  using Kind = LayoutDescriptor::ValueKind;
  constexpr std::array prefixes{ "int", "uint", "float", "bytes" };
  const auto width = descriptor.kind_ == Kind::opaque
                         ? descriptor.value_size_
                         : descriptor.value_size_ * CHAR_BIT;
  std::string text = "hl1;";
  text += prefixes[static_cast<std::size_t>(descriptor.kind_)];
  text += std::to_string(width);
  text += descriptor.empty_ ? ";empty=1" : ";empty=0";
  text += descriptor.disabled_ ? ";disabled=1" : ";disabled=0";
  text += ";disp=" + std::to_string(descriptor.displacement_) + ";shape=";
  layout_impl::render_descriptor_tree(descriptor.tree_, false, text);
  text += ";strides=";
  layout_impl::render_descriptor_tree(descriptor.tree_, true, text);
  text += ";logical=(";
  const char *separator = "";
  for (const auto extent : descriptor.logical_) {
    text += separator;
    text += std::to_string(extent);
    separator = ",";
  }
  text += ')';
  return text;
}

/**
 * @brief Decode and validate hl1 text.
 * @param text Canonical hl1 text.
 * @return Owning descriptor with the original tree topology.
 * @throws std::runtime_error If the encoding is malformed or no Layout can
 * produce the metadata. The checks cover the numeric width, the empty and
 * disabled flags, logical extents, the uniqueness certificate of Layout, and
 * overflow of the span and of its size in bytes. The displacement is not
 * restricted.
 */
inline LayoutDescriptor decode(std::string_view text) {
  using Kind = LayoutDescriptor::ValueKind;
  auto field = [&text](std::string_view prefix) {
    const auto end = text.find(';');
    auto value = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    if (!value.starts_with(prefix)) {
      layout_impl::descriptor_error("expected " + std::string(prefix));
    }
    value.remove_prefix(prefix.size());
    return value;
  };
  if (field("") != "hl1") {
    layout_impl::descriptor_error("unknown version");
  }
  LayoutDescriptor descriptor;
  auto type = field("");
  const auto first_digit = type.find_first_of("0123456789");
  const auto name = type.substr(0, first_digit);
  type.remove_prefix(name.size());
  const auto width = layout_impl::descriptor_number(type);
  if (!type.empty() || width == 0) {
    layout_impl::descriptor_error("invalid value width");
  }
  if (name == "bytes") {
    descriptor.value_size_ = width;
  } else {
    if (width % CHAR_BIT != 0) {
      layout_impl::descriptor_error("bit width must be a multiple of CHAR_BIT");
    }
    descriptor.value_size_ = width / CHAR_BIT;
    if (name == "int") {
      descriptor.kind_ = Kind::signed_integer;
    } else if (name == "uint") {
      descriptor.kind_ = Kind::unsigned_integer;
    } else if (name == "float") {
      descriptor.kind_ = Kind::floating;
    } else {
      layout_impl::descriptor_error("unknown value kind");
    }
  }
  const auto flag = [&field](std::string_view key) {
    const auto value = field(key);
    if (value != "0" && value != "1") {
      layout_impl::descriptor_error(std::string(key) + "must be 0 or 1");
    }
    return value == "1";
  };
  descriptor.empty_ = flag("empty=");
  descriptor.disabled_ = flag("disabled=");
  auto displacement = field("disp=");
  descriptor.displacement_ = layout_impl::descriptor_number(displacement);
  if (!displacement.empty()) {
    layout_impl::descriptor_error("invalid displacement");
  }

  descriptor.tree_ = layout_impl::parse_descriptor_tree(field("shape="));
  const auto strides = layout_impl::parse_descriptor_tree(field("strides="));
  if (strides.size() != descriptor.tree_.size()) {
    layout_impl::descriptor_error("shape and stride topology differ");
  }
  for (std::size_t i = 0; i < strides.size(); ++i) {
    if (strides[i].kind != descriptor.tree_[i].kind) {
      layout_impl::descriptor_error("shape and stride topology differ");
    }
    descriptor.tree_[i].stride = strides[i].extent;
  }

  if (!text.starts_with("logical=")) {
    layout_impl::descriptor_error("expected logical=");
  }
  const auto logical = layout_impl::parse_descriptor_tree(text.substr(8));
  for (const auto &token : logical) {
    if (token.kind != layout_impl::DescriptorTokenKind::leaf) {
      layout_impl::descriptor_error("logical extents must be decimal leaves");
    }
    descriptor.logical_.push_back(token.extent);
  }
  descriptor.validate();
  return descriptor;
}

/**
 * @brief Identify the first failing layout compatibility check.
 * @param first First descriptor.
 * @param second Second descriptor.
 * @return No value for compatible descriptors, otherwise the first mismatch
 * in LayoutMismatch declaration order. Matching empty layouts skip the
 * displacement, span and offset checks. Descriptors with equal logical
 * extents and disabled flags always agree on the empty flag, so
 * LayoutMismatch::empty is not returned.
 */
inline std::optional<LayoutMismatch>
first_layout_mismatch(const LayoutDescriptor &first,
                      const LayoutDescriptor &second) {
  if (first.kind_ != second.kind_) {
    return LayoutMismatch::value_kind;
  }
  if (first.value_size_ != second.value_size_) {
    return LayoutMismatch::value_size;
  }
  if (first.logical_.size() != second.logical_.size()) {
    return LayoutMismatch::logical_rank;
  }
  if (first.logical_ != second.logical_) {
    return LayoutMismatch::logical_extents;
  }
  if (first.disabled_ != second.disabled_) {
    return LayoutMismatch::disabled;
  }
  if (first.empty_ != second.empty_) {
    return LayoutMismatch::empty;
  }
  if (first.empty_) {
    return std::nullopt;
  }
  if (first.displacement_ != second.displacement_) {
    return LayoutMismatch::displacement;
  }
  if (first.span_ != second.span_) {
    return LayoutMismatch::span;
  }
  auto first_modes = std::span(first.tree_);
  auto second_modes = std::span(second.tree_);
  for (const auto extent : first.logical_) {
    if (layout_impl::canonical_descriptor_mode(
            layout_impl::take_descriptor_mode(first_modes), extent) !=
        layout_impl::canonical_descriptor_mode(
            layout_impl::take_descriptor_mode(second_modes), extent)) {
      return LayoutMismatch::mode_offsets;
    }
  }
  return std::nullopt;
}

/**
 * @brief Test whether two descriptors agree for a physical copy.
 * @param first First descriptor.
 * @param second Second descriptor.
 * @return True if value metadata, root state and logical extents agree and,
 * for nonempty roots, spans, displacements and every valid offset agree.
 */
inline bool compatible(const LayoutDescriptor &first,
                       const LayoutDescriptor &second) {
  return !first_layout_mismatch(first, second).has_value();
}

} // namespace specfem::experimental::layout
