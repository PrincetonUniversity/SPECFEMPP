#pragma once

#include "specfem/experimental/layout/physical.hpp"
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace specfem::io::impl {

/** @cond */
template <typename ViewType>
concept CheckpointLayoutRoot =
    experimental::layout_impl::PhysicalView<ViewType> &&
    experimental::layout_impl::DescribableRoot<ViewType> &&
    static_cast<bool>(
        Kokkos::SpaceAccessibility<
            Kokkos::HostSpace, typename experimental::layout_impl::PhysicalRoot<
                                   ViewType>::memory_space>::accessible);

template <CheckpointLayoutRoot ViewType>
auto checkpoint_buffer(const std::string &name, const ViewType &view) {
  if (view.storage_span_size() != view.required_span_size())
    throw std::runtime_error("Checkpoint dataset " + name +
                             " requires exact storage span");

  try {
    experimental::layout_impl::require_contiguous_storage(view);
  } catch (const std::runtime_error &error) {
    throw std::runtime_error("Checkpoint dataset " + name + ": " +
                             error.what());
  }

  using Buffer =
      Kokkos::View<typename ViewType::value_type *, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  return Buffer(view.flat_storage().data(), view.required_span_size());
}

inline std::string_view
checkpoint_mismatch_field(experimental::layout::LayoutMismatch mismatch) {
  using Field = experimental::layout::LayoutMismatch;
  switch (mismatch) {
  case Field::value_kind:
    return "value_kind";
  case Field::value_size:
    return "value_size";
  case Field::logical_rank:
    return "logical_rank";
  case Field::logical_extents:
    return "logical_extents";
  case Field::disabled:
    return "disabled";
  case Field::empty:
    return "empty";
  case Field::displacement:
    return "displacement";
  case Field::span:
    return "span";
  case Field::mode_offsets:
    return "mode_offsets";
  }
  return "unknown field";
}
/** @endcond */

/**
 * @brief Write a checkpoint payload and its layout in the same group.
 * @tparam GroupType Write-mode I/O group or file.
 * @tparam ViewType Host-accessible physical root with Kokkos storage.
 * @param group Group receiving the datasets.
 * @param name Payload dataset name. The descriptor has the suffix _layout.
 * @param view Source whose contiguous backing span includes layout padding.
 * Retain the buffer until the file completes any deferred write.
 * @throws std::runtime_error If the root does not occupy its exact contiguous
 * backing span.
 */
template <typename GroupType, typename ViewType>
void write_layout_view(GroupType &group, const std::string &name,
                       const ViewType &view) {
  static_assert(CheckpointLayoutRoot<ViewType>,
                "write_layout_view requires a host-accessible physical root; "
                "pass the host mirror of the physical root");
  if constexpr (CheckpointLayoutRoot<ViewType>) {
    namespace hl = experimental::layout;
    const auto buffer = checkpoint_buffer(name, view);
    const auto layout_name = name + "_layout";
    Kokkos::View<std::string *, Kokkos::HostSpace> text(layout_name, 1);
    text(0) = hl::encode(hl::describe(view));

    group.createDataset(name, buffer).write();
    group.createDataset(layout_name, text).write();
  }
}

/**
 * @brief Validate a saved layout before reading the checkpoint payload.
 * @tparam GroupType Read-mode I/O group or file.
 * @tparam ViewType Host-accessible physical root with mutable Kokkos elements.
 * @param group Group holding the dataset pair.
 * @param name Payload dataset name. The descriptor has the suffix _layout.
 * @param view Destination whose contiguous backing span includes padding.
 * @throws std::runtime_error If the backing span is invalid, the descriptor
 * cannot be read or decoded, or the layouts are incompatible.
 */
template <typename GroupType, typename ViewType>
void read_layout_view(GroupType &group, const std::string &name,
                      const ViewType &view) {
  static_assert(CheckpointLayoutRoot<ViewType>,
                "read_layout_view requires a host-accessible physical root; "
                "pass the host mirror of the physical root");
  if constexpr (CheckpointLayoutRoot<ViewType>) {
    static_assert(!std::is_const_v<typename ViewType::value_type>,
                  "read_layout_view requires mutable elements");
    if constexpr (!std::is_const_v<typename ViewType::value_type>) {
      namespace hl = experimental::layout;
      const auto buffer = checkpoint_buffer(name, view);
      const auto layout_name = name + "_layout";
      Kokkos::View<std::string *, Kokkos::HostSpace> text(layout_name, 1);

      const auto cannot_load =
          "Could not load checkpoint layout " + layout_name +
          ". If this dataset is missing, the checkpoint was written by an "
          "older SPECFEM++ version. Repeat the forward run to regenerate it.";
      try {
        // Some backends access the file only when read() is called.
        group.openDataset(layout_name, text).read();
      } catch (const std::exception &error) {
        std::throw_with_nested(
            std::runtime_error(cannot_load + " " + error.what()));
      } catch (...) {
        std::throw_with_nested(std::runtime_error(cannot_load));
      }

      const auto saved = [&] {
        try {
          return hl::decode(text(0));
        } catch (const std::runtime_error &error) {
          throw std::runtime_error("Invalid checkpoint layout " + layout_name +
                                   ": " + error.what());
        }
      }();
      const auto target = hl::describe(view);
      if (const auto mismatch = hl::first_layout_mismatch(saved, target)) {
        throw std::runtime_error(
            "Incompatible checkpoint layout for " + name + " (" +
            std::string(checkpoint_mismatch_field(*mismatch)) + "): file " +
            hl::encode(saved) + ", target " + hl::encode(target));
      }
      group.openDataset(name, buffer).read();
    }
  }
}

} // namespace specfem::io::impl
