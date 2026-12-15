#pragma once

#include "specfem/datatype/domain_view.hpp"
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace specfem {
namespace io {
namespace impl {

/**
 * @brief Storage tile width stamped on one group of raw checkpoint views.
 *
 * A checkpoint group stores one storage_tile_width stamp for all of its raw
 * views, so every view in the group must give the same width. Interim support
 * for raw attenuation checkpoints, removed once each checkpoint stores its
 * layout.
 */
class CheckpointTileWidth {
public:
  /**
   * @brief Record the tile width of one view written to the group.
   * @tparam ViewType Domain view type accepted by storage_tile_width.
   * @param name Dataset name, used in the error message.
   * @param view View written to the group.
   * @throws std::runtime_error If the width differs from an earlier view's.
   */
  template <typename ViewType>
  void record(const std::string &name, const ViewType &view) {
    const std::size_t width = specfem::datatype::storage_tile_width(view);
    if (width_ && *width_ != width) {
      throw std::runtime_error(
          "Wavefield checkpoint dataset " + name + " has storage tile width " +
          std::to_string(width) + " but earlier datasets in its group have " +
          std::to_string(*width_) +
          ". One group stores a single storage_tile_width stamp.");
    }
    width_ = width;
  }

  /**
   * @brief Width shared by every recorded view.
   * @return Recorded width, or zero when no view was recorded.
   */
  std::size_t value() const { return width_.value_or(0); }

private:
  std::optional<std::size_t> width_ = std::nullopt;
};

} // namespace impl
} // namespace io
} // namespace specfem
