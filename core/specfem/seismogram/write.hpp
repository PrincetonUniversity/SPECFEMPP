#pragma once

#include "specfem/seismogram/format/ascii.hpp"
#include "specfem/seismogram/format/sac.hpp"
#include <optional>
#include <string>
#include <utility>

namespace specfem::seismogram {

/**
 * @brief Write one ASCII or SAC file per station, wavefield and component.
 *
 * Takes host-accessible samples and requires an active SPECFEM++ runtime
 * context. Each trace range supplies one time and indexable component values
 * per sample. The function consumes the ranges before returning.
 *
 * @tparam Format ASCII or SAC.
 * @tparam Stations Sized range of station descriptors.
 * @tparam Receivers Trace provider with a dimension tag and sample count.
 * @param stations Stations to write, with their names, media and wavefields.
 * @param receivers Provider of host traces and the SAC start time.
 * @param gen Channel names and sample interval.
 * @param output_folder Existing directory for the component files.
 * @param starttime Optional SAC reference time in UTC.
 * @throws std::runtime_error If an output file cannot be opened.
 */
template <specfem::enums::seismogram_format Format, typename Stations,
          typename Receivers>
void write_seismogram(
    Stations &&stations, Receivers &receivers, ChannelGenerator &gen,
    const std::string &output_folder,
    std::optional<specfem::datetime::type> starttime = std::nullopt) {
  impl::SeismogramFormatWriter<Format>::write(std::forward<Stations>(stations),
                                              receivers, gen, output_folder,
                                              starttime);
}

} // namespace specfem::seismogram
