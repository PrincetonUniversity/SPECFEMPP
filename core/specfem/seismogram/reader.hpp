#pragma once

#include "specfem/enums.hpp"
#include "specfem/setup.hpp"
#include <Kokkos_Core.hpp>
#include <string>

namespace specfem::seismogram {

/**
 * @brief Read one ASCII seismogram component into a host view.
 *
 * The reader copies the filename and retains a shallow copy of the view.
 * The view must have one row per line and at least two columns.
 */
class Reader {
public:
  /**
   * @brief Configure an ASCII component reader.
   * @param filename Path to the component file.
   * @param type File format. Only ASCII is supported.
   * @param samples Host view for the time and value columns.
   */
  Reader(const char *filename, specfem::enums::seismogram_format type,
         Kokkos::View<type_real **, Kokkos::LayoutRight,
                      Kokkos::DefaultHostExecutionSpace>
             samples)
      : Reader(std::string(filename), type, samples) {}

  /**
   * @brief Configure an ASCII component reader.
   * @param filename Path to the component file.
   * @param type File format. Only ASCII is supported.
   * @param samples Host view for the time and value columns.
   */
  Reader(const std::string &filename, specfem::enums::seismogram_format type,
         Kokkos::View<type_real **, Kokkos::LayoutRight,
                      Kokkos::DefaultHostExecutionSpace>
             samples)
      : filename_(filename), type_(type), samples_(samples) {}

  /**
   * @brief Fill columns zero and one with the time and value from each row.
   * @throws std::runtime_error If the format is unsupported, the file cannot
   * be opened, the row count differs, or a row has no parseable pair.
   * Rows parsed before an error can remain in the view.
   */
  void read();

private:
  std::string filename_;
  specfem::enums::seismogram_format type_;
  Kokkos::View<type_real **, Kokkos::LayoutRight,
               Kokkos::DefaultHostExecutionSpace>
      samples_;
};

} // namespace specfem::seismogram
