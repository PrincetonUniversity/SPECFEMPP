#pragma once

#include "specfem/datatype/domain_layout.hpp"
#include "specfem/experimental/layout/kokkos.hpp"
#include "specfem/experimental/layout/physical.hpp"
#include <Kokkos_Core.hpp>
#include <cstddef>

namespace specfem::datatype {

/**
 * @brief Element-first field over spectral elements.
 *
 * An alias of the shared hierarchical view over a domain layout, not a
 * separate class. The first extent counts elements. On CPU builds the layout
 * is LayoutLeft, so the element axis has stride 1 and SIMD vectors can start
 * at any element. CUDA and HIP builds tile the element axis by
 * domain_tile_size (32 or 64); host mirrors in those builds keep the tiling.
 *
 * Construct with a label and one extent per axis, or with a label and the
 * layout of an existing field. Physical copies, fills and mirrors use
 * specfem::experimental::layout::deep_copy, fill and create_mirror_view.
 * Raw-offset access uses offset(), at_offset() and require_same_layout().
 *
 * @code
 * namespace hl = specfem::experimental::layout;
 * using V = specfem::datatype::DomainView<float, 3, Kokkos::HostSpace>;
 * V field("field", 7, 3, 2);
 * auto host = hl::create_mirror_view(field);
 * host(6, 1, 0) = 4.0f;
 * hl::deep_copy(field, host);
 * V snapshot("snapshot", field.layout());
 * hl::deep_copy(snapshot, field);
 * const std::size_t offset = field.offset(6, 1, 0);
 * hl::require_same_layout(field, snapshot);
 * snapshot.at_offset(offset) = 5.0f;
 * @endcode
 *
 * Equal ranks give one type whatever the spatial dimension: the 2D vector and
 * the 3D scalar containers are the same type.
 *
 * @tparam T Stored element type.
 * @tparam Rank Number of logical axes, at least one.
 * @tparam MemorySpace Memory space owning the allocation.
 */
template <typename T, std::size_t Rank, typename MemorySpace>
using DomainView = specfem::experimental::layout::ManagedView<
    T, DomainLayout<Kokkos::dextents<std::size_t, Rank>>, MemorySpace>;

} // namespace specfem::datatype
