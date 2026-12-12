// CUTE_COMPILE_CASE 0 is the control for cases 1 and 2. It builds without
// CuTe, and each of those cases adds exactly one line to it. Case 6 is the
// control for cases 3 to 5: it includes cute.hpp and exports a valid view, and
// each of those cases changes only the mapping.
#if CUTE_COMPILE_CASE >= 2
#include "specfem/experimental/layout/cute.hpp"
#else
#include "specfem/experimental/layout/view.hpp"
#endif

#include <cstddef>
#include <limits>

namespace hl = specfem::experimental::layout;

int main() {
  int value = 0;
#if CUTE_COMPILE_CASE == 3
  const auto mapping = hl::make_layout(hl::make_tuple(), hl::make_tuple());
#elif CUTE_COMPILE_CASE == 4
  const auto mapping = hl::make_layout(hl::make_tuple(hl::make_tuple()),
                                       hl::make_tuple(hl::make_tuple()));
#elif CUTE_COMPILE_CASE == 5
  constexpr auto wide_extent =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  const auto mapping = hl::make_layout(hl::make_tuple(hl::c<wide_extent>),
                                       hl::make_tuple(hl::c<1>));
#else
  const auto mapping = hl::make_layout(hl::make_tuple(1), hl::make_tuple(1));
#endif
  const auto view = hl::make_view(&value, 1, mapping);
#if CUTE_COMPILE_CASE == 1 || CUTE_COMPILE_CASE >= 3
  (void)view.to_cute();
#else
  (void)view;
#endif
}
