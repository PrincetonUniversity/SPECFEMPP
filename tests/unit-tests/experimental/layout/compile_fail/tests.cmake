set(_layout_compile_source
    "${CMAKE_CURRENT_LIST_DIR}/invalid_layout.cpp")
add_library(layout_compile_control OBJECT EXCLUDE_FROM_ALL "${_layout_compile_source}")
target_link_libraries(layout_compile_control PRIVATE Kokkos::kokkos)

# This source order matches LAYOUT_COMPILE_CASE in invalid_layout.cpp.
set(_layout_diagnostics
    "topology"
    "nonnegative"
    "nonnegative"
    "overflow"
    "overflow"
    "overflow"
    "constant coordinate"
    "coordinate rank"
    "overflow"
    "nonnull backing"
    "overflow"
    "constant coordinate"
    "constant coordinate"
    "overflow"
    "overflow"
    "overflow"

    "layout broadcast"
    "uniqueness not certified"
    "uniqueness not certified"
    "uniqueness not certified"
    "uniqueness not certified"
    "layout broadcast"
    "read-only|modifiable lvalue|cannot assign"
    "ordinary element references"
    "layout permutation must list every child once"
    "layout permutation must list every child once"
    "layout permutation must list every child once"
    "layout transform path out of range"
    "layout permutation requires a tuple"
    "layout group interval out of range or empty"
    "layout group interval out of range or empty"
    "layout group interval out of range or empty"
    "layout ungroup cannot select root"
    "layout ungroup requires a tuple child"
    "layout transform path must select tuple children"
    "constant coordinate"
    "read-only|modifiable lvalue|cannot assign"
    "one selector per top-level mode"
    "tuple selector must match a nested mode"
    "tuple selector must match a nested mode"
    "selector must be an index, all, range or tuple"
    "subview index out of range"
    "range out of order or out of range"
    "not aligned to nested mode blocks"
    "read-only|modifiable lvalue|cannot assign"
    "range bounds must be integers"
    "range out of order or out of range"
    "range out of order or out of range"
    "range bounds must be integers"
    "selector must be an index, all, range or tuple"
    "range out of order or out of range"
    "range out of order or out of range"
    "tile size must be positive"
    "one selector per top-level mode"
    "tile selector must be a size"
    "tuple selector must match"
    "must divide the fastest leaf"
    "tile requires a leaf"
    "tile selector must be a size"
    "read-only|modifiable lvalue|cannot assign"
    "overflow"
    "tuple selector must match"
    "tile selector must be a size"
    "constant coordinate outside logical bounds"
    "constant coordinate outside logical bounds"
    "read-only|modifiable lvalue|cannot assign"
    "uniqueness not certified"
    "logical bound exceeds envelope"
    "coordinate rank"
    "nonnegative"
    "constant coordinate outside logical bounds"
    "constant coordinate outside logical bounds"
    "constant coordinate outside logical bounds"
    "overflow"
    "overflow"
    "constraints not satisfied|no instance of constructor|no matching"
    "logical bound exceeds envelope"
    "subview index out of range"
    "range out of order or out of range"
    "constraints not satisfied|no instance of constructor|no matching"
    "constraints not satisfied|no instance of constructor|no matching"
    "constraints not satisfied|no instance of constructor|no matching"
    "constant coordinate outside logical bounds")
# Physical operations reject const destinations, conversions, transforms,
# raw-pointer storage, non-trivially copyable copies, unequal logical ranks and
# unequal constant logical extents.
# Each case must fail overload resolution on the operation it targets, so a
# broken setup line cannot pass. GCC and Clang report "no matching function
# for call to"; NVCC reports "no instance of function template".
foreach(_physical_operation IN ITEMS
    fill deep_copy deep_copy create_mirror_view fill deep_copy deep_copy
    create_mirror_view fill deep_copy deep_copy deep_copy create_mirror_view
    create_mirror_view fill deep_copy deep_copy deep_copy deep_copy)
  list(APPEND _layout_diagnostics
    "(no matching function for call to|no instance of function template)[^(]*${_physical_operation}")
endforeach()
foreach(_mode IN ITEMS debug release)
  set(_case 0)
  foreach(_diagnostic IN LISTS _layout_diagnostics)
    math(EXPR _case "${_case} + 1")
    set(_target "layout_invalid_${_mode}_${_case}")
    add_library(${_target} OBJECT EXCLUDE_FROM_ALL "${_layout_compile_source}")
    target_link_libraries(${_target} PRIVATE Kokkos::kokkos)
    target_compile_definitions(${_target} PRIVATE
      LAYOUT_COMPILE_CASE=${_case}
      LAYOUT_COMPILE_DEBUG=$<STREQUAL:${_mode},debug>)
    set_target_properties(${_target} PROPERTIES UNITY_BUILD OFF)
    add_test(NAME HierarchicalLayoutCompile.${_mode}_${_case}
      COMMAND ${CMAKE_COMMAND}
        "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DTARGET=${_target}"
        "-DEXPECTED=${_diagnostic}"
        -P "${CMAKE_CURRENT_LIST_DIR}/check_failure.cmake")
    # Each test invokes the build tool in the same build directory.
    set_tests_properties(HierarchicalLayoutCompile.${_mode}_${_case}
      PROPERTIES RUN_SERIAL TRUE TIMEOUT 300 LABELS "layout_compile")
  endforeach()
endforeach()
