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
# raw-pointer storage, non-trivially copyable copies and unequal logical ranks.
# Each case must fail overload resolution on the operation it targets, so a
# broken setup line cannot pass. GCC and Clang report "no matching function
# for call to"; NVCC reports "no instance of function template".
foreach(_physical_operation IN ITEMS
    fill deep_copy deep_copy create_mirror_view fill deep_copy deep_copy
    create_mirror_view fill deep_copy deep_copy deep_copy create_mirror_view
    create_mirror_view fill deep_copy deep_copy deep_copy)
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

function(specfem_add_layout_compile_case name source definition diagnostic)
  cmake_parse_arguments(ARG "" "CONTROL" "LIBRARIES" ${ARGN})
  set(target "layout_invalid_${name}")
  add_library(${target} OBJECT EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${source}")
  target_link_libraries(${target} PRIVATE Kokkos::kokkos ${ARG_LIBRARIES})
  target_compile_definitions(${target} PRIVATE "${definition}")
  set_target_properties(${target} PROPERTIES UNITY_BUILD OFF)
  if(ARG_CONTROL)
    set(control_arg "-DCONTROL=${ARG_CONTROL}")
  endif()
  add_test(NAME HierarchicalLayoutCompile.${name}
    COMMAND ${CMAKE_COMMAND}
      "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DTARGET=${target}"
      "-DEXPECTED=${diagnostic}"
      ${control_arg}
      -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/check_failure.cmake")
  set_tests_properties(HierarchicalLayoutCompile.${name}
    PROPERTIES RUN_SERIAL TRUE TIMEOUT 300 LABELS "layout_compile")
endfunction()

add_library(layout_interval_compile_control OBJECT EXCLUDE_FROM_ALL
  "${CMAKE_CURRENT_LIST_DIR}/invalid_intervals.cpp")
target_link_libraries(layout_interval_compile_control PRIVATE Kokkos::kokkos)
set_target_properties(layout_interval_compile_control PROPERTIES UNITY_BUILD OFF)

set(_interval_cases
    "BoundedGroup|reorganization touches a bounded mode"
    "BoundedUngroup|reorganization touches a bounded mode"
    "BoundedNestedPermutation|reorganization touches a bounded mode"
    "OpaqueRoot|root mapping has no interval rule"
    "OpaqueMappingStep|root mapping has no interval rule"
    "Subview|SubviewStep requires PrincetonUniversity/SPECFEMPP#2273"
    "Tile|TileStep requires PrincetonUniversity/SPECFEMPP#2273"
    "RankZero|rank zero cannot encode an empty box"
    "UnknownStep|mapping step has no interval rule")
set(_interval_case 0)
foreach(_entry IN LISTS _interval_cases)
  math(EXPR _interval_case "${_interval_case} + 1")
  string(REPLACE "|" ";" _entry "${_entry}")
  list(GET _entry 0 _name)
  list(GET _entry 1 _diagnostic)
  specfem_add_layout_compile_case(Intervals${_name} invalid_intervals.cpp
    INTERVAL_COMPILE_CASE=${_interval_case} "${_diagnostic}"
    CONTROL layout_interval_compile_control)
endforeach()

add_library(layout_cute_bridge_compile_control OBJECT EXCLUDE_FROM_ALL
  "${CMAKE_CURRENT_LIST_DIR}/invalid_cute.cpp")
target_compile_definitions(layout_cute_bridge_compile_control PRIVATE
  CUTE_COMPILE_CASE=0)
target_link_libraries(layout_cute_bridge_compile_control PRIVATE Kokkos::kokkos)
set_target_properties(layout_cute_bridge_compile_control PROPERTIES UNITY_BUILD OFF)

specfem_add_layout_compile_case(MissingCuteBridge invalid_cute.cpp
  CUTE_COMPILE_CASE=1 "include specfem/experimental/layout/cute.hpp.*SPECFEM_CUTLASS_ROOT"
  CONTROL layout_cute_bridge_compile_control)
specfem_add_layout_compile_case(IncludeCuteWithoutSupport invalid_cute.cpp
  CUTE_COMPILE_CASE=2 "CuTe support requires a CUDA build with SPECFEM_CUTLASS_ROOT"
  CONTROL layout_cute_bridge_compile_control)

if(TARGET specfem::cute)
  add_library(layout_cute_compile_control OBJECT EXCLUDE_FROM_ALL
    "${CMAKE_CURRENT_LIST_DIR}/invalid_cute.cpp")
  target_compile_definitions(layout_cute_compile_control PRIVATE
    CUTE_COMPILE_CASE=6)
  target_link_libraries(layout_cute_compile_control PRIVATE Kokkos::kokkos specfem::cute)
  set_target_properties(layout_cute_compile_control PROPERTIES UNITY_BUILD OFF)

  specfem_add_layout_compile_case(CuteRankZero invalid_cute.cpp
    CUTE_COMPILE_CASE=3 "layout to_cute: rank zero is unsupported"
    CONTROL layout_cute_compile_control LIBRARIES specfem::cute)
  specfem_add_layout_compile_case(CuteEmptyTupleMode invalid_cute.cpp
    CUTE_COMPILE_CASE=4 "layout to_cute: empty tuple mode is unsupported"
    CONTROL layout_cute_compile_control LIBRARIES specfem::cute)
  specfem_add_layout_compile_case(CuteLeafOverflow invalid_cute.cpp
    CUTE_COMPILE_CASE=5 "layout to_cute: static shape leaf exceeds int range"
    CONTROL layout_cute_compile_control LIBRARIES specfem::cute)
endif()
