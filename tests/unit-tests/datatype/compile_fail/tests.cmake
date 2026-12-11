set(_domain_compile_source
    "${CMAKE_CURRENT_LIST_DIR}/invalid_domain_layout.cpp")
add_library(domain_compile_control OBJECT EXCLUDE_FROM_ALL "${_domain_compile_source}")
target_link_libraries(domain_compile_control PRIVATE Kokkos::kokkos)

# This order matches DOMAIN_COMPILE_CASE in invalid_domain_layout.cpp.
set(_domain_diagnostics
    "constraints not satisfied|no instance of constructor|no matching"
    "static extent mismatch"
    "constraints not satisfied|no instance of constructor|no matching"
    "overflow"
    "nonnegative"
    "tile size must be positive"
    "positive rank")
# Physical operations fail overload resolution on invalid view types. The
# checkpoint helpers report their failed view requirements explicitly.
set(_no_match "(no matching function for call to|no instance of function template)[^(]*")
list(APPEND _domain_diagnostics
    "${_no_match}fill"
    "${_no_match}deep_copy"
    "host_mirror_type"
    "host_mirror_type"
    "constraints not satisfied|no instance of constructor|no matching"
    "${_no_match}deep_copy"
    "constraints not satisfied|no instance of constructor|no matching"
    "${_no_match}deep_copy"
    "${_no_match}require_same_layout"
    "at_offset"
    "pass the host mirror of the physical root"
    "pass the host mirror of the physical root"
    "read_layout_view requires mutable elements")
if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
  list(APPEND _domain_diagnostics "pass the host mirror of the physical root")
endif()
foreach(_mode IN ITEMS debug release)
  set(_case 0)
  foreach(_diagnostic IN LISTS _domain_diagnostics)
    math(EXPR _case "${_case} + 1")
    set(_target "domain_invalid_${_mode}_${_case}")
    add_library(${_target} OBJECT EXCLUDE_FROM_ALL "${_domain_compile_source}")
    target_link_libraries(${_target} PRIVATE Kokkos::kokkos)
    target_compile_definitions(${_target} PRIVATE
      DOMAIN_COMPILE_CASE=${_case}
      DOMAIN_COMPILE_DEBUG=$<STREQUAL:${_mode},debug>)
    set_target_properties(${_target} PROPERTIES UNITY_BUILD OFF)
    add_test(NAME DomainLayoutCompile.${_mode}_${_case}
      COMMAND ${CMAKE_COMMAND}
        "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DTARGET=${_target}"
        "-DCONTROL=domain_compile_control"
        "-DEXPECTED=${_diagnostic}"
        -P "${CMAKE_CURRENT_LIST_DIR}/../../experimental/layout/compile_fail/check_failure.cmake")
    # Each test invokes the build tool in the same build directory.
    set_tests_properties(DomainLayoutCompile.${_mode}_${_case}
      PROPERTIES RUN_SERIAL TRUE TIMEOUT 300 LABELS "layout_compile")
  endforeach()
endforeach()
