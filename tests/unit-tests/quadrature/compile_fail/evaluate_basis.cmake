# Compile-failure tests for specfem::quadrature::evaluate_basis
# (core/specfem/quadrature/basis.hpp). Each case is an object library left out
# of the default build; its ctest recompiles it with the injection tests'
# compile_fresh.cmake and passes when the compiler prints the expected
# static_assert message. VALID is the control and must compile. Skip them with
# `ctest -LE compile_fail`. Included from tests/unit-tests/CMakeLists.txt.

set(_evaluate_basis_cases
  "VALID@"
  "DEVICE_ONLY@evaluate_basis: node view must be host-accessible"
  "INT_VALUE@evaluate_basis: node value type must be float or double"
)

foreach(_case IN LISTS _evaluate_basis_cases)
  string(REPLACE "@" ";" _case "${_case}")
  list(GET _case 0 _name)
  list(GET _case 1 _message)
  string(TOLOWER "quadrature_basis_compile_fail_${_name}" _target)

  add_library(${_target} OBJECT EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_LIST_DIR}/evaluate_basis_failures.cpp)
  target_compile_definitions(${_target} PRIVATE CASE_${_name})
  set_target_properties(${_target} PROPERTIES UNITY_BUILD OFF)
  target_link_libraries(${_target} PRIVATE
    specfem::quadrature
    Kokkos::kokkos
  )

  add_test(NAME ${_target}
    COMMAND ${CMAKE_COMMAND} -DBINARY_DIR=${CMAKE_BINARY_DIR}
            -DTARGET=${_target} "-DOBJECTS=$<TARGET_OBJECTS:${_target}>"
            -DCONFIG=$<CONFIG>
            -P ${CMAKE_CURRENT_LIST_DIR}/../../injection/method/compile_fresh.cmake)
  set_tests_properties(${_target} PROPERTIES
    LABELS "quadrature;compile_fail"
    RESOURCE_LOCK quadrature_compile_fail
    TIMEOUT 600
  )
  if(_message)
    set_tests_properties(${_target} PROPERTIES
      PASS_REGULAR_EXPRESSION "${_message}")
  endif()
endforeach()
