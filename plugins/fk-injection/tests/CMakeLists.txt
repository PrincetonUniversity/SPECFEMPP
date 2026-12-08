# Tests of the FK plugin: the static library directly, and the module loaded
# with dlopen as SPECFEM++ loads it. Added from tests/unit-tests/CMakeLists.txt.

specfem_add_test(injection_math_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              register_array_tests.cpp
              cubic_bspline_tests.cpp
              fft_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

# fk_injection_module_tests embeds the module path, so with an external test
# directory the module has to live there too (see specfem_add_test).
if(SPECFEM_TEST_DATA_MODE STREQUAL "INSTALL")
  set_target_properties(fk_injection PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${SPECFEM_TEST_OUTPUT_DIR}")
endif()

specfem_add_test(injection_types_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              layered_model_tests.cpp
              time_window_tests.cpp
              incident_wave_tests.cpp
              field_sampler_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_operators_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              layer_operators_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_halfspace_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              halfspace_solve_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_field_recovery_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              field_recovery_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_field_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              field_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_response_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              plane_wave_response_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_series_table_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              series_table_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_layer_stack_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              layer_stack_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

specfem_add_test(injection_depth_series_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              depth_series_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
)

# The example configuration is read at run time, so it is copied into the test
# directory: CI runs ctest on a compute node that cannot see the source tree.
# configure_file() copies it again whenever the example changes.
set(FK_INJECTION_EXAMPLE_CONFIG
  "${SPECFEM_TEST_OUTPUT_DIR}/fk-injection/fk.yaml")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/../fk.yaml"
  "${FK_INJECTION_EXAMPLE_CONFIG}" COPYONLY)

specfem_add_test(fk_injection_plugin_config_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              plugin_config_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
  DEFINITIONS "FK_INJECTION_EXAMPLE_CONFIG=\"${FK_INJECTION_EXAMPLE_CONFIG}\""
)

specfem_add_test(fk_injection_plugin_tests
  LABELS      fk_injection
  SOURCES     runner.cpp
              plugin_tests.cpp
  LIBRARIES   fk_injection_impl
              gtest
  DEFINITIONS $<$<BOOL:${FK_INJECTION_DOUBLE}>:FK_INJECTION_EXPECT_DOUBLE>
)

# Loads the module only.
specfem_add_test(fk_injection_module_tests
  LABELS      fk_injection
  SOURCES     module_tests.cpp
  LIBRARIES   specfem::plugin_sdk
              gtest_main
              ${CMAKE_DL_LIBS}
  DEFINITIONS "FK_INJECTION_MODULE=\"$<TARGET_FILE:fk_injection>\""
)
add_dependencies(fk_injection_module_tests fk_injection)
