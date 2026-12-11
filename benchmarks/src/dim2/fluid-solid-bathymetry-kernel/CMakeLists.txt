CMAKE_MINIMUM_REQUIRED(VERSION 3.17.5)

get_filename_component(CURRENT_DIR_NAME "${CMAKE_CURRENT_SOURCE_DIR}" NAME)

if (NOT DEFINED SPECFEM_BENCHMARKS_BUILD_DIR)
    set(SPECFEM_BENCHMARKS_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../build)
endif()

set(CURRENT_BENCHMARK_BUILD_DIR "${SPECFEM_BENCHMARKS_BUILD_DIR}/dim2/${CURRENT_DIR_NAME}")

# Time stepping shared by the forward and the combined run.
set(TIME_STEP 1.0e-3)
set(NUMBER_OF_STEPS 4600)

configure_file(CMakeFiles/Par_File.in ${CURRENT_BENCHMARK_BUILD_DIR}/Par_File)
configure_file(CMakeFiles/forward_config.yaml.in ${CURRENT_BENCHMARK_BUILD_DIR}/forward_config.yaml)
configure_file(CMakeFiles/adjoint_config.yaml.in ${CURRENT_BENCHMARK_BUILD_DIR}/adjoint_config.yaml)
configure_file(CMakeFiles/adjoint_source.yaml.in ${CURRENT_BENCHMARK_BUILD_DIR}/adjoint_source.yaml)
configure_file(CMakeFiles/Snakefile.in ${CURRENT_BENCHMARK_BUILD_DIR}/Snakefile)

# Defines TOTAL_SOURCES and SOURCE_ENTRIES for line_source.yaml.in.
include(${CMAKE_CURRENT_SOURCE_DIR}/CMakeFiles/create_sources.cmake)

configure_file(
  CMakeFiles/line_source.yaml.in
  ${CURRENT_BENCHMARK_BUILD_DIR}/line_source.yaml
  @ONLY
)

file(
  COPY
    ${CMAKE_CURRENT_SOURCE_DIR}/README.md
    ${CMAKE_CURRENT_SOURCE_DIR}/topography.dat
    ${CMAKE_CURRENT_SOURCE_DIR}/compute_adjoint_sources.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_adjoint_source.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_reconstruction.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_kernels.py
    ${CMAKE_CURRENT_SOURCE_DIR}/interface_table.py
  DESTINATION ${CURRENT_BENCHMARK_BUILD_DIR}
)
