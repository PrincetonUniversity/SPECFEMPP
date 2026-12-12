CMAKE_MINIMUM_REQUIRED(VERSION 3.17.5)

get_filename_component(CURRENT_DIR_NAME "${CMAKE_CURRENT_SOURCE_DIR}" NAME)

if (NOT DEFINED SPECFEM_BENCHMARKS_BUILD_DIR)
  set(SPECFEM_BENCHMARKS_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../build)
endif()

set(CURRENT_BENCHMARK_BUILD_DIR
    "${SPECFEM_BENCHMARKS_BUILD_DIR}/dim3/${CURRENT_DIR_NAME}")

file(
  COPY
    ${CMAKE_CURRENT_SOURCE_DIR}/README.md
    ${CMAKE_CURRENT_SOURCE_DIR}/DATA
    ${CMAKE_CURRENT_SOURCE_DIR}/source.yaml
    ${CMAKE_CURRENT_SOURCE_DIR}/compute_adjoint_sources.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_adjoint_source.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_kernels.py
    ${CMAKE_CURRENT_SOURCE_DIR}/plot_reconstruction.py
    ${CMAKE_CURRENT_SOURCE_DIR}/interface_table.py
  DESTINATION ${CURRENT_BENCHMARK_BUILD_DIR}
)

configure_file(CMakeFiles/forward_config.yaml.in
               ${CURRENT_BENCHMARK_BUILD_DIR}/forward_config.yaml @ONLY)
configure_file(CMakeFiles/adjoint_config.yaml.in
               ${CURRENT_BENCHMARK_BUILD_DIR}/adjoint_config.yaml @ONLY)
configure_file(CMakeFiles/adjoint_source.yaml.in
               ${CURRENT_BENCHMARK_BUILD_DIR}/adjoint_source.yaml @ONLY)
configure_file(CMakeFiles/Snakefile.in ${CURRENT_BENCHMARK_BUILD_DIR}/Snakefile
               @ONLY)

file(MAKE_DIRECTORY ${CURRENT_BENCHMARK_BUILD_DIR}/OUTPUT_FILES/DATABASES)
file(MAKE_DIRECTORY ${CURRENT_BENCHMARK_BUILD_DIR}/OUTPUT_FILES/results)
