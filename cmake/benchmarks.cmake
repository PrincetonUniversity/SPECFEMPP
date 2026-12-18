# ==============================================================================
# Benchmark registration for SPECFEM++
#
# A migrated benchmark directory holds only static files and a static
# Snakefile. Its CMakeLists.txt is a single call:
#
#   specfem_add_benchmark()
#
# which
#
#   * copies the directory to
#     ${SPECFEM_BENCHMARKS_BUILD_DIR}/<path relative to the benchmarks root>,
#     skipping build and run artifacts;
#
#   * writes benchmark_config.yaml beside the Snakefile. It is the only
#     generated file and carries everything the workflow needs from the build
#     (bin_dir, source_dir, MPI launcher). Snakefiles load it with
#     `configfile:` and pin `workdir: workflow.basedir`;
#
#   * registers a CTest dry run, `benchmark_dry_run.<path with . for />`,
#     labelled `benchmark-dry-run`, when the benchmark has a Snakefile and
#     `uv` is available. It runs Snakemake from the project's `examples`
#     dependency group, the environment users install to run the benchmarks,
#     and from CMAKE_BINARY_DIR, so it also checks that the workflow does not
#     depend on the caller's working directory.
#
# The benchmarks root is the directory this file is included from, unless
# SPECFEM_BENCHMARKS_SOURCE_DIR is already set.
# ==============================================================================

if(NOT DEFINED SPECFEM_BENCHMARKS_SOURCE_DIR)
    set(SPECFEM_BENCHMARKS_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

set(_specfem_benchmark_config_template
    "${CMAKE_CURRENT_LIST_DIR}/benchmark_config.yaml.in")

find_program(SPECFEM_UV_EXECUTABLE uv)

function(specfem_add_benchmark)
    file(RELATIVE_PATH relative_dir
        "${SPECFEM_BENCHMARKS_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    set(destination "${SPECFEM_BENCHMARKS_BUILD_DIR}/${relative_dir}")

    file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/"
        DESTINATION "${destination}"
        PATTERN "CMakeLists.txt" EXCLUDE
        PATTERN "CMakeFiles" EXCLUDE
        PATTERN ".gitignore" EXCLUDE
        PATTERN "OUTPUT_FILES" EXCLUDE
        PATTERN ".snakemake" EXCLUDE
        PATTERN "__pycache__" EXCLUDE
        PATTERN "*.pyc" EXCLUDE
        PATTERN "*.rst" EXCLUDE
        PATTERN "benchmark_config.yaml" EXCLUDE)

    # Re-run the copy when a static file is added, removed or edited.
    file(GLOB_RECURSE static_files CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/*")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${static_files})

    if(SPECFEM_ENABLE_MPI)
        set(benchmark_mpi_enabled "true")
    else()
        set(benchmark_mpi_enabled "false")
    endif()
    configure_file("${_specfem_benchmark_config_template}"
        "${destination}/benchmark_config.yaml" @ONLY)

    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Snakefile")
        return()
    endif()

    if(NOT SPECFEM_UV_EXECUTABLE)
        get_property(warned GLOBAL PROPERTY _specfem_benchmark_uv_warned)
        if(NOT warned)
            message(STATUS
                "uv not found: benchmark Snakefile dry-run tests are skipped")
            set_property(GLOBAL PROPERTY _specfem_benchmark_uv_warned TRUE)
        endif()
        return()
    endif()

    string(REPLACE "/" "." test_suffix "${relative_dir}")
    add_test(
        NAME "benchmark_dry_run.${test_suffix}"
        COMMAND "${SPECFEM_UV_EXECUTABLE}" run
            --project "${CMAKE_SOURCE_DIR}" --group examples
            snakemake -n -s "${destination}/Snakefile"
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
    set_tests_properties("benchmark_dry_run.${test_suffix}"
        PROPERTIES LABELS "benchmark-dry-run")
endfunction()
