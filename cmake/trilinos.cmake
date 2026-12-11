
if(SPECFEM_ENABLE_TRILINOS)

    message(STATUS "Trilinos support is enabled. Proceeding with Trilinos configuration.")

    list(APPEND CMAKE_MESSAGE_INDENT "  Trilinos: ")

    # Trilinos must be built against the SAME Kokkos as SPECFEM++. The TROMP
    # `trilinos/<variant>` modulefiles export Trilinos_ROOT and Kokkos_ROOT pointing
    # at one install; loading the module makes cmake/kokkos.cmake find_package that
    # Kokkos instead of FetchContent-ing a second copy. No FetchContent here -- the
    # install must be provided (cf. cmake/metis.cmake).
    if(NOT Trilinos_ROOT AND NOT DEFINED ENV{Trilinos_ROOT})
        message(FATAL_ERROR
            "Trilinos_ROOT must be set when SPECFEM_ENABLE_TRILINOS is ON.\n"
            "  Load a TROMP module (e.g. `module load trilinos/17.1.1-cpu-native-nompi`)\n"
            "  or pass -DTrilinos_ROOT=<install-prefix> to cmake.")
    endif()

    # cmake/kokkos.cmake runs before this file and only reuses an existing Kokkos
    # when Kokkos_ROOT is set; otherwise it FetchContent's its own copy. That
    # would silently give SPECFEM++ a different Kokkos than the one Trilinos was
    # built against, which fails to compile or link (see docs/sections/getting_started/trilinos.rst).
    if(NOT Kokkos_ROOT AND NOT DEFINED ENV{Kokkos_ROOT})
        message(FATAL_ERROR
            "Kokkos_ROOT must be set when SPECFEM_ENABLE_TRILINOS is ON.\n"
            "  SPECFEM++ must reuse the SAME Kokkos that Trilinos was built against.\n"
            "  Point Kokkos_ROOT at the Kokkos install from your Trilinos build directory\n"
            "  (e.g. `module load trilinos/16.1.0-cuda-ampere80-mpi`, which exports both\n"
            "  Trilinos_ROOT and Kokkos_ROOT), or pass -DKokkos_ROOT=<path> to cmake.")
    endif()

    # Intrepid2 generates the GLL nodes and weights in Trilinos builds
    # (core/specfem/quadrature/gll_rule.cpp). It must come from the same
    # installation as the solvers so the link has one Teuchos.
    find_package(Trilinos REQUIRED
        COMPONENTS Tpetra Belos Ifpack2 MueLu Amesos2 Intrepid2
        HINTS
            ${Trilinos_ROOT}
            ENV Trilinos_ROOT)

    # Check that Trilinos was built against the Kokkos SPECFEM++ found. The
    # package configs skip loading their own Kokkos when Kokkos::all_libs
    # already exists, as it does here, so a configure-only child project
    # loads the package in a fresh scope and reports its Kokkos.
    include("${CMAKE_SOURCE_DIR}/cmake/trilinos_kokkos_check/kokkos_core_location.cmake")
    specfem_kokkos_core_location(_specfem_kokkos_library)
    set(_specfem_kokkos_check_dir "${CMAKE_BINARY_DIR}/trilinos_kokkos_check")
    set(_specfem_kokkos_check_file "${_specfem_kokkos_check_dir}/kokkos_core_library.txt")
    file(REMOVE_RECURSE "${_specfem_kokkos_check_dir}")
    set(_specfem_kokkos_check_args
        -S "${CMAKE_SOURCE_DIR}/cmake/trilinos_kokkos_check"
        -B "${_specfem_kokkos_check_dir}"
        -G "${CMAKE_GENERATOR}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DTrilinos_DIR=${Trilinos_DIR}"
        "-DSPECFEM_KOKKOS_LOCATION_FILE=${_specfem_kokkos_check_file}")
    if(CMAKE_MAKE_PROGRAM)
        list(APPEND _specfem_kokkos_check_args
            "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
    endif()
    if(CMAKE_TOOLCHAIN_FILE)
        list(APPEND _specfem_kokkos_check_args
            "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
    endif()
    execute_process(
        COMMAND "${CMAKE_COMMAND}" ${_specfem_kokkos_check_args}
        RESULT_VARIABLE _specfem_kokkos_check_result
        OUTPUT_VARIABLE _specfem_kokkos_check_output
        ERROR_VARIABLE _specfem_kokkos_check_output)
    if(NOT _specfem_kokkos_check_result EQUAL 0
       OR NOT EXISTS "${_specfem_kokkos_check_file}")
        message(FATAL_ERROR
            "Could not determine which Kokkos the Trilinos package at\n"
            "  ${Trilinos_DIR}\n"
            "was built against. The check project reported:\n"
            "${_specfem_kokkos_check_output}")
    endif()
    file(READ "${_specfem_kokkos_check_file}" _specfem_trilinos_kokkos_library)
    if(NOT _specfem_kokkos_library STREQUAL _specfem_trilinos_kokkos_library)
        message(FATAL_ERROR
            "SPECFEM++ and Trilinos use different Kokkos installations.\n"
            "  SPECFEM++ Kokkos core library: ${_specfem_kokkos_library}\n"
            "  Trilinos Kokkos core library:  ${_specfem_trilinos_kokkos_library}\n"
            "  Point Kokkos_ROOT at the Kokkos that Trilinos was built against.")
    endif()

    add_compile_definitions(SPECFEM_ENABLE_TRILINOS)
    set(SPECFEM_GLL_GENERATOR "Intrepid2")

    # Trilinos dylibs carry "@rpath/..." install names. On macOS, dyld ignores
    # LD_LIBRARY_PATH (all the TROMP modulefiles set) and SIP strips DYLD_*
    # under make/cmake; unlike ELF platforms, CMake also does not add imported
    # libraries' directories to the build rpath automatically. Embed the
    # Trilinos library directory so binaries run without environment setup.
    # Trilinos_DIR is <prefix>/<libdir>/cmake/Trilinos, so <libdir> is two
    # levels up.
    if(APPLE)
        get_filename_component(SPECFEM_TRILINOS_LIBRARY_DIR
            "${Trilinos_DIR}/../.." ABSOLUTE)
        list(APPEND CMAKE_BUILD_RPATH "${SPECFEM_TRILINOS_LIBRARY_DIR}")
        list(APPEND CMAKE_INSTALL_RPATH "${SPECFEM_TRILINOS_LIBRARY_DIR}")
    endif()

    message(STATUS "Found Trilinos ${Trilinos_VERSION}")
    message(STATUS "    DIR : ${Trilinos_DIR}")
    message(STATUS "    PKGS: ${Trilinos_PACKAGE_LIST}")

    list(POP_BACK CMAKE_MESSAGE_INDENT)

else()
    message(STATUS "Trilinos support is disabled. Set SPECFEM_ENABLE_TRILINOS to ON to enable it.")
    set(SPECFEM_GLL_GENERATOR "built-in")
endif()
