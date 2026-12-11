# Configure-only project run by cmake/trilinos.cmake.
#
# The Trilinos package configs load their own Kokkos only when no
# Kokkos::all_libs target exists yet. In the main SPECFEM++ configure that
# target already exists, so the main scope cannot see which Kokkos the package
# was built against. This project loads the same Trilinos package in a fresh
# scope and writes the canonical path of its Kokkos core library to
# SPECFEM_KOKKOS_LOCATION_FILE.
cmake_minimum_required(VERSION 3.17.5)
project(specfem_trilinos_kokkos_check LANGUAGES CXX)

if(NOT Trilinos_DIR OR NOT SPECFEM_KOKKOS_LOCATION_FILE)
  message(FATAL_ERROR
    "Pass -DTrilinos_DIR=<dir> and -DSPECFEM_KOKKOS_LOCATION_FILE=<file>.")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/kokkos_core_location.cmake")

find_package(Trilinos REQUIRED COMPONENTS Intrepid2
  PATHS "${Trilinos_DIR}" NO_DEFAULT_PATH)

specfem_kokkos_core_location(_location)
if(NOT _location)
  message(FATAL_ERROR
    "The Trilinos package at ${Trilinos_DIR} does not import a "
    "Kokkos::kokkoscore library.")
endif()

file(WRITE "${SPECFEM_KOKKOS_LOCATION_FILE}" "${_location}")
