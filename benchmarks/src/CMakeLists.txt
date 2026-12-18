cmake_minimum_required(VERSION 3.17.5)

if (NOT DEFINED SPECFEM_BENCHMARKS_BUILD_DIR)
    message(STATUS "SPECFEM_BENCHMARKS_BUILD_DIR is not defined, using default: ${CMAKE_CURRENT_SOURCE_DIR}/../build")
    set(SPECFEM_BENCHMARKS_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../build)
endif()

# Benchmark dry-run tests live under this directory's binary dir, apart from
# the unit tests in <build>/tests.
enable_testing()
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/benchmarks.cmake")

# Add the benchmarks build dir to the clean target
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES
    ${SPECFEM_BENCHMARKS_BUILD_DIR}
)

# 2D
add_subdirectory(dim2/anisotropic-crystal)
add_subdirectory(dim2/homogeneous-medium-flat-topography)
add_subdirectory(dim2/homogeneous-medium-flat-topography-attenuation)
add_subdirectory(dim2/homogeneous-medium-flat-topography-reference-frequency)
add_subdirectory(dim2/fluid-solid-interface)
add_subdirectory(dim2/fluid-solid-bathymetry)
add_subdirectory(dim2/fluid-solid-bathymetry-kernel)
add_subdirectory(dim2/solid-solid-interface)
add_subdirectory(dim2/Tromp_2005)
add_subdirectory(dim2/poroelastic-semi-infinite)
add_subdirectory(dim2/homogeneous-cosserat)
add_subdirectory(dim2/marmousi)

# 3D
add_subdirectory(dim3/homogeneous_viscoelastic_kernel)
add_subdirectory(dim3/homogeneous_halfspace)
add_subdirectory(dim3/homogeneous_halfspace_cosserat)
add_subdirectory(dim3/homogeneous_acoustic_kernel)
add_subdirectory(dim3/homogeneous_elastic_kernel)
add_subdirectory(dim3/homogeneous_anisotropic_kernel)
add_subdirectory(dim3/acoustic_elastic_force)
add_subdirectory(dim3/acoustic_elastic_force_kernel)
add_subdirectory(dim3/gmsh_halfspace_3d)
add_subdirectory(dim3/mount_st_helens)
add_subdirectory(dim3/fk_injection_two_layer)
add_subdirectory(dim3/fk_injection_ocean)
# add_subdirectory(dim3/acoustic_elastic_interface)

# 3D global
add_subdirectory(dim3_globe/global_small_mesh)
add_subdirectory(dim3_globe/basic_spherical_earth_chunk_isotropic_prem)
