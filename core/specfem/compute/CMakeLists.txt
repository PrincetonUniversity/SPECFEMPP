# Sized for many-core build machines; fewer on macOS, where builds run on
# laptops with a handful of cores.
if(APPLE)
  set(default_kernel_shards 4)
else()
  set(default_kernel_shards 16)
endif()
set(SPECFEM_KERNEL_SHARDS ${default_kernel_shards} CACHE STRING
    "Number of source files each large kernel is split over")

# Build-time tool that writes the kernel instantiations; kept out of bin/.
add_executable(compute_kernel_instantiations kernel_instantiations.cpp)
target_link_libraries(compute_kernel_instantiations
    PRIVATE specfem::element boost)
set_target_properties(compute_kernel_instantiations PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_library(specfem_compute)
add_library(specfem::compute ALIAS specfem_compute)

set_target_properties(specfem_compute PROPERTIES UNITY_BUILD ON)

# Kernels are listed in kernel_instantiations.cpp.
foreach(kernel compute_stiffness_interaction compute_mass_matrix)
  specfem_add_instantiation_shards(specfem_compute ${kernel}
      GENERATOR compute_kernel_instantiations
      SHARDS ${SPECFEM_KERNEL_SHARDS})
endforeach()
foreach(kernel compute_coupling compute_source_interaction divide_mass_matrix
               invert_mass compute_seismograms compute_derivatives)
  specfem_add_instantiation_shards(specfem_compute ${kernel}
      GENERATOR compute_kernel_instantiations
      SHARDS 1)
endforeach()

target_link_libraries(specfem_compute
    Kokkos::kokkos
    specfem::assembly
)
