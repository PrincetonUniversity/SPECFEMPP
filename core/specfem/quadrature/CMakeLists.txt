file(GLOB_RECURSE QUADRATURE_SOURCE_FILES "./*.cpp" "./**/*.cpp")

add_library(specfem_quadrature ${QUADRATURE_SOURCE_FILES})
add_library(specfem::quadrature ALIAS specfem_quadrature)

target_link_libraries(
        specfem_quadrature
        PUBLIC Kokkos::kokkos
)

# Trilinos builds generate quadrature nodes and weights with Intrepid2. Only
# rule.cpp includes it, so it stays out of the public interface.
if(SPECFEM_ENABLE_TRILINOS)
    target_link_libraries(specfem_quadrature PRIVATE Intrepid2::all_libs)
endif()
