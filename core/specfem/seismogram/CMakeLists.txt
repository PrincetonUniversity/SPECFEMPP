add_library(specfem_seismogram reader.cpp channel_generator.cpp)
add_library(specfem::seismogram ALIAS specfem_seismogram)

target_include_directories(specfem_seismogram
    PUBLIC
        ${CMAKE_SOURCE_DIR}/core
        ${CMAKE_BINARY_DIR}/include
)
target_link_libraries(specfem_seismogram
    PUBLIC
        Kokkos::kokkos
        specfem::enums
        specfem::datetime
        specfem::logger
        specfem::mpi
)
