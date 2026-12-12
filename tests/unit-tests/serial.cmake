# Serial (non-MPI) unit test executables.
#
# Each specfem_add_test() both defines the target and registers it with CTest, so a
# test cannot be built and then silently left out of the suite. See
# tests/test_registration.cmake for the full set of options.

specfem_add_test(test_mesh_utilities_mapping_2d
  SOURCES   mesh_utilities/test_mapping_2d.cpp
  LIBRARIES mesh_utilities_mapping
            specfem::utilities
            specfem_environment
            gtest_main
)

specfem_add_test(test_mesh_utilities_mapping_3d
  SOURCES   mesh_utilities/test_mapping_3d.cpp
  LIBRARIES mesh_utilities_mapping
            specfem::utilities
            specfem_environment
            gtest_main
)

specfem_add_test(io_framework_tests
  SOURCES     io/io_framework_tests.cpp
              datatype/domain_view_io_tests.cpp
  LIBRARIES   specfem::io
              ${BOOST_LIBS}
              gtest_main
              Kokkos::kokkos
              specfem_environment
              $<$<BOOL:${SPECFEM_ENABLE_NPZ}>:zlib>
              $<$<BOOL:${SPECFEM_ENABLE_HDF5}>:hdf5>
              $<$<BOOL:${SPECFEM_ENABLE_ADIOS2}>:adios2>
  DEFINITIONS $<$<NOT:$<BOOL:${SPECFEM_ENABLE_NPZ}>>:NO_NPZ>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_HDF5}>>:NO_HDF5>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_ADIOS2}>>:NO_ADIOS2>
)

specfem_add_test(io_sub_block_tests
  SOURCES     io/sub_block_tests.cpp
  LIBRARIES   specfem::io
              ${BOOST_LIBS}
              gtest_main
              Kokkos::kokkos
              specfem_environment
              $<$<BOOL:${SPECFEM_ENABLE_NPZ}>:zlib>
              $<$<BOOL:${SPECFEM_ENABLE_HDF5}>:hdf5>
              $<$<BOOL:${SPECFEM_ENABLE_ADIOS2}>:adios2>
  DEFINITIONS $<$<NOT:$<BOOL:${SPECFEM_ENABLE_NPZ}>>:NO_NPZ>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_HDF5}>>:NO_HDF5>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_ADIOS2}>>:NO_ADIOS2>
)

specfem_add_test(io_sub_cell_connectivity_tests
  SOURCES     io/sub_cell_connectivity_tests.cpp
  LIBRARIES   specfem::io
              ${BOOST_LIBS}
              gtest_main
              Kokkos::kokkos
              specfem_environment
)

specfem_add_test(io_xdmf_tests
  SOURCES     io/xdmf_tests.cpp
  LIBRARIES   specfem::io
              ${BOOST_LIBS}
              gtest_main
              Kokkos::kokkos
              specfem_environment
)

specfem_add_test(io_mesh_dim3_globe_tests
  LABELS unit io mesh globe
  SOURCES   io/mesh/dim3_globe/read_mesh.cpp
            io/mesh/dim3_globe/globe_codes.cpp
            io/mesh/dim3_globe/runner.cpp
  LIBRARIES specfem::io
            specfem::mesh
            specfem_environment
            -lpthread -lm
)

# Asserts on MPI-less abort behaviour, so it is meaningless in an MPI build.
if(NOT SPECFEM_ENABLE_MPI)
  specfem_add_test(abort_tests
    SOURCES   program/abort_tests.cpp
    LIBRARIES specfem::program
              gtest_main
              Kokkos::kokkos
  )
endif()

specfem_add_test(serial_mpi_tests
  SOURCES   mpi/serial_mpi_tests.cpp
  LIBRARIES specfem::program
            specfem::mpi
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(is_close_tests
  SOURCES   utilities/is_close_tests.cpp
  LIBRARIES specfem::utilities
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(elasticity_tensor_tests
  SOURCES   medium/dim3/elastic/anisotropic/elasticity_tensor_tests.cpp
            medium/dim3/elastic/anisotropic/runner.cpp
  LIBRARIES globe_evaluator::globe_evaluator
            specfem_environment
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(logspace_tests
  SOURCES   utilities/logspace_tests.cpp
            utilities/logarithmic_center_tests.cpp
            utilities/band_tests.cpp
  LIBRARIES specfem::utilities
            specfem_environment
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(source_frame_rotation_tests
  SOURCES   source/frame_rotation_tests.cpp
  LIBRARIES specfem::source
            specfem::coordinate_systems
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(enums_tests
  SOURCES   enums/wavefield_tests.cpp
  LIBRARIES specfem::enums
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(units_tests
  SOURCES   units/quantity_tests.cpp
            units/unit_cast_tests.cpp
            units/parse_tests.cpp
            units/globe_constants_tests.cpp
  LIBRARIES specfem::utilities
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(attenuation_tests
  SOURCES   attenuation/runner.cpp
            attenuation/compute_band_tests.cpp
            attenuation/compute_tau_sigma_tests.cpp
            attenuation/maxwell_tests.cpp
            attenuation/compute_tau_eps_tests.cpp
            attenuation/compute_factors_tests.cpp
            attenuation/compute_integration_factors_tests.cpp
            attenuation/formulation_tests.cpp
            attenuation/quality_factor_table_tests.cpp
  LIBRARIES gtest_main
            specfem::attenuation
            Kokkos::kokkos
)

specfem_add_test(optimization_tests
  SOURCES   optimization/runner.cpp
            optimization/neldermead_tests.cpp
            optimization/nelder_mead_fminsearch_tests.cpp
            optimization/steepestdescent_tests.cpp
  LIBRARIES gtest_main
            Kokkos::kokkos
)

specfem_add_test(gll_tests
  SOURCES   gll/gll_tests.cpp
  LIBRARIES gtest_main
            specfem::quadrature
            specfem_environment
            point
            -lpthread -lm
)

specfem_add_test(quadrature_basis_tests
  SOURCES   quadrature/runner.cpp
            quadrature/evaluate_basis_tests.cpp
  LIBRARIES specfem::quadrature
            specfem_environment
            -lpthread -lm
)

specfem_add_test(lagrange_tests
  SOURCES   lagrange/Lagrange_tests.cpp
  LIBRARIES gtest_main
            specfem::quadrature
            specfem_environment
            -lpthread -lm
)

specfem_add_test(jacobian_tests
  SOURCES   jacobian/jacobian_tests.cpp
            jacobian/dim2/shape_functions_tests.cpp
            jacobian/dim2/compute_locations_tests.cpp
            jacobian/dim2/compute_jacobian_tests.cpp
            jacobian/dim3/shape_functions_tests.cpp
            jacobian/dim3/compute_locations_tests.cpp
            jacobian/dim3/compute_jacobian_tests.cpp
  LIBRARIES jacobian
            specfem_environment
            gtest_main
            -lpthread -lm
)

specfem_add_test(enumerations_tests
  NO_UNITY
  SOURCES   enumerations/dim2/mesh_entity.cpp
            enumerations/dim2/connections.cpp
            enumerations/dim3/mesh_entity.cpp
            enumerations/dim3/connections.cpp
            enumerations/runner.cpp
  LIBRARIES specfem::enums
            specfem::quadrature
            shape_functions
            gtest_main
            specfem_environment
            specfem::utilities
            -lpthread -lm
)

specfem_add_test(simd_tests
  SOURCES   datatype/simd_tests.cpp
  LIBRARIES gtest_main
            gmock_main
            Kokkos::kokkos
            -lpthread -lm
)

specfem_add_test(datatype_operators_tests
  SOURCES   datatype/tensor_point_view_operators_tests.cpp
  LIBRARIES gtest_main
            gmock_main
            Kokkos::kokkos
            -lpthread -lm
)

specfem_add_test(domain_view_tests
  SOURCES   datatype/domain_view_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

# Forces checks on for require_same_layout, raw-offset bounds and overflow
# aborts in release builds. Links only Kokkos, so no SPECFEM library holds a
# second copy of the layout functions.
specfem_add_test(domain_view_debug_tests
  SOURCES   datatype/domain_view_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)

include(experimental/layout/compile_fail/tests.cmake)
include(datatype/compile_fail/tests.cmake)

specfem_add_test(hierarchical_layout_tests
  SOURCES   experimental/layout/layout_tests.cpp
  LIBRARIES gtest_main Kokkos::kokkos
)

specfem_add_test(hierarchical_layout_valid_intervals_tests
  SOURCES experimental/layout/valid_intervals_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)
specfem_add_test(hierarchical_layout_valid_intervals_debug_tests
  SOURCES experimental/layout/valid_intervals_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)

# The CuTe bridge exists only in CUDA builds configured with
# SPECFEM_CUTLASS_ROOT. No CI job sets it, so these run manually.
if(TARGET specfem::cute)
  specfem_add_test(hierarchical_layout_cute_tests
    SOURCES experimental/layout/cute_tests.cpp
    LIBRARIES gtest Kokkos::kokkos specfem::cute
    NO_UNITY
  )
  specfem_add_test(hierarchical_layout_cute_debug_tests
    SOURCES experimental/layout/cute_tests.cpp
    LIBRARIES gtest Kokkos::kokkos specfem::cute
    DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
    NO_UNITY
  )
  specfem_add_test(hierarchical_layout_cute_device_abort
    SOURCES experimental/layout/cute_device_abort.cpp
    LIBRARIES Kokkos::kokkos specfem::cute
    NO_UNITY
    NO_CTEST
  )
  specfem_add_script_test(LayoutCuteDeviceDebug.ModeExtentOverflow
    hierarchical_layout_cute_device_abort
    "${CMAKE_CURRENT_LIST_DIR}/experimental/layout/check_device_failure.cmake"
    120 "mode extent exceeds int range")
endif()

# Keep NDEBUG overrides isolated from all other translation units.
specfem_add_test(hierarchical_layout_diagnostic_tests
  SOURCES   experimental/layout/diagnostic_tests.cpp
  LIBRARIES gtest_main Kokkos::kokkos
  NO_UNITY
)

# Certification checks run only without NDEBUG, which this suite forces.
specfem_add_test(hierarchical_layout_certification_tests
  SOURCES   experimental/layout/certification_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_kokkos_tests
  SOURCES   experimental/layout/kokkos_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_kokkos_diagnostic_tests
  SOURCES   experimental/layout/kokkos_tests.cpp
            experimental/layout/kokkos_diagnostic_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)

specfem_add_test(hierarchical_layout_transform_tests
  SOURCES experimental/layout/transform_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_transform_debug_tests
  SOURCES experimental/layout/transform_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)
specfem_add_test(hierarchical_layout_transform_device_abort
  SOURCES experimental/layout/transform_device_abort.cpp
  LIBRARIES Kokkos::kokkos
  NO_UNITY
  NO_CTEST
)
specfem_add_script_test(TransformDeviceDebug.InvalidCoordinate
  hierarchical_layout_transform_device_abort
  "${CMAKE_CURRENT_LIST_DIR}/experimental/layout/check_device_failure.cmake"
  120 "layout transformed coordinate out of bounds")

specfem_add_test(hierarchical_layout_derived_mapping_tests
  SOURCES experimental/layout/derived_mapping_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_derived_mapping_debug_tests
  SOURCES experimental/layout/derived_mapping_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)

specfem_add_test(hierarchical_layout_subview_tests
  SOURCES experimental/layout/subview_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_subview_debug_tests
  SOURCES experimental/layout/subview_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)
specfem_add_test(hierarchical_layout_subview_device_abort
  SOURCES experimental/layout/subview_device_abort.cpp
  LIBRARIES Kokkos::kokkos
  NO_UNITY
  NO_CTEST
)
specfem_add_script_test(SubviewDeviceDebug.InvalidSelection
  hierarchical_layout_subview_device_abort
  "${CMAKE_CURRENT_LIST_DIR}/experimental/layout/check_device_failure.cmake"
  120 "layout subview coordinate out of bounds")

specfem_add_test(hierarchical_layout_tile_tests
  SOURCES experimental/layout/tile_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_tile_debug_tests
  SOURCES experimental/layout/tile_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)
specfem_add_test(hierarchical_layout_tile_device_abort
  SOURCES experimental/layout/tile_device_abort.cpp
  LIBRARIES Kokkos::kokkos
  NO_UNITY
  NO_CTEST
)
specfem_add_script_test(TileDeviceDebug.InvalidCoordinate
  hierarchical_layout_tile_device_abort
  "${CMAKE_CURRENT_LIST_DIR}/experimental/layout/check_device_failure.cmake"
  120 "layout tile coordinate out of bounds")

specfem_add_test(collapse_failures_tests
  SOURCES   collapse_failures_tests.cpp
  LIBRARIES gtest_main
)

specfem_add_test(fortranio_test
  SOURCES   fortran_io/fortranio_tests.cpp
  LIBRARIES gtest_main
            gmock_main
            specfem::io
            -lpthread -lm
)

specfem_add_test(point_tests
  SOURCES   point/index_tests.cpp
            point/coordinates_tests.cpp
            point/boundary_tests.cpp
            point/jacobian_matrix_tests.cpp
            point/attenuation_tests.cpp
            point/field_derivatives_tests.cpp
            point/source_tests.cpp
            point/stress_tests.cpp
            # Kernels
            # Dim 2
            point/kernels/dim2/acoustic_isotropic.cpp
            point/kernels/dim2/elastic_isotropic.cpp
            point/kernels/dim2/elastic_anisotropic.cpp
            # point/kernels/dim2/poroelastic_isotropic.cpp
            # Dim 3
            point/kernels/dim3/elastic_isotropic.cpp
            point/kernels/dim3/elastic_anisotropic.cpp
            # Properties
            # Dim 2
            point/properties/dim2/elastic_isotropic.cpp
            point/properties/dim2/elastic_anisotropic.cpp
            point/properties/dim2/acoustic_isotropic.cpp
            point/properties/dim2/elastic_isotropic_cosserat.cpp
            point/properties/dim2/electromagnetic_isotropic.cpp
            point/properties/dim2/poroelastic_isotropic.cpp
            # Dim 3
            point/properties/dim3/elastic_isotropic.cpp
            point/properties/dim3/elastic_anisotropic.cpp
            point/properties/dim3/elastic_isotropic_cosserat.cpp
  LIBRARIES point
            specfem_environment
            gtest_main
            gmock_main
)

specfem_add_test(receivers_tests
  SOURCES   receivers/dim2/receiver_tests.cpp
            receivers/dim3/receiver_tests.cpp
  LIBRARIES gtest_main
            specfem::receivers
            specfem_environment
            yaml-cpp
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(mesh_dim2_tests
  SOURCES   mesh/dim2/test_fixture/test_fixture.cpp
            mesh/dim2/materials/materials.cpp
            mesh/dim2/materials/properties.cpp
            mesh/dim2/runner.cpp
            mesh/dim2/adjacency_graph/adjacency_graph.cpp
            mesh/dim2/adjacency_graph/adjacency_graph_regular_mesh.cpp
            mesh/dim2/adjacency_graph/adjacency_graph_irregular_mesh.cpp
  LIBRARIES gtest_main
            specfem::mesh
            specfem_environment
            yaml-cpp
            specfem::io
            specfem::utilities
            -lpthread -lm
)

specfem_add_test(mesh_dim3_tests
  SOURCES   mesh/dim3/mesh.cpp
            mesh/dim3/control_nodes.cpp
            mesh/dim3/materials.cpp
            mesh/dim3/boundaries.cpp
            mesh/dim3/adjacency_graph.cpp
            mesh/dim3/tags.cpp
            mesh/dim3/globe_reader.cpp
            mesh/dim3/globe_checks.cpp
            mesh/dim3/model_aniso.cpp
            mesh/dim3/anisotropic_materials.cpp
            mesh/dim3/test.cpp
  LIBRARIES gtest_main
            specfem::mesh
            specfem_environment
            specfem::io
            specfem::utilities
            -lpthread -lm
)

specfem_add_test(nonconforming_tests
  SOURCES   nonconforming/reparameterizations/compute_intersection_test.cpp
            nonconforming/reparameterizations/set_transfer_functions_test.cpp
            nonconforming/runner.cpp
  LIBRARIES specfem::mesh
            specfem::assembly
            specfem::quadrature
            specfem_environment
            yaml-cpp
            specfem::utilities
            ${BOOST_LIBS}
            -lpthread -lm
            gtest_main
)

# NO_CTEST: built but not run, which is the state this target has always been in --
# it was missing from the old hand-maintained SERIAL_TEST_TARGETS list. It cannot be
# registered as-is: it links assembly/runner.cpp for main(), which also instantiates
# the Assembly3DTest suite whose TEST_P bodies live in assembly/dim3/ and are linked
# only into assembly_tests. That leaves the suite instantiated with no tests, which
# GoogleTest reports as a failing test. Fixing that needs its own runner -- out of
# scope here; drop NO_CTEST once it has one.
specfem_add_test(nonconforming_assembly_tests
  NO_CTEST
  SOURCES   assembly/runner.cpp
            assembly/nonconforming_interfaces/container_init_test.cpp
  LIBRARIES specfem::io
            specfem::mesh
            specfem::assembly
            specfem::quadrature
            specfem_environment
            yaml-cpp
            specfem::utilities
            ${BOOST_LIBS}
            -lpthread -lm
            gtest_main
)

specfem_add_test(assembly_tests
  NO_UNITY
  SOURCES   assembly/test_fixture/test_fixture.cpp
            assembly/runner.cpp
            assembly/kernels/kernels.cpp
            assembly/properties/properties.cpp
            assembly/properties/properties_xdmf.cpp
            assembly/compute_wavefield/compute_wavefield.cpp
            assembly/sources/sources.cpp
            assembly/check_jacobian/dim2/check_jacobian.cpp
            assembly/locate/locate_point.cpp
            assembly/locate/locate_point_on_edge.cpp
            assembly/mesh/utilities.cpp
            assembly/sources/locate_sources.cpp
            assembly/compute_source_array/dim2/compute_source_array_from_vector.cpp
            assembly/compute_source_array/dim2/compute_source_array_from_tensor.cpp
            assembly/compute_source_array/dim3/compute_source_array_from_vector.cpp
            assembly/compute_source_array/dim3/compute_source_array_from_tensor.cpp
            assembly/info/cartesian_tests.cpp
            assembly/info/compute_tests.cpp
            assembly/info/scatter_minmax_tests.cpp
            assembly/element_intersections/edge_types_tests.cpp
            assembly/element_intersections/face_types_tests.cpp
            assembly/dim3/mesh/shape_functions.cpp
            assembly/dim3/mesh/points.cpp
            assembly/dim3/mesh/reference_points.cpp
            assembly/dim3/mesh/spherical_coordinates.cpp
            assembly/dim3/mesh/control_nodes.cpp
            assembly/dim3/globe_source_placement.cpp
            assembly/dim3/globe_receiver_rotation.cpp
            assembly/dim3/jacobian_matrix/jacobian_matrix.cpp
            assembly/dim3/properties/properties.cpp
            assembly/dim3/fields/simulation_field.cpp
            assembly/dim3/element_types/element_context.cpp
            assembly/attenuation/wavefield_checkpoint.cpp
            assembly/dim3_globe/assembly.cpp
            assembly/dim3/attenuation/recompute.cpp
            assembly/dim3/attenuation/cartesian_setup.cpp
            assembly/dim3/attenuation/checkpoint_views.cpp
            assembly/dim3/attenuation/globe_attenuation.cpp
            assembly/dim3/element_intersections/globe_fluid_solid.cpp
  LIBRARIES specfem::mesh
            specfem::assembly
            specfem::quadrature
            specfem_environment
            specfem::io
            yaml-cpp
            specfem::utilities
            specfem::enums
            specfem::element
            shape_functions
            globe_evaluator::test_reference
            ${BOOST_LIBS}
            -lpthread -lm
            gtest_main
            $<$<BOOL:${SPECFEM_ENABLE_NPZ}>:zlib>
            $<$<BOOL:${SPECFEM_ENABLE_HDF5}>:hdf5>
            $<$<BOOL:${SPECFEM_ENABLE_ADIOS2}>:adios2>
  DEFINITIONS $<$<NOT:$<BOOL:${SPECFEM_ENABLE_NPZ}>>:NO_NPZ>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_HDF5}>>:NO_HDF5>
              $<$<NOT:$<BOOL:${SPECFEM_ENABLE_ADIOS2}>>:NO_ADIOS2>
)

specfem_add_test(assembly_receivers_tests
  SOURCES   assembly/receivers/receivers_tests.cpp
            assembly/receivers/dim2/receivers_tests.cpp
            assembly/receivers/dim2/interpolant_tests.cpp
            assembly/receivers/dim3/interpolant_tests.cpp
            assembly/receivers/impl/receiver_iterator_tests.cpp
            assembly/receivers/impl/dim2/seismogram_iterator_tests.cpp
            assembly/receivers/impl/rotate_components_tests.cpp
            assembly/receivers/impl/seismogram_types_tests.cpp
  LIBRARIES specfem::mesh
            specfem::assembly
            specfem::quadrature
            specfem_environment
            yaml-cpp
            specfem::io
            ${BOOST_LIBS}
            gtest
            gtest_main
            -lpthread -lm
)

specfem_add_test(element_types_tests
  SOURCES   assembly/element_types/runner.cpp
            assembly/element_types/dim2/element_types_tests.cpp
            assembly/element_types/dim3/element_types_tests.cpp
            assembly/element_types/dim3/globe_context_tests.cpp
  LIBRARIES specfem::assembly
            specfem::element
            specfem::io
            specfem::mesh
            specfem::quadrature
            specfem_environment
            Kokkos::kokkos
            gtest_main
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(io_tests
  SOURCES   io/sources/test_read_sources_file.cpp
            io/sources/test_read_sources_yaml.cpp
            io/sources/test_read_sources_datetime.cpp
            io/sources/test_source_solutions.cpp
            io/receivers/test_receiver_solutions.cpp
            io/receivers/test_read_stations_file.cpp
            io/receivers/test_read_yaml.cpp
  LIBRARIES specfem::io
            gtest_main
            yaml-cpp
            specfem::enums
            ${BOOST_LIBS}
)

specfem_add_test(timing_tests
  SOURCES   io/sources/timing.cpp
  LIBRARIES specfem::io
            specfem_environment
            specfem::enums
            specfem::datetime
)

specfem_add_test(seismogram_writer_tests
  SOURCES   seismogram/seismogram_writer_tests.cpp
  LIBRARIES specfem::seismogram
            specfem::runtime_configuration
            specfem::program
            gtest
)

specfem_add_test(inside_outside_tests
  SOURCES   algorithms/inside_outside_tests.cpp
  LIBRARIES specfem::algorithms
            point
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(interpolate_function
  SOURCES   algorithms/interpolate_function/dim2/interpolate_function.cpp
            algorithms/interpolate_function/dim3/interpolate_function.cpp
            algorithms/interpolate_function/runner.cpp
  LIBRARIES specfem::quadrature
            specfem_environment
            specfem::algorithms
            specfem::io
            ${BOOST_LIBS}
            point
)

specfem_add_test(locate_point_fixture_2d
  SOURCES   algorithms/dim2/locate_point_fixture.cpp
            algorithms/dim2/locate_point_test.cpp
            algorithms/dim2/locate_point_on_edge_test.cpp
  LIBRARIES mesh_utilities_mapping
            specfem::algorithms
            jacobian
            point
            specfem::utilities
            specfem_environment
            gtest_main
)

specfem_add_test(locate_point_fixture_3d
  SOURCES   algorithms/dim3/locate_point_fixture.cpp
            algorithms/dim3/locate_point_on_face_test.cpp
  LIBRARIES mesh_utilities_mapping
            specfem::algorithms
            jacobian
            point
            specfem::utilities
            specfem_environment
            gtest_main
)

specfem_add_test(gradient_tests
  NO_UNITY
  SOURCES   algorithms/dim2/gradient.cpp
            algorithms/dim3/gradient.cpp
  LIBRARIES specfem::quadrature
            specfem::algorithms
            gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::assembly
            specfem::utilities
            -lpthread -lm
)

specfem_add_test(transfer_tests
  SOURCES   algorithms/dim2/transfer.cpp
            algorithms/dim3/transfer_interpolate.cpp
  LIBRARIES specfem::algorithms
            specfem::enums
            gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::utilities
            -lpthread -lm
)

specfem_add_test(coupling_integral_tests
  SOURCES   algorithms/dim2/coupling_integral/dshape.cpp
            algorithms/dim2/coupling_integral/timesshape.cpp
  LIBRARIES specfem::algorithms
            specfem::element_connections
            specfem::mesh
            assembly
            gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::utilities
            specfem::quadrature
            yaml-cpp
            -lpthread -lm
)

specfem_add_test(policies_tests
  SOURCES   policies/policies.cpp
  LIBRARIES specfem::mesh
            source_class
            specfem::receivers
            specfem_environment
            yaml-cpp
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(chunked_edge_tests
  SOURCES   policies/chunked_edge.cpp
  LIBRARIES gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::assembly
            specfem::enums
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(chunked_face_tests
  SOURCES   policies/chunked_face.cpp
  LIBRARIES gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::enums
            point
            -lpthread -lm
)

specfem_add_test(chunked_face_intersection_tests
  SOURCES   policies/chunked_face_intersection.cpp
  LIBRARIES gtest_main
            Kokkos::kokkos
            specfem_environment
            specfem::enums
            point
            -lpthread -lm
)

specfem_add_test(mass_matrix_tests
  SOURCES   medium/mass_matrix/main.cpp
            medium/mass_matrix/dim2/elastic_isotropic.cpp
            medium/mass_matrix/dim2/elastic_anisotropic.cpp
            medium/mass_matrix/dim2/acoustic.cpp
            medium/mass_matrix/dim2/poroelastic.cpp
            medium/mass_matrix/dim3/elastic_isotropic.cpp
            medium/mass_matrix/dim3/elastic_anisotropic.cpp
            medium/mass_matrix/dim3/elastic_isotropic_cosserat.cpp
            medium/mass_matrix/dim3/acoustic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(constitutive_tensor_tests
  SOURCES   medium/constitutive_tensor/main.cpp
            medium/constitutive_tensor/dim3/elastic_isotropic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(stress_tests
  SOURCES   medium/stress/main.cpp
            medium/stress/dim2/acoustic.cpp
            medium/stress/dim2/elastic_isotropic.cpp
            medium/stress/dim2/elastic_anisotropic.cpp
            medium/stress/dim2/elastic_isotropic_cosserat.cpp
            medium/stress/dim2/poroelastic_isotropic.cpp
            medium/stress/dim3/elastic_isotropic.cpp
            medium/stress/dim3/elastic_anisotropic.cpp
            medium/stress/dim3/elastic_isotropic_cosserat.cpp
            medium/stress/dim3/acoustic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(frechet_derivatives_tests
  SOURCES   medium/frechet_derivatives/main.cpp
            medium/frechet_derivatives/dim2/acoustic.cpp
            medium/frechet_derivatives/dim2/elastic_isotropic.cpp
            medium/frechet_derivatives/dim2/elastic_anisotropic.cpp
            medium/frechet_derivatives/dim3/acoustic.cpp
            medium/frechet_derivatives/dim3/elastic_anisotropic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(compute_derivatives_tests
  SOURCES   compute/derivatives/runner.cpp
            compute/derivatives/derivatives.cpp
  LIBRARIES specfem::compute
            specfem::io
            specfem_environment
            gtest_main
)

specfem_add_test(strain_tests
  SOURCES   medium/strain/main.cpp
            medium/strain/dim2/elastic_isotropic.cpp
            medium/strain/dim3/elastic_isotropic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(medium_attenuation_tests
  SOURCES   medium/attenuation/main.cpp
            medium/attenuation/dim2/elastic_isotropic.cpp
            medium/attenuation/dim3/elastic_isotropic.cpp
  LIBRARIES point
            gtest_main
)

# Provides its own main() via runner.cpp, so it links gtest rather than gtest_main.
specfem_add_test(compute_coupling_tests
  SOURCES   compute_coupling/acoustic_elastic.cpp
            compute_coupling/elastic_acoustic.cpp
            compute_coupling/dim3/acoustic_elastic.cpp
            compute_coupling/dim3/elastic_acoustic.cpp
            compute_coupling/nonconforming/acoustic_elastic.cpp
            compute_coupling/nonconforming/elastic_acoustic.cpp
            compute_coupling/runner.cpp
  LIBRARIES point
            gtest
            specfem_environment
            Kokkos::kokkos
)

specfem_add_test(source_tests
  SOURCES   medium/source/main.cpp
            medium/source/dim2/acoustic.cpp
            medium/source/dim2/elastic_isotropic.cpp
            medium/source/dim2/elastic_anisotropic.cpp
            medium/source/dim2/elastic_isotropic_cosserat.cpp
            medium/source/dim2/poroelastic.cpp
            medium/source/dim3/elastic_isotropic.cpp
            medium/source/dim3/elastic_isotropic_cosserat.cpp
            medium/source/dim3/acoustic.cpp
  LIBRARIES point
            gtest_main
)

specfem_add_test(source_class_tests
  SOURCES   source/source.cpp
            source/base_source_tests.cpp
            source/typed_source_tests.cpp
            source/moment_tensor_resolution_tests.cpp
            source/force_resolution_tests.cpp
  LIBRARIES source_class
            source_time_functions
            specfem_environment
            -lpthread -lm
)

specfem_add_test(external_seismogram_tests
  SOURCES   source_time_function/external_seismogram_tests.cpp
  LIBRARIES specfem::source_time_functions
            gtest
)

specfem_add_test(source_time_function_tests
  SOURCES   source_time_function/source_time_function_tests.cpp
  LIBRARIES source_time_functions
            Kokkos::kokkos
            yaml-cpp
            specfem_environment
            gtest_main
)

specfem_add_test(coordinate_systems_tests
  SOURCES   coordinate_systems/utm_tests.cpp
            coordinate_systems/geocentric_tests.cpp
            coordinate_systems/basis_rotation_tests.cpp
  LIBRARIES specfem::coordinate_systems
            gtest_main
)

specfem_add_test(coordinate_conversion_tests
  SOURCES   assembly/coordinate_conversion/coordinate_conversion_tests.cpp
  LIBRARIES specfem::assembly
            specfem::coordinate_systems
            specfem_environment
)

specfem_add_test(surface_elevation_tests
  SOURCES   algorithms/dim3/surface_elevation_test.cpp
  LIBRARIES specfem::assembly
            specfem::algorithms
            specfem::coordinate_systems
            specfem::mesh
            specfem::mesh_entity
            specfem_environment
            gtest_main
            Kokkos::kokkos
)

specfem_add_test(wavefield_checkpoint_tests
  SOURCES   periodic_tasks/wavefield_checkpoint.cpp
  LIBRARIES specfem::periodic_tasks
            gtest_main
)

specfem_add_test(element_stiffness_tests
  SOURCES   linear_system/element_stiffness_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(stiffness_assembler_tests
  SOURCES linear_system/stiffness_assembler_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
  LABELS    TRILINOS
)

# Sum-factored element stiffness kernel held to a host closed-form reference.
# Without SPECFEM_ENABLE_TENSOROPS only the reference checks and the
# run-time-error check run.
specfem_add_test(stiffness_kernel_tests
  SOURCES linear_system/stiffness_kernel_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

# Stiffness kernels launched on level-0 and level-1 scratch must agree; the
# level-1 path is the fallback when neither kernel fits team shared memory.
specfem_add_test(stiffness_scratch_level_tests
  SOURCES linear_system/stiffness_scratch_level_tests.cpp
  LIBRARIES specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

# Pure TensorOperations + Kokkos: no fixtures, no assembly. Compiles to a
# GTEST_SKIP stub when SPECFEM_ENABLE_TENSOROPS is OFF.
specfem_add_test(tensorops_smoke_tests
  SOURCES linear_system/tensorops_smoke_tests.cpp
  LIBRARIES specfem::linear_system
            specfem_environment
)

specfem_add_test(sparse_matrix_view_mapping_tests
  SOURCES linear_system/sparse_matrix_view/mapping_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(sparse_matrix_view_fe_assembly_tests
  SOURCES linear_system/sparse_matrix_view/fe_assembly_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(sparse_matrix_view_matrix_view_tests
  SOURCES linear_system/sparse_matrix_view/matrix_view_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(vector_view_expression_tests
  SOURCES linear_system/vector_view/expression_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(sparse_matrix_view_field_vector_tests
  SOURCES linear_system/sparse_matrix_view/field_vector_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
)

specfem_add_test(mass_vector_tests
  SOURCES linear_system/mass_vector_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
  LABELS    TRILINOS
)

specfem_add_test(implicit_solver_tests
  SOURCES solver/implicit_solver_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
  LABELS    TRILINOS
)

specfem_add_test(damping_assembler_tests
  SOURCES linear_system/damping_assembler_tests.cpp
  LIBRARIES specfem::linear_system
            specfem::quadrature
            specfem::mesh
            yaml-cpp
            specfem_environment
            specfem::assembly
            specfem::runtime_configuration
            timescheme
            point
            specfem::algorithms
            specfem::solver
            specfem::periodic_tasks
            ${BOOST_LIBS}
            -lpthread -lm
  LABELS    TRILINOS
)

specfem_add_test(seismogram_sampling_tests
  SOURCES   timescheme/seismogram_sampling_tests.cpp
  LIBRARIES specfem::runtime_configuration
            specfem_environment
            gtest_main
)

# Globe oracle setup is serial even when the solver uses a parallel backend.
specfem_add_test(globe_properties_tests
  LABELS unit assembly globe
  SOURCES assembly/dim3/properties/globe_properties.cpp
          assembly/dim3/attenuation/anisotropic.cpp
          assembly/element_types/runner.cpp
  LIBRARIES specfem::assembly specfem::globe specfem::io
            specfem::mesh specfem::quadrature specfem_environment
            globe_evaluator::test_reference gtest_main
)

specfem_add_test(tag_dispatch_tests
  SOURCES tag_dispatch/is_valid_tests.cpp
  LIBRARIES specfem::element gtest_main
)

specfem_add_test(domain_layout_tests
  SOURCES datatype/domain_layout_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)
specfem_add_test(domain_layout_debug_tests
  SOURCES datatype/domain_layout_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)

specfem_add_test(domain_layout_device_abort
  SOURCES datatype/domain_layout_device_abort.cpp
  LIBRARIES Kokkos::kokkos
  NO_UNITY
  NO_CTEST
)
add_test(NAME DomainLayoutDeviceDebug.InvalidCoordinate
  COMMAND ${CMAKE_COMMAND}
    "-DPROGRAM=$<TARGET_FILE:domain_layout_device_abort>"
    "-DEXPECTED=layout coordinate out of bounds"
    -P "${CMAKE_CURRENT_LIST_DIR}/experimental/layout/check_device_failure.cmake")
set_tests_properties(DomainLayoutDeviceDebug.InvalidCoordinate PROPERTIES TIMEOUT 120)

specfem_add_test(hierarchical_layout_physical_tests
  SOURCES experimental/layout/physical_tests.cpp
          experimental/layout/descriptor_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  NO_UNITY
)

specfem_add_test(hierarchical_layout_physical_debug_tests
  SOURCES experimental/layout/physical_tests.cpp
          experimental/layout/descriptor_tests.cpp
  LIBRARIES gtest Kokkos::kokkos
  DEFINITIONS SPECFEM_LAYOUT_FORCE_DEBUG
  NO_UNITY
)
