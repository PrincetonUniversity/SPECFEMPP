# specfem_add_instantiation_shards(<target> <name>
#     GENERATOR <executable target> SHARDS <count>)
#
# Runs `<generator> <name> <file>...` to write <count> source files of
# explicit template instantiations, named <name>_shard_<i>.cpp, and adds them
# to <target>. Each file is its own translation unit, so the instantiations
# compile in parallel.
function(specfem_add_instantiation_shards target name)
  cmake_parse_arguments(ARG "" "GENERATOR;SHARDS" "" ${ARGN})
  if(NOT ARG_SHARDS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR
        "${name}: SHARDS must be a positive integer, got '${ARG_SHARDS}'")
  endif()

  set(shards)
  math(EXPR last_shard "${ARG_SHARDS} - 1")
  foreach(shard RANGE ${last_shard})
    list(APPEND shards ${CMAKE_CURRENT_BINARY_DIR}/${name}_shard_${shard}.cpp)
  endforeach()

  add_custom_command(
      OUTPUT ${shards}
      COMMAND ${ARG_GENERATOR} ${name} ${shards}
      DEPENDS ${ARG_GENERATOR}
      COMMENT "Generating ${name} shards")

  target_sources(${target} PRIVATE ${shards})
  set_source_files_properties(${shards}
      PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endfunction()
