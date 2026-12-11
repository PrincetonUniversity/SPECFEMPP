# Sets <out_var> to the canonical path of the library file behind the imported
# Kokkos::kokkoscore target. Sets it to an empty string when that target does
# not exist or is not imported, for example when Kokkos is built in-tree.
#
# cmake/trilinos.cmake and the configure-only project in this directory both
# call this function, so the two Kokkos installations are compared the same way.
function(specfem_kokkos_core_location out_var)
  set(_location "")
  if(TARGET Kokkos::kokkoscore)
    get_target_property(_configurations Kokkos::kokkoscore
      IMPORTED_CONFIGURATIONS)
    if(_configurations)
      list(GET _configurations 0 _configuration)
      get_target_property(_location Kokkos::kokkoscore
        IMPORTED_LOCATION_${_configuration})
    else()
      get_target_property(_location Kokkos::kokkoscore IMPORTED_LOCATION)
    endif()
    if(_location)
      get_filename_component(_location "${_location}" REALPATH)
    else()
      set(_location "")
    endif()
  endif()
  set(${out_var} "${_location}" PARENT_SCOPE)
endfunction()
