# CMake package file of the prebuilt Quintrit C library of a release archive.
#
#   find_package(quintrit CONFIG REQUIRED)    # with -DCMAKE_PREFIX_PATH=<directory of the extracted archive>
#   target_link_libraries(app PRIVATE quintrit::quintrit)          # shared library
#   target_link_libraries(app PRIVATE quintrit::quintrit_static)   # static library
#
# On Windows the program needs quintrit_c.dll next to it when it links the shared library.

get_filename_component(_quintrit_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

if(WIN32)
  set(_quintrit_shared "${_quintrit_prefix}/lib/quintrit_c.dll")
  set(_quintrit_implib "${_quintrit_prefix}/lib/quintrit_c.dll.lib")
  set(_quintrit_static "${_quintrit_prefix}/lib/quintrit_c.lib")
  set(_quintrit_system_libs kernel32 ntdll userenv ws2_32 dbghelp synchronization)
elseif(APPLE)
  set(_quintrit_shared "${_quintrit_prefix}/lib/libquintrit_c.dylib")
  set(_quintrit_static "${_quintrit_prefix}/lib/libquintrit_c.a")
  set(_quintrit_system_libs System c m)
else()
  set(_quintrit_shared "${_quintrit_prefix}/lib/libquintrit_c.so")
  set(_quintrit_static "${_quintrit_prefix}/lib/libquintrit_c.a")
  set(_quintrit_system_libs pthread dl m c gcc_s)
endif()

foreach(_quintrit_file IN ITEMS "${_quintrit_shared}" "${_quintrit_static}" "${_quintrit_prefix}/include/quintrit.h")
  if(NOT EXISTS "${_quintrit_file}")
    set(quintrit_FOUND FALSE)
    set(quintrit_NOT_FOUND_MESSAGE "the Quintrit library in ${_quintrit_prefix} is incomplete: ${_quintrit_file} is missing")
    return()
  endif()
endforeach()

if(NOT TARGET quintrit::quintrit)
  add_library(quintrit::quintrit SHARED IMPORTED)
  set_target_properties(quintrit::quintrit PROPERTIES
    IMPORTED_LOCATION "${_quintrit_shared}"
    INTERFACE_INCLUDE_DIRECTORIES "${_quintrit_prefix}/include")
  if(WIN32)
    set_target_properties(quintrit::quintrit PROPERTIES IMPORTED_IMPLIB "${_quintrit_implib}")
  elseif(APPLE)
    set_target_properties(quintrit::quintrit PROPERTIES IMPORTED_SONAME "@rpath/libquintrit_c.dylib")
  else()
    set_target_properties(quintrit::quintrit PROPERTIES IMPORTED_SONAME "libquintrit_c.so")
  endif()
endif()

if(NOT TARGET quintrit::quintrit_static)
  add_library(quintrit::quintrit_static STATIC IMPORTED)
  set_target_properties(quintrit::quintrit_static PROPERTIES
    IMPORTED_LOCATION "${_quintrit_static}"
    INTERFACE_INCLUDE_DIRECTORIES "${_quintrit_prefix}/include"
    INTERFACE_LINK_LIBRARIES "${_quintrit_system_libs}")
endif()

unset(_quintrit_prefix)
unset(_quintrit_shared)
unset(_quintrit_implib)
unset(_quintrit_static)
unset(_quintrit_system_libs)
