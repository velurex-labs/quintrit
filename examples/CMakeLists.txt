# Builds the C and C++ examples with CMake, against the Quintrit C library of this repository (built with cargo by the
# quintrit-c CMake project) or against a prebuilt library of a release archive (no Rust toolchain).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release
#   ctest --test-dir build -C Release --output-on-failure      # runs the two gemv examples
#   build/c_generate model.gguf                                 # the generate examples need a GGUF model
#
#   cmake -S . -B build -DQUINTRIT_PREBUILT=<directory> ...     # the library of an extracted quintrit-c-<platform> archive;
#                                                               # the examples inside such an archive use it by themselves
#   cmake -S . -B build -DQUINTRIT_CUDA=ON ...                  # from source with NVIDIA GPU support (needs the CUDA toolkit); then
#   build/c_generate_gpu model.gguf                             # runs on the GPU (without it the program reports that the build has no GPU support)
cmake_minimum_required(VERSION 3.14)
project(quintrit_examples LANGUAGES C CXX)

set(QUINTRIT_PREBUILT "" CACHE PATH "Directory of an extracted quintrit-c release archive; empty: build the library from source")
if(NOT QUINTRIT_PREBUILT AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../lib/cmake/quintrit/quintrit-config.cmake")
  get_filename_component(_quintrit_archive "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  set(QUINTRIT_PREBUILT "${_quintrit_archive}" CACHE PATH "" FORCE)
endif()

if(QUINTRIT_PREBUILT)
  find_package(quintrit CONFIG REQUIRED PATHS "${QUINTRIT_PREBUILT}" NO_DEFAULT_PATH)
else()
  set(QUINTRIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../rust/crates/quintrit-c" quintrit_c)
endif()

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -DQUINTRIT_STATIC=ON links the static library.
option(QUINTRIT_STATIC "Link the examples with the static library" OFF)
if(QUINTRIT_STATIC)
  set(_quintrit_target quintrit::quintrit_static)
else()
  set(_quintrit_target quintrit::quintrit)
endif()

set(_programs)
foreach(name gemv generate generate_gpu)
  add_executable(c_${name} c/${name}.c)
  add_executable(cpp_${name} cpp/${name}.cpp)
  list(APPEND _programs c_${name} cpp_${name})
endforeach()
foreach(program IN LISTS _programs)
  target_link_libraries(${program} PRIVATE ${_quintrit_target})
endforeach()

enable_testing()
add_test(NAME c_gemv COMMAND c_gemv)
add_test(NAME cpp_gemv COMMAND cpp_gemv)

# The shared library must be found when the examples run.
if(NOT QUINTRIT_STATIC)
  get_target_property(_quintrit_lib quintrit::quintrit IMPORTED_LOCATION)
  get_filename_component(_quintrit_lib_dir "${_quintrit_lib}" DIRECTORY)
  foreach(program IN LISTS _programs)
    if(WIN32)
      add_custom_command(TARGET ${program} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_quintrit_lib}" "$<TARGET_FILE_DIR:${program}>")
    else()
      set_target_properties(${program} PROPERTIES BUILD_RPATH "${_quintrit_lib_dir}")
    endif()
  endforeach()
endif()
