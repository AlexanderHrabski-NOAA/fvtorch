cmake_minimum_required(VERSION 3.22)
project(fvkokkos LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release or Debug" FORCE)
endif()
option(BUILD_TESTING "Build the tests, which need Catch2" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Kokkos REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

# Templates live in the headers and are instantiated by the driver and the tests; src/
# holds only the non-template code.
add_library(fvkokkos STATIC src/runtime.cpp src/decomposition.cpp)
target_include_directories(fvkokkos PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fvkokkos PUBLIC Kokkos::kokkos MPI::MPI_CXX)
target_compile_options(fvkokkos PUBLIC -Wall -Wextra -Wpedantic -Wshadow)

# Row loops are SIMD: honor `#pragma omp simd`, without the OpenMP runtime, and let sqrt skip
# errno, which would keep it a scalar call. icpx vectorizes them only with its own flag.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  target_compile_options(fvkokkos PUBLIC -fno-math-errno -qopenmp-simd)
else()
  target_compile_options(fvkokkos PUBLIC -fno-math-errno -fopenmp-simd)
endif()

# The driver, mirroring run.py.
add_executable(run apps/run.cpp)
target_link_libraries(run PRIVATE fvkokkos)

if(NOT BUILD_TESTING)
  return()
endif()

find_package(Catch2 3 REQUIRED)
include(Catch)
enable_testing()

add_library(test_main OBJECT tests/main.cpp)
target_link_libraries(test_main PUBLIC fvkokkos Catch2::Catch2)

# One executable per header, tests/test_<module>.cpp. Test cases are listed when ctest
# runs, not at build time, because listing them starts MPI.
foreach(module IN ITEMS runtime mesh shallow_water reconstruction riemann boundary decomposition rhs time initial output simulation)
  add_executable(test_${module} tests/test_${module}.cpp)
  target_link_libraries(test_${module} PRIVATE test_main)
  catch_discover_tests(test_${module} DISCOVERY_MODE PRE_TEST)
endforeach()

# Distributed tests, tests/test_<module>_mpi.cpp, run as real processes on each rank count
# given. A test case is tagged with the rank count it needs, or [ranks=any].
function(mpi_test module)
  add_executable(test_${module}_mpi tests/test_${module}_mpi.cpp)
  target_link_libraries(test_${module}_mpi PRIVATE test_main)
  foreach(ranks IN LISTS ARGN)
    add_test(NAME ${module}_mpi_n${ranks}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                     $<TARGET_FILE:test_${module}_mpi>)
    # A rank that skips a collective deadlocks the others; fail instead of hanging.
    set_tests_properties(${module}_mpi_n${ranks} PROPERTIES TIMEOUT 60)
  endforeach()
endfunction()

mpi_test(runtime 2 4)
mpi_test(decomposition 2 4)
mpi_test(rhs 2)
mpi_test(output 2 4)
mpi_test(simulation 2)

# Cross-language check: run.py and the C++ run, serial and on 2 ranks, reach the same
# state. It needs uv and the Python environment at the repository root.
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  set(repository ${PROJECT_SOURCE_DIR}/..)
  set(cross_check ${UV_EXECUTABLE} run --project ${repository} python
                  ${PROJECT_SOURCE_DIR}/tests/cross_check.py $<TARGET_FILE:run>)
  add_test(NAME cross_check COMMAND ${cross_check} WORKING_DIRECTORY ${repository})
  add_test(NAME cross_check_mpi_n2
           COMMAND ${cross_check} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
           WORKING_DIRECTORY ${repository})
  set_tests_properties(cross_check cross_check_mpi_n2 PROPERTIES TIMEOUT 300)
endif()
