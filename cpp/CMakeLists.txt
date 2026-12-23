cmake_minimum_required(VERSION 3.22)
project(fvkokkos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Kokkos REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Catch2 3 REQUIRED)

# Templates live in the headers and are instantiated by the driver and the tests; src/
# holds only the non-template code.
add_library(fvkokkos STATIC src/runtime.cpp src/decomposition.cpp)
target_include_directories(fvkokkos PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fvkokkos PUBLIC Kokkos::kokkos MPI::MPI_CXX)
target_compile_options(fvkokkos PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
# icpx defaults to value-changing floating point; the arithmetic must stay as written.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  target_compile_options(fvkokkos PUBLIC -fp-model=precise)
endif()

add_subdirectory(apps)

enable_testing()
add_subdirectory(tests)
