cmake_minimum_required(VERSION 3.22)
project(fvkokkos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Kokkos REQUIRED)
find_package(Catch2 3 REQUIRED)

# Header-only library: the templates are instantiated by the driver and the tests.
add_library(fvkokkos INTERFACE)
target_include_directories(fvkokkos INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fvkokkos INTERFACE Kokkos::kokkos)
target_compile_options(fvkokkos INTERFACE -Wall -Wextra -Wpedantic -Wshadow)

enable_testing()
add_subdirectory(tests)
