#!/bin/bash
# Configure the C++ build in ccmake (press c to configure, then g to generate), then run make.
#
#   ./configure.sh [compiler] [cmake options...]
#
#   ./configure.sh                                    # $CXX, or clang++
#   ./configure.sh icpx -DMPIEXEC_EXECUTABLE=$(which mpiexec)
#   BUILD_DIR=build/debug ./configure.sh clang++ -DCMAKE_BUILD_TYPE=Debug
#
# Kokkos, and Catch2 for the tests, must be findable and built with the same compiler.
# Use a fresh build directory to change compilers.
set -euo pipefail

source_dir=$(cd "$(dirname "$0")" && pwd)
cxx=${CXX:-clang++}
if [[ $# -gt 0 && $1 != -* ]]; then
    cxx=$1
    shift
fi

exec ccmake -S "$source_dir" -B "${BUILD_DIR:-$source_dir/build}" -DCMAKE_CXX_COMPILER="$cxx" "$@"
