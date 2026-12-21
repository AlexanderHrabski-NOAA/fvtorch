/// @file
/// @brief The test session's `Runtime`, created by the shared test main.
#pragma once

#include "fvkokkos/runtime.hpp"

namespace fvkokkos::testing {

/// The runtime of this test process: rank 0 of 1, or one rank under `mpiexec`.
const Runtime &runtime();

} // namespace fvkokkos::testing
