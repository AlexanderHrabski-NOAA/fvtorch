/// @file
/// @brief The test session's `Runtime`, created by the shared test main.
#pragma once

#include <filesystem>
#include <string>

#include "fvkokkos/runtime.hpp"

namespace fvkokkos::testing {

/// The runtime of this test process: rank 0 of 1, or one rank under `mpiexec`.
const Runtime &runtime();

/// An empty directory `name`, the same on every rank, inside a scratch directory that the
/// test main removes at the end of the session. Collective.
std::filesystem::path scratch_directory(const std::string &name);

} // namespace fvkokkos::testing
