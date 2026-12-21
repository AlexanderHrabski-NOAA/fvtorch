/// @file
/// @brief Shallow-water test states and bottoms shared by the solver tests.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fvkokkos/runtime.hpp"
#include "views.hpp"

namespace fvkokkos::testing {

/// A Gaussian bump of height 0.5 centered at (3, 2).
struct Bump {
  KOKKOS_INLINE_FUNCTION double operator()(const Kokkos::Array<double, 2> &x) const {
    return 0.5 * Kokkos::exp(-((x[0] - 3) * (x[0] - 3)) - ((x[1] - 2) * (x[1] - 2)));
  }
};

/// 2D shallow water with depth in [0.5, 1.5) and momenta in [-0.5, 0.5), from a golden-ratio
/// sequence: irregular, but the same on every run.
inline StateView<2, float> wet_state(std::size_t nx, std::size_t ny) {
  std::vector<float> U(3 * nx * ny);
  for (std::size_t k = 0; k < U.size(); ++k) {
    const double fraction = std::fmod(static_cast<double>(k) * 0.6180339887, 1.0);
    U[k] = static_cast<float>((k < nx * ny ? 1.0 : 0.0) + fraction - 0.5);
  }
  return filled(StateView<2, float>("U", 3, ny, nx), U);
}

/// Sum over the cells of each variable of a host copy, extents (nvar, *spatial).
inline std::vector<float> variable_sums(const std::vector<float> &U, std::size_t nvar) {
  const std::size_t cells = U.size() / nvar;
  std::vector<float> sums(nvar, 0.0f);
  for (std::size_t k = 0; k < U.size(); ++k) {
    sums[k / cells] += U[k];
  }
  return sums;
}

} // namespace fvkokkos::testing
