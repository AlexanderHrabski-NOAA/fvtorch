/// @file
/// @brief Block arithmetic of the decomposition: balanced splits and the process grid.
#include "fvkokkos/decomposition.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fvkokkos {

std::pair<int, int> split(int n, int parts, int index) {
  if (parts < 1 || parts > n) {
    throw std::invalid_argument("cannot split " + std::to_string(n) + " cells into " +
                                std::to_string(parts) + " non-empty blocks");
  }
  if (index < 0 || index >= parts) {
    throw std::invalid_argument("block " + std::to_string(index) + " out of " +
                                std::to_string(parts));
  }
  const int base = n / parts;
  const int extra = n % parts;
  return {(index * base) + std::min(index, extra), base + (index < extra ? 1 : 0)};
}

namespace {

/// Every ordered way to write `n` as a product of `parts` positive factors, in the order of
/// the Python generator: lexicographic, the x factor ascending first.
std::vector<std::vector<int>> factorizations(int n, std::size_t parts) {
  // Each entry is a prefix of factors and the product the remaining factors must make.
  std::vector<std::pair<std::vector<int>, int>> partial{{{}, n}};
  for (std::size_t d = 0; d + 1 < parts; ++d) {
    std::vector<std::pair<std::vector<int>, int>> next;
    for (const auto &[prefix, rest] : partial) {
      for (int k = 1; k <= rest; ++k) {
        if (rest % k == 0) {
          auto longer = prefix;
          longer.push_back(k);
          next.emplace_back(std::move(longer), rest / k);
        }
      }
    }
    partial = std::move(next);
  }
  std::vector<std::vector<int>> grids;
  for (auto &[prefix, rest] : partial) {
    prefix.push_back(rest);
    grids.push_back(std::move(prefix));
  }
  return grids;
}

} // namespace

std::vector<int> process_grid(int world_size, const std::vector<int> &global_shape) {
  std::int64_t cells = 1;
  for (const int n : global_shape) {
    cells *= n;
  }
  std::vector<int> best;
  std::int64_t fewest = std::numeric_limits<std::int64_t>::max();
  for (const std::vector<int> &grid : factorizations(world_size, global_shape.size())) {
    std::int64_t cut = 0;
    bool fits = true;
    for (std::size_t d = 0; d < grid.size(); ++d) {
      fits = fits && grid[d] <= global_shape[d];
      cut += (grid[d] - 1) * (cells / global_shape[d]);
    }
    // Strictly fewer, so ties keep the earlier grid, which has fewer ranks along x.
    if (fits && cut < fewest) {
      fewest = cut;
      best = grid;
    }
  }
  if (best.empty()) {
    throw std::invalid_argument(std::to_string(world_size) + " ranks do not fit the grid of cells");
  }
  return best;
}

} // namespace fvkokkos
