#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/output.hpp"
#include "fvkokkos/runtime.hpp"
#include "runtime.hpp"
#include "views.hpp"

using fvkokkos::CartesianDecomposition;
using fvkokkos::CartesianMesh;
using fvkokkos::Checkpoints;
using fvkokkos::Snapshot;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::runtime;
using fvkokkos::testing::scratch_directory;

namespace {

std::vector<float> floats(const std::filesystem::path &file) {
  std::ifstream in(file, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

} // namespace

TEST_CASE("two uneven blocks write one global array", "[ranks=2]") {
  const auto directory = scratch_directory("uneven_1d");
  const auto domain = CartesianMesh<1>::whole({5}, {1.0}, {0.0}, {false});
  const auto mesh = CartesianDecomposition<1>::create(runtime(), domain).mesh();
  // Rank 0 owns cells 0-2, rank 1 cells 3-4; each cell holds its global index.
  const std::array<std::vector<float>, 2> blocks{{{0, 1, 2}, {3, 4}}};
  const auto U = filled(StateView<1, float>("U", 1, mesh.shape()[0]), blocks[runtime().rank()]);
  const Snapshot<1, float> frame{.blocks = {{.name = "U", .view = U}},
                                 .scalars = {{.name = "t", .value = 2.0f}}};
  Checkpoints(runtime(), directory, 1.0).write_frame(0, mesh, frame);
  REQUIRE(floats(directory / "frame_00000" / "U.bin") == std::vector<float>{0, 1, 2, 3, 4});
  REQUIRE(floats(directory / "frame_00000" / "t.bin") == std::vector<float>{2});
}

TEST_CASE("four blocks in 2d write the global array with x fastest", "[ranks=4]") {
  const auto directory = scratch_directory("blocks_2d");
  const auto domain = CartesianMesh<2>::whole({4, 2}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto mesh = CartesianDecomposition<2>::create(runtime(), domain, {{2, 2}}).mesh();
  // Cell (x, y) holds 4 y + x, so the global array is 0 to 7 with x fastest.
  const std::array<std::vector<float>, 4> blocks{{{0, 1}, {2, 3}, {4, 5}, {6, 7}}};
  const auto U = filled(StateView<2, float>("U", 1, 1, 2), blocks[runtime().rank()]);
  Checkpoints(runtime(), directory, 1.0)
      .write_grid(mesh, Snapshot<2, float>{.blocks = {{.name = "U", .view = U}}, .scalars = {}});
  REQUIRE(floats(directory / "grid" / "U.bin") == std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7});
}
