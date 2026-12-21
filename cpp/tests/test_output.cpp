#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/output.hpp"
#include "fvkokkos/runtime.hpp"
#include "runtime.hpp"
#include "views.hpp"

using fvkokkos::CartesianMesh;
using fvkokkos::Checkpoints;
using fvkokkos::Snapshot;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::runtime;
using fvkokkos::testing::scratch_directory;

namespace {

std::string text(const std::filesystem::path &file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<float> floats(const std::filesystem::path &file) {
  const std::string bytes = text(file);
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

} // namespace

TEST_CASE("a serial frame writes the global array and the time") {
  const auto directory = scratch_directory("serial_frame");
  const auto mesh = CartesianMesh<1>::whole({3}, {0.5}, {0.0}, {false});
  const auto U = filled(StateView<1, float>("U", 2, 3), {1, 2, 3, 4, 5, 6});
  const Snapshot<1, float> frame{.blocks = {{.name = "U", .view = U}},
                                 .scalars = {{.name = "t", .value = 0.5f}}};
  Checkpoints(runtime(), directory, 1.0).write_frame(0, mesh, frame);
  REQUIRE(floats(directory / "frame_00000" / "U.bin") == std::vector<float>{1, 2, 3, 4, 5, 6});
  REQUIRE(floats(directory / "frame_00000" / "t.bin") == std::vector<float>{0.5});
}

TEST_CASE("the metadata lists each field with its file, dtype and global shape") {
  const auto directory = scratch_directory("metadata");
  const auto mesh = CartesianMesh<1>::whole({3}, {0.5}, {0.0}, {false});
  const auto U = filled(StateView<1, float>("U", 2, 3), {1, 2, 3, 4, 5, 6});
  const Snapshot<1, float> frame{.blocks = {{.name = "U", .view = U}},
                                 .scalars = {{.name = "t", .value = 0.5f}}};
  Checkpoints(runtime(), directory, 1.0).write_frame(7, mesh, frame);
  REQUIRE(text(directory / "frame_00007" / "metadata.json") ==
          R"({"fields": {"U": {"file": "U.bin", "dtype": "float32", "shape": [2, 3]}, )"
          R"("t": {"file": "t.bin", "dtype": "float32", "shape": []}}})"
          "\n");
}

TEST_CASE("a rewritten field replaces the earlier file") {
  const auto directory = scratch_directory("rewrite");
  const Checkpoints output(runtime(), directory, 1.0);
  const auto wide = filled(StateView<1, float>("U", 1, 3), {1, 2, 3});
  const auto narrow = filled(StateView<1, float>("U", 1, 1), {9});
  output.write_grid(CartesianMesh<1>::whole({3}, {0.5}, {0.0}, {false}),
                    Snapshot<1, float>{.blocks = {{.name = "U", .view = wide}}, .scalars = {}});
  output.write_grid(CartesianMesh<1>::whole({1}, {0.5}, {0.0}, {false}),
                    Snapshot<1, float>{.blocks = {{.name = "U", .view = narrow}}, .scalars = {}});
  REQUIRE(floats(directory / "grid" / "U.bin") == std::vector<float>{9});
}

TEST_CASE("frame times are spaced by the interval from the start") {
  REQUIRE(Checkpoints(runtime(), "out", 0.25, 1.0).time(3) == 1.75);
}

TEST_CASE("a nonpositive interval is rejected") {
  REQUIRE_THROWS_AS(Checkpoints(runtime(), "out", 0.0), std::invalid_argument);
}
