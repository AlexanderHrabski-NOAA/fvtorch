#include <stdexcept>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "runtime.hpp"
#include "views.hpp"

using fvkokkos::CartesianDecomposition;
using fvkokkos::CartesianMesh;
using fvkokkos::FieldView;
using fvkokkos::process_grid;
using fvkokkos::SerialDecomposition;
using fvkokkos::split;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::runtime;
using fvkokkos::testing::values;

namespace {

// One variable on five cells.
StateView<1, float> line_5() { return filled(StateView<1, float>("W", 1, 5), {1, 2, 3, 4, 5}); }

} // namespace

TEST_CASE("serial periodic low halo is the high edge of the block") {
  const auto mesh = CartesianMesh<1>::whole({5}, {1.0}, {0.0}, {true});
  const auto halos = SerialDecomposition<1>(mesh).halos(line_5(), 2);
  REQUIRE(values(halos[0][0]) == std::vector<float>{4, 5});
  REQUIRE(values(halos[0][1]) == std::vector<float>{1, 2});
}

TEST_CASE("serial halos are empty on physical faces") {
  const auto mesh = CartesianMesh<1>::whole({5}, {1.0}, {0.0}, {false});
  const auto halos = SerialDecomposition<1>(mesh).halos(line_5(), 2);
  REQUIRE_FALSE(halos[0][0].has_value());
  REQUIRE_FALSE(halos[0][1].has_value());
}

TEST_CASE("serial halos along y are rows") {
  const auto mesh = CartesianMesh<2>::whole({2, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, true});
  // Rows y = 0, 1, 2 hold [0, 1], [2, 3], [4, 5].
  const auto W = filled(StateView<2, float>("W", 1, 3, 2), {0, 1, 2, 3, 4, 5});
  const auto halos = SerialDecomposition<2>(mesh).halos(W, 1);
  REQUIRE_FALSE(halos[0][0].has_value());
  REQUIRE(values(halos[1][0]) == std::vector<float>{4, 5});
  REQUIRE(values(halos[1][1]) == std::vector<float>{0, 1});
}

TEST_CASE("a decomposition starts from the whole domain") {
  const CartesianMesh<1> block({4}, {1.0}, {0.0}, {false}, {1}, {2});
  REQUIRE_THROWS_AS(SerialDecomposition<1>(block), std::invalid_argument);
}

TEST_CASE("serial max and sum reduce the whole view") {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {false});
  const auto x = filled(FieldView<1, float>("x", 3), {1, 5, 3});
  REQUIRE(SerialDecomposition<1>(mesh).max(x) == 5.0f);
  REQUIRE(SerialDecomposition<1>(mesh).sum(x) == 9.0f);
}

TEST_CASE("split gives the remainder to the first blocks") {
  REQUIRE(split(10, 3, 0) == std::pair{0, 4});
  REQUIRE(split(10, 3, 1) == std::pair{4, 3});
  REQUIRE(split(10, 3, 2) == std::pair{7, 3});
}

TEST_CASE("process grid cuts across the longest direction") {
  REQUIRE(process_grid(2, {8, 2}) == std::vector{2, 1});
}

TEST_CASE("process grid splits a square domain both ways") {
  REQUIRE(process_grid(4, {4, 4}) == std::vector{2, 2});
}

TEST_CASE("process grid rejects more ranks than cells") {
  REQUIRE_THROWS_AS(process_grid(3, {2}), std::invalid_argument);
}

TEST_CASE("cartesian with one rank gives the serial halos") {
  const auto domain = CartesianMesh<2>::whole({2, 3}, {1.0, 1.0}, {0.0, 0.0}, {true, false});
  const auto W = filled(StateView<2, float>("W", 1, 3, 2), {0, 1, 2, 3, 4, 5});
  const auto halos = CartesianDecomposition<2>::create(runtime(), domain).halos(W, 1);
  REQUIRE(values(halos[0][0]) == std::vector<float>{1, 3, 5});
  REQUIRE(values(halos[0][1]) == std::vector<float>{0, 2, 4});
  REQUIRE_FALSE(halos[1][0].has_value());
}

TEST_CASE("a grid that does not hold every rank is rejected") {
  const auto domain = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  REQUIRE_THROWS_AS(CartesianDecomposition<1>(runtime(), domain, {2}), std::invalid_argument);
}
