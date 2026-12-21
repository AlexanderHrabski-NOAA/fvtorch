#include <array>
#include <optional>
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
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::runtime;
using fvkokkos::testing::values;

using Neighbors = std::array<std::optional<int>, 4>;
using Halo = std::optional<std::vector<float>>;
using Values = std::vector<float>;

TEST_CASE("cartesian ranks are laid out x fastest", "[ranks=4]") {
  const auto domain = CartesianMesh<2>::whole({4, 6}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto decomposition = CartesianDecomposition<2>::create(runtime(), domain, {{2, 2}});
  const std::array<std::array<int, 2>, 4> starts{{{0, 0}, {2, 0}, {0, 3}, {2, 3}}};
  REQUIRE(decomposition.mesh().start() == starts[runtime().rank()]);
  REQUIRE(decomposition.mesh().shape() == std::array{2, 3});
}

TEST_CASE("cartesian neighbor is empty exactly on physical faces", "[ranks=4]") {
  const auto domain = CartesianMesh<2>::whole({4, 6}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto d = CartesianDecomposition<2>::create(runtime(), domain, {{2, 2}});
  const auto &mesh = d.mesh();
  // (x low, x high, y low, y high) per rank.
  const std::array<Neighbors, 4> neighbors{{{std::nullopt, 1, std::nullopt, 2},
                                            {0, std::nullopt, std::nullopt, 3},
                                            {std::nullopt, 3, 0, std::nullopt},
                                            {2, std::nullopt, 1, std::nullopt}}};
  const std::array<std::array<bool, 4>, 4> physical{{{true, false, true, false},
                                                     {false, true, true, false},
                                                     {true, false, false, true},
                                                     {false, true, false, true}}};
  REQUIRE(Neighbors{d.neighbor(0, 0), d.neighbor(0, 1), d.neighbor(1, 0), d.neighbor(1, 1)} ==
          neighbors[runtime().rank()]);
  REQUIRE(std::array{mesh.physical(0, 0), mesh.physical(0, 1), mesh.physical(1, 0),
                     mesh.physical(1, 1)} == physical[runtime().rank()]);
}

TEST_CASE("cartesian periodic neighbor wraps to the far rank", "[ranks=4]") {
  const auto domain = CartesianMesh<1>::whole({8}, {1.0}, {0.0}, {true});
  const auto decomposition = CartesianDecomposition<1>::create(runtime(), domain);
  const std::array<std::array<std::optional<int>, 2>, 4> neighbors{
      {{3, 1}, {0, 2}, {1, 3}, {2, 0}}};
  REQUIRE(std::array{decomposition.neighbor(0, 0), decomposition.neighbor(0, 1)} ==
          neighbors[runtime().rank()]);
}

TEST_CASE("two ranks exchange periodic halos in 1d", "[ranks=2]") {
  const auto domain = CartesianMesh<1>::whole({8}, {1.0}, {0.0}, {true});
  const std::array<std::vector<float>, 2> blocks{{{1, 2, 3, 4}, {5, 6, 7, 8}}};
  const auto W = filled(StateView<1, float>("W", 1, 4), blocks[runtime().rank()]);
  const auto halos = CartesianDecomposition<1>::create(runtime(), domain).halos(W, 2);
  const std::array<std::array<Halo, 2>, 2> expected{
      {{Values{7, 8}, Values{5, 6}}, {Values{3, 4}, Values{1, 2}}}};
  REQUIRE(values(halos[0][0]) == expected[runtime().rank()][0]);
  REQUIRE(values(halos[0][1]) == expected[runtime().rank()][1]);
}

TEST_CASE("four ranks exchange halos in 2d", "[ranks=4]") {
  const auto domain = CartesianMesh<2>::whole({4, 4}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  // Cell (x, y) holds 4 y + x; rank 0 owns the corner x, y < 2, rank 1 the x >= 2 side.
  const std::array<std::vector<float>, 4> blocks{
      {{0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}, {10, 11, 14, 15}}};
  const auto W = filled(StateView<2, float>("W", 1, 2, 2), blocks[runtime().rank()]);
  const auto halos = CartesianDecomposition<2>::create(runtime(), domain, {{2, 2}}).halos(W, 1);
  // (x low, x high, y low, y high) per rank.
  const std::array<std::array<Halo, 4>, 4> expected{{
      {std::nullopt, Values{2, 6}, std::nullopt, Values{8, 9}},
      {Values{1, 5}, std::nullopt, std::nullopt, Values{10, 11}},
      {std::nullopt, Values{10, 14}, Values{4, 5}, std::nullopt},
      {Values{9, 13}, std::nullopt, Values{6, 7}, std::nullopt},
  }};
  const auto &mine = expected[runtime().rank()];
  REQUIRE(values(halos[0][0]) == mine[0]);
  REQUIRE(values(halos[0][1]) == mine[1]);
  REQUIRE(values(halos[1][0]) == mine[2]);
  REQUIRE(values(halos[1][1]) == mine[3]);
}

TEST_CASE("max and sum reduce across ranks", "[ranks=2]") {
  const auto domain = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  const auto decomposition = CartesianDecomposition<1>::create(runtime(), domain);
  const std::array<std::vector<float>, 2> local{{{1, 5}, {3, 2}}};
  const auto x = filled(FieldView<1, float>("x", 2), local[runtime().rank()]);
  REQUIRE(decomposition.max(x) == 5.0f);
  REQUIRE(decomposition.sum(x) == 11.0f);
}
