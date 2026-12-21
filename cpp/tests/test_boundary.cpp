#include <optional>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "views.hpp"

using fvkokkos::Boundaries;
using fvkokkos::BoundaryCondition;
using fvkokkos::CartesianMesh;
using fvkokkos::Dirichlet;
using fvkokkos::Reflective;
using fvkokkos::ShallowWater;
using fvkokkos::StateView;
using fvkokkos::ZeroGradient;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;

namespace {

// Three cells of 1D shallow water in primitive form: eta, then u.
CartesianMesh<1> three_cells() { return CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {false}); }

StateView<1, float> W() { return filled(StateView<1, float>("W", 2, 3), {1, 2, 3, 4, 5, 6}); }

// Two ghost cells of both variables along x.
StateView<1, float> ghost_slab() { return {"ghosts", 2, 2}; }

} // namespace

TEST_CASE("reflective low ghosts mirror the interior and flip the normal velocity") {
  const auto ghosts = ghost_slab();
  Reflective{}.ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 0, 2, ghosts);
  REQUIRE(values(ghosts) == std::vector<float>{2, 1, -5, -4});
}

TEST_CASE("reflective high ghosts mirror the interior outward") {
  const auto ghosts = ghost_slab();
  Reflective{}.ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 1, 2, ghosts);
  REQUIRE(values(ghosts) == std::vector<float>{3, 2, -6, -5});
}

TEST_CASE("reflective along y flips only the y velocity") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  // (eta, u, v) on (ny, nx).
  const auto W_2d =
      filled(StateView<2, float>("W", 3, 2, 2), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  const auto ghosts = CartesianMesh<2>::state_view<float>("ghosts", 3, mesh.ghost_extents<1>(1));
  Reflective{}.ghost_cells<1>(W_2d, ShallowWater<2>(), mesh, 0, 1, ghosts);
  REQUIRE(values(ghosts) == std::vector<float>{1, 2, 5, 6, -9, -10});
}

TEST_CASE("zero gradient ghosts repeat the edge cell") {
  const auto ghosts = ghost_slab();
  ZeroGradient{}.ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 1, 2, ghosts);
  REQUIRE(values(ghosts) == std::vector<float>{3, 3, 6, 6});
}

TEST_CASE("dirichlet ghosts hold the prescribed state") {
  const auto ghosts = ghost_slab();
  Dirichlet<2>({1.5, 0.5}).ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 0, 2, ghosts);
  REQUIRE(values(ghosts) == std::vector<float>{1.5, 1.5, 0.5, 0.5});
}

TEST_CASE("dirichlet with the wrong number of values is rejected") {
  STATIC_REQUIRE(BoundaryCondition<Dirichlet<2>, ShallowWater<1>>);
  STATIC_REQUIRE_FALSE(BoundaryCondition<Dirichlet<3>, ShallowWater<1>>);
}

TEST_CASE("ghosts fill a slab of a padded array") {
  // Two ghosts on each side of the three interior cells, along x.
  const auto padded = StateView<1, float>("padded", 2, 7);
  Kokkos::deep_copy(padded, 0.0f);
  const auto mesh = three_cells();
  ZeroGradient{}.ghost_cells<0>(W(), ShallowWater<1>(), mesh, 1, 2, mesh.ghost<0>(padded, 1, 2));
  REQUIRE(values(padded) == std::vector<float>{0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 6, 6});
}

TEST_CASE("boundaries dispatch each face to its own condition") {
  const Boundaries<ShallowWater<1>> boundaries({{{Reflective{}, ZeroGradient{}}}});
  const auto low = ghost_slab();
  const auto high = ghost_slab();
  boundaries.ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 0, 2, low);
  boundaries.ghost_cells<0>(W(), ShallowWater<1>(), three_cells(), 1, 2, high);
  REQUIRE(values(low) == std::vector<float>{2, 1, -5, -4});
  REQUIRE(values(high) == std::vector<float>{3, 3, 6, 6});
}

TEST_CASE("boundaries reject a condition on a periodic direction") {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {true});
  const Boundaries<ShallowWater<1>> boundaries({{{Reflective{}, Reflective{}}}});
  REQUIRE_THROWS_AS(boundaries.check(mesh), std::invalid_argument);
}

TEST_CASE("boundaries reject a missing condition on a wall direction") {
  const Boundaries<ShallowWater<1>> boundaries({{{Reflective{}, std::nullopt}}});
  REQUIRE_THROWS_AS(boundaries.check(three_cells()), std::invalid_argument);
}

TEST_CASE("uniform boundaries leave periodic directions empty") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {1.0, 1.0}, {0.0, 0.0}, {true, false});
  const auto boundaries = Boundaries<ShallowWater<2>>::uniform(Reflective{}, mesh);
  using Faces = Boundaries<ShallowWater<2>>::Faces;
  REQUIRE(boundaries.faces() ==
          Faces{{{std::nullopt, std::nullopt}, {Reflective{}, Reflective{}}}});
}
