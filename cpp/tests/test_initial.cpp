#include <array>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/initial.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "states.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using fvkokkos::Boundaries;
using fvkokkos::CartesianMesh;
using fvkokkos::DamBreak;
using fvkokkos::FieldView;
using fvkokkos::FiniteVolume;
using fvkokkos::initial_state;
using fvkokkos::LakeAtRest;
using fvkokkos::MUSCL;
using fvkokkos::RadialDamBreak;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::testing::Bump;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;

namespace {

template <class IC, class S, class M>
concept initializes =
    requires(const IC &ic, const S &s, const M &mesh, const typename S::Fields &cells) {
      initial_state(ic, s, mesh, cells);
    };

template <int N> CartesianMesh<N> walled_box() {
  std::array<int, N> shape{};
  std::array<double, N> dx{};
  const std::array<double, N> origin{};
  const std::array<bool, N> periodic{};
  for (int d = 0; d < N; ++d) {
    shape[d] = 3 + d;
    dx[d] = 1.0;
  }
  return CartesianMesh<N>::whole(shape, dx, origin, periodic);
}

// The static fields of flat-bottomed shallow water on the cells of `mesh`.
template <int N> ShallowWater<N>::Fields flat(const CartesianMesh<N> &mesh) {
  return ShallowWater<N>().static_fields(mesh).cells;
}

} // namespace

TEST_CASE("lake at rest depth is surface minus the cell bottom") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const ShallowWater<1>::Fields cells{filled(FieldView<1, float>("b", 2), {0.5, 1.5})};
  const auto U = initial_state(LakeAtRest(3.0), ShallowWater<1>(), mesh, cells);
  REQUIRE(values(U) == std::vector<float>{2.5, 1.5, 0, 0});
}

TEMPLATE_TEST_CASE_SIG("lake at rest has zero momentum in every direction", "", ((int N), N), 1, 2,
                       3) {
  const auto mesh = walled_box<N>();
  const auto U = initial_state(LakeAtRest(1.0), ShallowWater<N>(), mesh, flat(mesh));
  const auto x_momentum = values(CartesianMesh<N>::variable(U, 1));
  const auto last_momentum = values(CartesianMesh<N>::variable(U, N));
  REQUIRE(x_momentum == std::vector<float>(x_momentum.size(), 0.0f));
  REQUIRE(last_momentum == std::vector<float>(last_momentum.size(), 0.0f));
}

TEST_CASE("dam break splits the surface at the dam") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  const auto U = initial_state(DamBreak<0>(2.0, {2.0, 1.0}), ShallowWater<1>(), mesh, flat(mesh));
  REQUIRE(values(U) == std::vector<float>{2, 2, 1, 1, 0, 0, 0, 0});
}

TEST_CASE("a dam normal to y changes the surface between rows") {
  const auto mesh = CartesianMesh<2>::whole({2, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto U = initial_state(DamBreak<1>(1.0, {2.0, 1.0}), ShallowWater<2>(), mesh, flat(mesh));
  // Rows are y.
  REQUIRE(values(CartesianMesh<2>::variable(U, 0)) == std::vector<float>{2, 2, 1, 1, 1, 1});
}

TEST_CASE("dam break on a block uses global coordinates") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false}).block({2}, {2});
  const auto U = initial_state(DamBreak<0>(2.0, {2.0, 1.0}), ShallowWater<1>(), mesh, flat(mesh));
  REQUIRE(values(CartesianMesh<1>::variable(U, 0)) == std::vector<float>{1, 1});
}

TEST_CASE("radial dam break raises the water inside the radius") {
  const auto mesh = CartesianMesh<2>::whole({3, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const RadialDamBreak<2> dam({1.5, 1.5}, 0.6, 2.0, 1.0);
  const auto U = initial_state(dam, ShallowWater<2>(), mesh, flat(mesh));
  REQUIRE(values(CartesianMesh<2>::variable(U, 0)) ==
          std::vector<float>{1, 1, 1, 1, 2, 1, 1, 1, 1});
}

TEST_CASE("a lake at rest over a bump has zero tendency") {
  const auto mesh = CartesianMesh<2>::whole({6, 5}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const ShallowWater<2, double, Bump> system;
  const auto boundaries = Boundaries<ShallowWater<2, double, Bump>>::uniform(Reflective{}, mesh);
  const FiniteVolume fv(system, MUSCL<>{}, Rusanov{}, boundaries,
                        SerialDecomposition<2, double>(mesh));
  const auto U = initial_state(LakeAtRest(2.0), system, mesh, fv.static_fields().cells);
  REQUIRE_THAT(values(fv(U)), Approx(std::vector<double>(90, 0.0)).margin(1e-12));
}

TEST_CASE("a dam along a missing direction is rejected") {
  STATIC_REQUIRE(initializes<DamBreak<0>, ShallowWater<1>, CartesianMesh<1>>);
  STATIC_REQUIRE_FALSE(initializes<DamBreak<1>, ShallowWater<1>, CartesianMesh<1>>);
}

TEST_CASE("a center of another dimension is rejected") {
  STATIC_REQUIRE_FALSE(initializes<RadialDamBreak<2>, ShallowWater<1>, CartesianMesh<1>>);
}

TEST_CASE("a system of another dimension is rejected") {
  STATIC_REQUIRE_FALSE(initializes<LakeAtRest, ShallowWater<2>, CartesianMesh<1>>);
}

TEST_CASE("a non-positive radius is rejected") {
  REQUIRE_THROWS_AS(RadialDamBreak<2>({1.0, 1.0}, 0.0, 2.0, 1.0), std::invalid_argument);
}
