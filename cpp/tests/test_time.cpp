#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "fvkokkos/time.hpp"
#include "states.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using fvkokkos::Boundaries;
using fvkokkos::CartesianMesh;
using fvkokkos::ConstStateView;
using fvkokkos::FiniteVolume;
using fvkokkos::MUSCL;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::SSPRK2;
using fvkokkos::StateView;
using fvkokkos::testing::Bump;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;
using fvkokkos::testing::variable_sums;
using fvkokkos::testing::wet_state;

namespace {

// Right-hand side f(U) applied to each element of a 1D state.
template <class F> struct Pointwise {
  static constexpr int ndim = 1;
  using RealType = float;
  F f;
  int *calls = nullptr;

  StateView<1, float> operator()(const ConstStateView<1, float> &U) const {
    if (calls != nullptr) {
      ++*calls;
    }
    const StateView<1, float> dUdt("dUdt", U.extent(0), U.extent(1));
    const F g = f;
    const auto kernel = KOKKOS_LAMBDA(int k) { dUdt.data()[k] = g(U.data()[k]); };
    Kokkos::parallel_for("Pointwise", U.span(), kernel);
    return dUdt;
  }

  [[nodiscard]] float max_dt(const ConstStateView<1, float> & /*U*/) const { return 0; }
};

struct Square {
  KOKKOS_INLINE_FUNCTION float operator()(float u) const { return u * u; }
};

struct Decay {
  KOKKOS_INLINE_FUNCTION float operator()(float u) const { return -u; }
};

struct Zero {
  KOKKOS_INLINE_FUNCTION float operator()(float /*u*/) const { return 0; }
};

// Finite volume with MUSCL, Rusanov fluxes and reflective walls on a serial block.
template <class S> auto finite_volume(const CartesianMesh<S::ndim> &mesh, const S &system) {
  using Real = typename S::RealType;
  return FiniteVolume(system, MUSCL<>{}, Rusanov{}, Boundaries<S>::uniform(Reflective{}, mesh),
                      SerialDecomposition<S::ndim, Real>(mesh));
}

} // namespace

TEST_CASE("ssprk2 step matches the hand computed heun update") {
  const auto U = filled(StateView<1, float>("U", 1, 1), {1});
  // Stage one: 1 + 0.5 * 1 = 1.5. Result: 0.5 * 1 + 0.5 * (1.5 + 0.5 * 2.25).
  const auto [U_new, t_new] = SSPRK2{}.step(Pointwise<Square>{}, U, 0.0f, 0.5f);
  REQUIRE_THAT(values(U_new), Approx(std::vector<float>{1.8125}));
}

TEST_CASE("ssprk2 is second order on linear decay") {
  const auto U = filled(StateView<1, float>("U", 1, 1), {1});
  const auto [U_new, t_new] = SSPRK2{}.step(Pointwise<Decay>{}, U, 0.0f, 0.5f);
  REQUIRE_THAT(values(U_new), Approx(std::vector<float>{0.625})); // 1 - dt + dt^2 / 2
}

TEST_CASE("ssprk2 calls the rhs once per stage") {
  int calls = 0;
  const auto U = filled(StateView<1, float>("U", 2, 3), {1, 1, 1, 1, 1, 1});
  static_cast<void>(SSPRK2{}.step(Pointwise<Zero>{.f = {}, .calls = &calls}, U, 0.0f, 0.1f));
  REQUIRE(calls == 2);
}

TEST_CASE("a step advances time by dt") {
  const auto U = filled(StateView<1, float>("U", 1, 3), {1, 1, 1});
  const auto [U_new, t_new] = SSPRK2{}.step(Pointwise<Decay>{}, U, 1.0f, 0.25f);
  REQUIRE(t_new == 1.25f);
}

TEST_CASE("a step leaves its input unchanged") {
  const auto U = filled(StateView<1, float>("U", 1, 2), {1, 2});
  static_cast<void>(SSPRK2{}.step(Pointwise<Decay>{}, U, 0.0f, 0.5f));
  REQUIRE(values(U) == std::vector<float>{1, 2});
}

TEST_CASE("a finite volume step on a periodic domain conserves every variable") {
  const auto mesh = CartesianMesh<2>::whole({5, 4}, {0.5, 1.0}, {0.0, 0.0}, {true, true});
  const auto rhs = finite_volume(mesh, ShallowWater<2>());
  const auto U = wet_state(5, 4);
  const auto [U_new, t_new] = SSPRK2{}.step(rhs, U, 0.0f, rhs.max_dt(U));
  REQUIRE_THAT(variable_sums(values(U_new), 3), Approx(variable_sums(values(U), 3)).margin(1e-5));
}

TEST_CASE("a finite volume step keeps a lake at rest") {
  const auto mesh = CartesianMesh<2>::whole({6, 5}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto rhs = finite_volume(mesh, ShallowWater<2, double, Bump>());
  auto U = StateView<2, double>("U", 3, 5, 6); // eta = 2, u = 0
  const auto b = rhs.static_fields().cells.b;
  const auto kernel = KOKKOS_LAMBDA(const fvkokkos::Index<2> &i) {
    CartesianMesh<2>::at(U, 0, i) = 2.0 - CartesianMesh<2>::at(b, i);
  };
  CartesianMesh<2>::for_each("lake", mesh.cell_extents(), kernel);
  const auto [U_new, t_new] = SSPRK2{}.step(rhs, U, 0.0, rhs.max_dt(U));
  REQUIRE_THAT(values(U_new), Approx(values(U)).margin(1e-12));
}
