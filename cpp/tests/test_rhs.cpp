#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::Boundaries;
using fvkokkos::CartesianMesh;
using fvkokkos::FiniteVolume;
using fvkokkos::MUSCL;
using fvkokkos::PiecewiseConstant;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;

namespace {

// Bottom elevation -x.
struct Downhill {
  template <class Real, std::size_t N>
  KOKKOS_INLINE_FUNCTION Real operator()(const Kokkos::Array<Real, N> &x) const {
    return -x[0];
  }
};

// A Gaussian bump of height 0.5 centered at (3, 2).
struct Bump {
  KOKKOS_INLINE_FUNCTION double operator()(const Kokkos::Array<double, 2> &x) const {
    return 0.5 * Kokkos::exp(-((x[0] - 3) * (x[0] - 3)) - ((x[1] - 2) * (x[1] - 2)));
  }
};

// Finite volume with Rusanov fluxes and reflective walls on a serial block.
template <class S, class R = MUSCL<>>
auto finite_volume(const CartesianMesh<S::ndim> &mesh, const S &system,
                   const R &reconstruction = R{}, double cfl = 0.4) {
  using Real = typename S::RealType;
  return FiniteVolume(system, reconstruction, Rusanov{}, Boundaries<S>::uniform(Reflective{}, mesh),
                      SerialDecomposition<S::ndim, Real>(mesh), cfl);
}

// Shallow water with depth in [0.5, 1.5) and momenta in [-0.5, 0.5), from a golden-ratio
// sequence: irregular, but the same on every run.
StateView<2, float> wet_state(std::size_t nx, std::size_t ny) {
  std::vector<float> U(3 * nx * ny);
  for (std::size_t k = 0; k < U.size(); ++k) {
    const double fraction = std::fmod(static_cast<double>(k) * 0.6180339887, 1.0);
    U[k] = static_cast<float>((k < nx * ny ? 1.0 : 0.0) + fraction - 0.5);
  }
  return filled(StateView<2, float>("U", 3, ny, nx), U);
}

// Sum over the cells of each variable of a host copy, extents (nvar, *spatial).
std::vector<float> variable_sums(const std::vector<float> &U, std::size_t nvar) {
  const std::size_t cells = U.size() / nvar;
  std::vector<float> sums(nvar, 0.0f);
  for (std::size_t k = 0; k < U.size(); ++k) {
    sums[k / cells] += U[k];
  }
  return sums;
}

// Swaps x and y of a 2D shallow-water state on n by n cells: transposes each variable and
// swaps the two momenta.
std::vector<float> swap_x_and_y(const std::vector<float> &U, std::size_t n) {
  const std::size_t cells = n * n;
  const std::array<std::size_t, 3> from{0, 2, 1};
  std::vector<float> swapped(U.size());
  for (std::size_t var = 0; var < 3; ++var) {
    for (std::size_t y = 0; y < n; ++y) {
      for (std::size_t x = 0; x < n; ++x) {
        swapped[(var * cells) + (y * n) + x] = U[(from[var] * cells) + (x * n) + y];
      }
    }
  }
  return swapped;
}

template <int N> CartesianMesh<N> periodic_box() {
  std::array<int, N> shape{};
  std::array<double, N> dx{};
  const std::array<double, N> origin{};
  std::array<bool, N> periodic{};
  for (int d = 0; d < N; ++d) {
    shape[d] = 3 + d;
    dx[d] = 1.0;
    periodic[d] = true;
  }
  return CartesianMesh<N>::whole(shape, dx, origin, periodic);
}

} // namespace

TEST_CASE("piecewise constant tendency matches hand computed rusanov fluxes") {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {true});
  const auto fv = finite_volume(mesh, ShallowWater<1>(1.0), PiecewiseConstant{});
  const auto U = filled(StateView<1, float>("U", 2, 3), {1, 4, 1, 0, 0, 0});
  // Face fluxes from left to right: (0, 0.5), (-3, 4.25), (3, 4.25), (0, 0.5).
  REQUIRE_THAT(values(fv(U)), Approx(std::vector<float>{3, -6, 3, -3.75, 0, 3.75}));
}

TEST_CASE("slope source uses the depths inside each cell") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto fv = finite_volume(mesh, ShallowWater<1, float, Downhill>(1.0), PiecewiseConstant{});
  const auto U = filled(StateView<1, float>("U", 2, 2), {3.5, 1.5, 0, 0}); // eta = (3, 0)
  // Face depths: 3 | 4, 1 | 2. Fluxes (0, 4.5), (3, 4.25), (0, 2); sources 3.5, 1.5.
  REQUIRE_THAT(values(fv(U)), Approx(std::vector<float>{-3, 3, 3.75, 3.75}));
}

TEMPLATE_TEST_CASE_SIG("a uniform state has zero tendency", "", ((int N), N), 1, 2, 3) {
  const auto mesh = periodic_box<N>();
  auto U = CartesianMesh<N>::template state_view<float>("U", N + 1, mesh.cell_extents());
  Kokkos::deep_copy(U, 0.5f);
  Kokkos::deep_copy(CartesianMesh<N>::variable(U, 0), 2.0f);
  const auto dUdt = values(finite_volume(mesh, ShallowWater<N>())(U));
  REQUIRE_THAT(dUdt, Approx(std::vector<float>(dUdt.size(), 0.0f)).margin(1e-6));
}

TEST_CASE("lake at rest over a bump stays at rest") {
  const auto mesh = CartesianMesh<2>::whole({6, 5}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto fv = finite_volume(mesh, ShallowWater<2, double, Bump>());
  auto U = StateView<2, double>("U", 3, 5, 6); // eta = 2, u = 0
  const auto b = fv.static_fields().cells.b;
  const auto kernel = KOKKOS_LAMBDA(const fvkokkos::Index<2> &i) {
    CartesianMesh<2>::at(U, 0, i) = 2.0 - CartesianMesh<2>::at(b, i);
  };
  CartesianMesh<2>::for_each("lake", mesh.cell_extents(), kernel);
  REQUIRE_THAT(values(fv(U)), Approx(std::vector<double>(90, 0.0)).margin(1e-12));
}

TEST_CASE("periodic tendency conserves every variable") {
  const auto mesh = CartesianMesh<2>::whole({5, 4}, {0.5, 1.0}, {0.0, 0.0}, {true, true});
  const auto dUdt = values(finite_volume(mesh, ShallowWater<2>())(wet_state(5, 4)));
  REQUIRE_THAT(variable_sums(dUdt, 3), Approx(std::vector<float>{0, 0, 0}).margin(1e-5));
}

TEST_CASE("reflective walls conserve mass") {
  const auto mesh = CartesianMesh<2>::whole({5, 4}, {0.5, 1.0}, {0.0, 0.0}, {false, false});
  const auto dUdt = values(finite_volume(mesh, ShallowWater<2>())(wet_state(5, 4)));
  REQUIRE_THAT(variable_sums(dUdt, 3)[0], Catch::Matchers::WithinAbs(0.0, 1e-5));
}

TEST_CASE("a y profile gives the transposed x tendency") {
  const auto mesh = CartesianMesh<2>::whole({4, 4}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto fv = finite_volume(mesh, ShallowWater<2>());
  // h = (1, 2, 3, 1.5) and hu = (0.5, -1, 0.2, 0) along x, the same on every row.
  const std::vector<float> U_x{1,   2,  3,   1.5, 1,   2,  3,   1.5, 1,   2,  3,   1.5,
                               1,   2,  3,   1.5, 0.5, -1, 0.2, 0,   0.5, -1, 0.2, 0,
                               0.5, -1, 0.2, 0,   0.5, -1, 0.2, 0,   0,   0,  0,   0,
                               0,   0,  0,   0,   0,   0,  0,   0,   0,   0,  0,   0};
  const auto dUdt_x = values(fv(filled(StateView<2, float>("U_x", 3, 4, 4), U_x)));
  const auto dUdt_y = values(fv(filled(StateView<2, float>("U_y", 3, 4, 4), swap_x_and_y(U_x, 4))));
  REQUIRE_THAT(dUdt_y, Approx(swap_x_and_y(dUdt_x, 4)));
}

TEST_CASE("max dt in 1d is cfl over wave speed per width") {
  const auto mesh = CartesianMesh<1>::whole({2}, {0.5}, {0.0}, {false});
  const auto fv = finite_volume(mesh, ShallowWater<1>(1.0), MUSCL<>{}, 0.5);
  const auto U = filled(StateView<1, float>("U", 2, 2), {1, 1, 1, 0}); // wave speeds 2 and 1
  REQUIRE_THAT(fv.max_dt(U), WithinRel(0.125f));
}

TEST_CASE("max dt sums the rates of every direction") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {0.5, 1.0}, {0.0, 0.0}, {false, false});
  const auto fv = finite_volume(mesh, ShallowWater<2>(1.0), MUSCL<>{}, 0.6);
  // Celerity 1, at rest.
  const auto U = filled(StateView<2, float>("U", 3, 2, 2), {1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0});
  REQUIRE_THAT(fv.max_dt(U), WithinRel(0.2f));
}

TEST_CASE("a non-positive courant number is rejected") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  REQUIRE_THROWS_AS(finite_volume(mesh, ShallowWater<1>(), MUSCL<>{}, 0.0), std::invalid_argument);
}
