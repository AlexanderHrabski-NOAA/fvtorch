#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/runtime.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using fvkokkos::CartesianMesh;
using fvkokkos::ConstStateView;
using fvkokkos::Index;
using fvkokkos::Minmod;
using fvkokkos::MUSCL;
using fvkokkos::PiecewiseConstant;
using fvkokkos::StateView;
using fvkokkos::Stencil;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;

namespace {

// Left and right states on every face normal to D, computed in a kernel as the RHS does.
template <int D, int Nvar, class R, class M>
std::pair<StateView<M::ndim, float>, StateView<M::ndim, float>>
face_states(const R &reconstruction, const M &mesh, const ConstStateView<M::ndim, float> &W) {
  const auto extents = mesh.template face_extents<D>();
  const auto left = M::template state_view<float>("left", Nvar, extents);
  const auto right = M::template state_view<float>("right", Nvar, extents);
  const int nx = extents[0];
  const auto s = M::template stride<D>(W);
  const auto kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<M::ndim> &row) {
    const auto w = M::template rows<Nvar>(W, row);
    const auto l = M::template rows<Nvar>(left, row);
    const auto h = M::template rows<Nvar>(right, row);
    Kokkos::parallel_for(Kokkos::TeamVectorRange(team, nx), [=](int i) {
      for (int var = 0; var < Nvar; ++var) {
        Stencil<float, R::ng> stencil{};
        for (int k = 0; k < 2 * R::ng; ++k) {
          stencil[k] = w[var][i + k * s];
        }
        const auto values = reconstruction.interface_states(stencil);
        l[var][i] = values.left;
        h[var][i] = values.right;
      }
    });
  };
  M::for_each_row("face_states", extents, kernel);
  return {left, right};
}

struct ZeroSlope {
  template <class Real> KOKKOS_INLINE_FUNCTION Real operator()(Real /*a*/, Real /*b*/) const {
    return Real(0);
  }
};

} // namespace

TEST_CASE("minmod takes the smaller difference when signs agree") {
  REQUIRE(Minmod{}(1.0f, 2.0f) == 1.0f);
  REQUIRE(Minmod{}(-3.0f, -1.0f) == -1.0f);
}

TEST_CASE("minmod is zero where the differences change sign") {
  REQUIRE(Minmod{}(1.0f, -2.0f) == 0.0f);
  REQUIRE(Minmod{}(-2.0f, 3.0f) == 0.0f);
  REQUIRE(Minmod{}(0.0f, 4.0f) == 0.0f);
}

TEST_CASE("piecewise constant face states are the adjacent cell values") {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {false});
  const auto W = filled(StateView<1, float>("W", 1, 5), {0, 1, 2, 3, 4}); // 1 ghost per side
  const auto [W_left, W_right] = face_states<0, 1>(PiecewiseConstant{}, mesh, W);
  REQUIRE(values(W_left) == std::vector<float>{0, 1, 2, 3});
  REQUIRE(values(W_right) == std::vector<float>{1, 2, 3, 4});
}

TEST_CASE("muscl reproduces a linear profile exactly") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto W = filled(StateView<1, float>("W", 1, 6), {0, 1, 2, 3, 4, 5}); // 2 ghosts per side
  const auto [W_left, W_right] = face_states<0, 1>(MUSCL<>{}, mesh, W);
  REQUIRE_THAT(values(W_left), Approx(std::vector<float>{1.5, 2.5, 3.5}));
  REQUIRE_THAT(values(W_right), Approx(std::vector<float>{1.5, 2.5, 3.5}));
}

TEST_CASE("muscl flattens the slope at an extremum") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto W = filled(StateView<1, float>("W", 1, 6), {0, 0, 1, 0, 0, 0});
  const auto [W_left, W_right] = face_states<0, 1>(MUSCL<>{}, mesh, W);
  REQUIRE_THAT(values(W_left), Approx(std::vector<float>{0, 1, 0}));
  REQUIRE_THAT(values(W_right), Approx(std::vector<float>{1, 0, 0}));
}

TEST_CASE("muscl limits the slope to the gentler side") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto W = filled(StateView<1, float>("W", 1, 6), {0, 1, 3, 6, 10, 15});
  const auto [W_left, W_right] = face_states<0, 1>(MUSCL<>{}, mesh, W);
  REQUIRE_THAT(values(W_left), Approx(std::vector<float>{1.5, 4.0, 7.5}));
  REQUIRE_THAT(values(W_right), Approx(std::vector<float>{2.0, 4.5, 8.0}));
}

TEST_CASE("muscl reconstructs along y without mixing in x") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  // W = 10 y + x on (nvar, ny + 2 ghosts per side, nx).
  const auto W =
      filled(StateView<2, float>("W", 1, 6, 2), {0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51});
  const auto [W_left, W_right] = face_states<1, 1>(MUSCL<>{}, mesh, W);
  REQUIRE_THAT(values(W_left), Approx(std::vector<float>{15, 16, 25, 26, 35, 36}));
}

TEST_CASE("muscl reconstructs each variable from its own values") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  // Variable 0 is linear, variable 1 has an extremum.
  const auto W = filled(StateView<1, float>("W", 2, 6), {0, 1, 2, 3, 4, 5, 0, 0, 1, 0, 0, 0});
  const auto [W_left, W_right] = face_states<0, 2>(MUSCL<>{}, mesh, W);
  REQUIRE_THAT(values(W_left), Approx(std::vector<float>{1.5, 2.5, 3.5, 0, 1, 0}));
  REQUIRE_THAT(values(W_right), Approx(std::vector<float>{1.5, 2.5, 3.5, 1, 0, 0}));
}

TEST_CASE("a zero limiter reduces muscl to piecewise constant") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto W = filled(StateView<1, float>("W", 1, 6), {0, 1, 3, 6, 10, 15});
  const auto [W_left, W_right] = face_states<0, 1>(MUSCL<ZeroSlope>{}, mesh, W);
  REQUIRE(values(W_left) == std::vector<float>{1, 3, 6});
  REQUIRE(values(W_right) == std::vector<float>{3, 6, 10});
}
