#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::CartesianMesh;
using fvkokkos::ShallowWater;

namespace {

template <class View, std::size_t... K> auto contiguous(const View &v, std::index_sequence<K...>) {
  using Contiguous =
      Kokkos::View<typename View::non_const_data_type, Kokkos::LayoutRight, fvkokkos::MemorySpace>;
  Contiguous c("contiguous", v.extent(K)...);
  Kokkos::deep_copy(c, v);
  return c;
}

// Host copy of a View's values, x fastest, whether or not the View is a strided subview.
template <class View> std::vector<typename View::non_const_value_type> values(const View &v) {
  const auto h = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, contiguous(v, std::make_index_sequence<View::rank()>{}));
  return {h.data(), h.data() + h.size()};
}

template <class T, std::size_t N> std::vector<T> values(const Kokkos::Array<T, N> &a) {
  return {a.data(), a.data() + N};
}

struct BottomIsX {
  KOKKOS_INLINE_FUNCTION float operator()(const Kokkos::Array<float, 1> &x) const { return x[0]; }
};

struct BottomIsY {
  KOKKOS_INLINE_FUNCTION float operator()(const Kokkos::Array<float, 2> &x) const { return x[1]; }
};

template <class S, class M>
concept accepts_mesh = requires(const S &system, const M &mesh) { system.static_fields(mesh); };

} // namespace

TEMPLATE_TEST_CASE_SIG("nvar is one more than ndim", "", ((int N), N), 1, 2, 3) {
  STATIC_REQUIRE(ShallowWater<N>::nvar == N + 1);
}

TEST_CASE("primitive holds surface elevation and velocity") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U{2.0, 3.0}; // h, hu
  REQUIRE_THAT(values(system.to_primitive(U, {0.5})), Approx(std::vector<float>{2.5, 1.5}));
}

TEST_CASE("conservative depth is surface minus bottom") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State W{2.5, 1.5}; // eta, u
  REQUIRE_THAT(values(system.to_conservative(W, {0.5})), Approx(std::vector<float>{2.0, 3.0}));
}

TEST_CASE("x flux carries momentum and pressure") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U{2.0, 6.0}; // h = 2, u = 3
  REQUIRE_THAT(values(system.flux<0>(U)), Approx(std::vector<float>{6.0, 38.0}));
}

TEST_CASE("y flux puts pressure only in the y momentum") {
  const ShallowWater<2> system(10.0);
  const ShallowWater<2>::State U{2.0, 2.0, 6.0}; // h = 2, u = 1, v = 3
  REQUIRE_THAT(values(system.flux<1>(U)), Approx(std::vector<float>{6.0, 6.0, 38.0}));
}

TEST_CASE("max wave speed adds celerity to flow speed") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U{0.4, -1.2}; // h = 0.4, u = -3
  REQUIRE_THAT(system.max_wave_speed<0>(U), WithinRel(5.0f));
}

TEST_CASE("reflection flips only the normal velocity") {
  STATIC_REQUIRE(ShallowWater<2>::reflection_sign<1>(0) == 1.0f);
  STATIC_REQUIRE(ShallowWater<2>::reflection_sign<1>(1) == 1.0f);
  STATIC_REQUIRE(ShallowWater<2>::reflection_sign<1>(2) == -1.0f);
}

TEST_CASE("bottom is sampled at vertices and averaged to cells and faces") {
  const ShallowWater<1, float, BottomIsX> system(10.0);
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto fields = system.static_fields(mesh);
  REQUIRE_THAT(values(fields.cells.b), Approx(std::vector<float>{0.5, 1.5}));
  REQUIRE_THAT(values(fields.faces[0].b), Approx(std::vector<float>{0.0, 1.0, 2.0}));
}

TEST_CASE("bottom receives coordinates in physics order") {
  const ShallowWater<2, float, BottomIsY> system(10.0);
  const auto mesh = CartesianMesh<2>::whole({2, 1}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto fields = system.static_fields(mesh);
  // y faces: 2 along x by 2 along y, x fastest.
  REQUIRE_THAT(values(fields.faces[1].b), Approx(std::vector<float>{0.0, 0.0, 1.0, 1.0}));
}

TEST_CASE("the default bottom is flat") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto fields = ShallowWater<1>().static_fields(mesh);
  REQUIRE(values(fields.faces[0].b) == std::vector<float>{0.0, 0.0, 0.0});
}

TEST_CASE("slope source pushes water downhill") {
  const ShallowWater<1> system(10.0);
  // Lake at rest, eta = 3, over a bottom rising from 0 to 1 across one cell.
  const ShallowWater<1>::State U_lower{3.0, 0.0};
  const ShallowWater<1>::State U_upper{2.0, 0.0};
  const auto S = system.source<0>(U_lower, U_upper, {0.0}, {1.0}, 1.0);
  REQUIRE_THAT(values(S), Approx(std::vector<float>{0.0, -25.0}));
}

TEST_CASE("source cancels the pressure flux of a lake at rest") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U_lower{3.0, 0.0};
  const ShallowWater<1>::State U_upper{2.0, 0.0};
  const auto S = system.source<0>(U_lower, U_upper, {0.0}, {1.0}, 1.0);
  REQUIRE(S[1] == system.flux<0>(U_upper)[1] - system.flux<0>(U_lower)[1]);
}

TEST_CASE("y slope source acts only on the y momentum") {
  const ShallowWater<2> system(10.0);
  const ShallowWater<2>::State U_lower{3.0, 0.0, 0.0};
  const ShallowWater<2>::State U_upper{2.0, 0.0, 0.0};
  const auto S = system.source<1>(U_lower, U_upper, {0.0}, {1.0}, 1.0);
  REQUIRE_THAT(values(S), Approx(std::vector<float>{0.0, 0.0, -25.0}));
}

TEST_CASE("non-positive gravity is rejected") {
  REQUIRE_THROWS_AS(ShallowWater<1>(0.0), std::invalid_argument);
}

TEST_CASE("a mesh of another dimension is rejected") {
  STATIC_REQUIRE(accepts_mesh<ShallowWater<2>, CartesianMesh<2>>);
  STATIC_REQUIRE_FALSE(accepts_mesh<ShallowWater<2>, CartesianMesh<1>>);
}
