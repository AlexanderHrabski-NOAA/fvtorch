#include <algorithm>
#include <array>
#include <concepts>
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

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::CartesianMesh;
using fvkokkos::Index;
using fvkokkos::StateView;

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

template <class View> std::vector<std::size_t> extents(const View &v) {
  std::vector<std::size_t> e(View::rank());
  for (std::size_t k = 0; k < e.size(); ++k) {
    e[k] = v.extent(k);
  }
  return e;
}

// `v` filled with `literal`, x fastest.
template <class View> View filled(View v, const std::vector<float> &literal) {
  auto h = Kokkos::create_mirror_view(v);
  std::copy(literal.begin(), literal.end(), h.data());
  Kokkos::deep_copy(v, h);
  return v;
}

template <int Offset>
concept face_stencil_reaches =
    requires(Index<1> face) { CartesianMesh<1>::face_stencil<0, 2, Offset>(face); };

} // namespace

TEMPLATE_TEST_CASE_SIG("x is the last tensor axis", "", ((int N), N), 1, 2, 3) {
  STATIC_REQUIRE(CartesianMesh<N>::axis(0) == N);
}

TEMPLATE_TEST_CASE_SIG("last direction is the first spatial axis", "", ((int N), N), 1, 2, 3) {
  STATIC_REQUIRE(CartesianMesh<N>::axis(N - 1) == 1);
}

TEST_CASE("cell centers are half a cell from the faces") {
  const auto mesh = CartesianMesh<1>::whole({3}, {0.5}, {1.0}, {false});
  const auto [x] = mesh.coords<float>();
  REQUIRE_THAT(values(x), Approx(std::vector<float>{1.25, 1.75, 2.25}));
}

TEST_CASE("coords come in physics order with x varying fastest") {
  const auto mesh = CartesianMesh<2>::whole({3, 2}, {1.0, 10.0}, {0.0, 0.0}, {false, false});
  const auto [x, y] = mesh.coords<float>();
  REQUIRE_THAT(values(x), Approx(std::vector<float>{0.5, 1.5, 2.5, 0.5, 1.5, 2.5}));
  REQUIRE_THAT(values(y), Approx(std::vector<float>{5.0, 5.0, 5.0, 15.0, 15.0, 15.0}));
}

TEST_CASE("vertices lie on the cell faces") {
  const auto mesh = CartesianMesh<1>::whole({3}, {0.5}, {1.0}, {false});
  const auto [x] = mesh.vertex_coords<float>();
  REQUIRE_THAT(values(x), Approx(std::vector<float>{1.0, 1.5, 2.0, 2.5}));
}

TEST_CASE("block vertices are global") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false}).block({2}, {2});
  const auto [x] = mesh.vertex_coords<float>();
  REQUIRE_THAT(values(x), Approx(std::vector<float>{2.0, 3.0, 4.0}));
}

TEST_CASE("vertex to cells averages the corners of each cell") {
  const auto mesh = CartesianMesh<2>::whole({2, 1}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto vertices = filled(StateView<2, float>("vertices", 1, 2, 3), // (1, ny + 1, nx + 1)
                               {0.0, 1.0, 2.0, 3.0, 4.0, 5.0});
  const auto cells = mesh.vertex_to_cells(vertices);
  REQUIRE(extents(cells) == std::vector<std::size_t>{1, 1, 2});
  REQUIRE_THAT(values(cells), Approx(std::vector<float>{2.0, 3.0}));
}

TEST_CASE("vertex to faces averages only across the face") {
  const auto mesh = CartesianMesh<2>::whole({2, 1}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto vertices = filled(StateView<2, float>("vertices", 1, 2, 3), // (1, ny + 1, nx + 1)
                               {0.0, 1.0, 2.0, 3.0, 4.0, 5.0});
  const auto faces = mesh.vertex_to_faces<0>(vertices);
  REQUIRE(extents(faces) == std::vector<std::size_t>{1, 1, 3});
  REQUIRE_THAT(values(faces), Approx(std::vector<float>{1.5, 2.5, 3.5}));
}

TEST_CASE("block coords are global") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false}).block({2}, {2});
  const auto [x] = mesh.coords<float>();
  REQUIRE_THAT(values(x), Approx(std::vector<float>{2.5, 3.5}));
}

TEST_CASE("geometry uses the requested precision") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto [x, y] = mesh.coords<double>();
  REQUIRE(values(x) == std::vector<double>{0.5, 1.5, 0.5, 1.5});
  STATIC_REQUIRE(std::same_as<decltype(mesh.cell_volume<double>()), double>);
}

TEST_CASE("cell volume is the product of the spacings") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {2.0, 3.0}, {0.0, 0.0}, {false, false});
  REQUIRE_THAT(mesh.cell_volume<float>(), WithinRel(6.0f));
}

TEST_CASE("face area is the product of the other spacings") {
  const auto mesh = CartesianMesh<2>::whole({2, 2}, {2.0, 3.0}, {0.0, 0.0}, {false, false});
  REQUIRE_THAT(mesh.face_area<float>(0), WithinRel(3.0f));
  REQUIRE_THAT(mesh.face_area<float>(1), WithinRel(2.0f));
}

TEST_CASE("face area is one in 1d") {
  const auto mesh = CartesianMesh<1>::whole({4}, {0.25}, {0.0}, {false});
  REQUIRE_THAT(mesh.face_area<float>(0), WithinRel(1.0f));
}

TEST_CASE("only the ends a block touches are physical") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false}).block({0}, {2});
  REQUIRE(mesh.physical(0, 0));
  REQUIRE_FALSE(mesh.physical(0, 1));
}

TEST_CASE("a periodic direction is never physical") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {true});
  REQUIRE_FALSE(mesh.physical(0, 0));
  REQUIRE_FALSE(mesh.physical(0, 1));
}

TEST_CASE("a block past the end of the domain is rejected") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  REQUIRE_THROWS_AS(mesh.block({3}, {2}), std::invalid_argument);
}

TEST_CASE("interior slab drops the ghost cells") {
  const auto mesh = CartesianMesh<2>::whole({4, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto padded = filled(StateView<2, float>("padded", 1, 3, 8), // (1, ny, nx + 2 * 2)
                             {0, 1, 2, 3, 4, 5, 6, 7,                //
                              0, 1, 2, 3, 4, 5, 6, 7,                //
                              0, 1, 2, 3, 4, 5, 6, 7});
  const auto row = Kokkos::subview(mesh.interior<0>(padded, 2), 0, 0, Kokkos::ALL);
  REQUIRE(values(row) == std::vector<float>{2, 3, 4, 5});
}

TEST_CASE("ghost slabs are the cells outside the interior") {
  const auto mesh = CartesianMesh<2>::whole({4, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const auto padded = filled(StateView<2, float>("padded", 1, 3, 8), // (1, ny, nx + 2 * 2)
                             {0, 1, 2, 3, 4, 5, 6, 7,                //
                              0, 1, 2, 3, 4, 5, 6, 7,                //
                              0, 1, 2, 3, 4, 5, 6, 7});
  const auto low = Kokkos::subview(mesh.ghost<0>(padded, 0, 2), 0, 0, Kokkos::ALL);
  const auto high = Kokkos::subview(mesh.ghost<0>(padded, 1, 2), 0, 0, Kokkos::ALL);
  REQUIRE(values(low) == std::vector<float>{0, 1});
  REQUIRE(values(high) == std::vector<float>{6, 7});
}

TEST_CASE("slabs along y cut the second spatial axis") {
  const auto mesh = CartesianMesh<2>::whole({4, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  const StateView<2, float> padded("padded", 1, 3 + 4, 4); // (1, ny + 2 * 2, nx)
  REQUIRE(extents(mesh.interior<1>(padded, 2)) == std::vector<std::size_t>{1, 3, 4});
  REQUIRE(extents(mesh.ghost<1>(padded, 1, 2)) == std::vector<std::size_t>{1, 2, 4});
}

TEST_CASE("edge slabs are the block cells nearest each face") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  const auto block = filled(StateView<1, float>("block", 1, 4), {0, 1, 2, 3}); // unpadded
  REQUIRE(values(mesh.edge<0>(block, 0, 2)) == std::vector<float>{0, 1});
  REQUIRE(values(mesh.edge<0>(block, 1, 2)) == std::vector<float>{2, 3});
}

TEST_CASE("an edge wider than the block is rejected") {
  const auto mesh = CartesianMesh<1>::whole({4}, {1.0}, {0.0}, {false});
  const StateView<1, float> block("block", 1, 4);
  REQUIRE_THROWS_AS(mesh.edge<0>(block, 0, 5), std::invalid_argument);
}

// With 4 cells and 2 ghosts per side, faces 0 to 4 sit between padded cells 1 to 6.
TEST_CASE("left and right cells straddle each face") {
  REQUIRE(CartesianMesh<1>::left_cells<0, 2>({0}) == Index<1>{1});
  REQUIRE(CartesianMesh<1>::right_cells<0, 2>({0}) == Index<1>{2});
  REQUIRE(CartesianMesh<1>::left_cells<0, 2>({4}) == Index<1>{5});
  REQUIRE(CartesianMesh<1>::right_cells<0, 2>({4}) == Index<1>{6});
}

TEST_CASE("face stencil counts cells outward from each face") {
  REQUIRE(CartesianMesh<1>::face_stencil<0, 2, -2>({0}) == Index<1>{0});
  REQUIRE(CartesianMesh<1>::face_stencil<0, 2, 1>({0}) == Index<1>{3});
  REQUIRE(CartesianMesh<1>::face_stencil<0, 2, -2>({4}) == Index<1>{4});
  REQUIRE(CartesianMesh<1>::face_stencil<0, 2, 1>({4}) == Index<1>{7});
}

TEST_CASE("a face stencil offset beyond the ghosts is rejected") {
  STATIC_REQUIRE(face_stencil_reaches<1>);
  STATIC_REQUIRE_FALSE(face_stencil_reaches<2>);
  STATIC_REQUIRE_FALSE(face_stencil_reaches<-3>);
}

TEST_CASE("lower and upper faces bracket each cell") {
  REQUIRE(CartesianMesh<1>::lower_faces<0>({3}) == Index<1>{3});
  REQUIRE(CartesianMesh<1>::upper_faces<0>({3}) == Index<1>{4});
}

TEST_CASE("upper faces step along their own direction only") {
  REQUIRE(CartesianMesh<2>::upper_faces<1>({2, 0}) == Index<2>{2, 1});
}

TEST_CASE("placement puts x last after the variables") {
  const CartesianMesh<2> mesh({4, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false}, {2, 1}, {2, 2});
  const auto [global_shape, offset] = mesh.placement(3);
  REQUIRE(global_shape == std::array{3, 3, 4});
  REQUIRE(offset == std::array{0, 1, 2});
}

TEST_CASE("at reads a physics order index from the reversed view axes") {
  const Kokkos::View<float ***, Kokkos::HostSpace> v("v", 1, 2, 3);
  v(0, 1, 2) = 7.0;
  REQUIRE(CartesianMesh<2>::at(v, 0, {2, 1}) == 7.0);
}

TEST_CASE("for each visits every index once in physics order") {
  const StateView<2, float> out("out", 1, 2, 3);
  const auto kernel = KOKKOS_LAMBDA(const Index<2> &i) {
    CartesianMesh<2>::at(out, 0, i) += static_cast<float>(i[0] + 10 * i[1]);
  };
  CartesianMesh<2>::for_each("test", {3, 2}, kernel);
  REQUIRE(values(out) == std::vector<float>{0, 1, 2, 10, 11, 12});
}

TEST_CASE("variable drops the leading axis and keeps the spatial ones") {
  const auto U = filled(StateView<2, float>("U", 2, 1, 2), {0, 1, 2, 3}); // (nvar, ny, nx)
  const auto u = CartesianMesh<2>::variable(U, 1);
  REQUIRE(extents(u) == std::vector<std::size_t>{1, 2});
  REQUIRE(values(u) == std::vector<float>{2, 3});
}

TEST_CASE("for each direction visits the directions in physics order") {
  std::vector<int> visited;
  fvkokkos::for_each_direction<3>([&](auto d) { visited.push_back(decltype(d)::value); });
  REQUIRE(visited == std::vector<int>{0, 1, 2});
}
