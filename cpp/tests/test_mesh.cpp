#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::CartesianMesh;
using fvkokkos::FieldView;
using fvkokkos::Index;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::values;

namespace {

template <class View> std::vector<std::size_t> extents(const View &v) {
  std::vector<std::size_t> e(View::rank());
  for (std::size_t k = 0; k < e.size(); ++k) {
    e[k] = v.extent(k);
  }
  return e;
}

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

TEST_CASE("each row starts at x = 0, with y fastest among the rows") {
  // Extents (nvar, nz, ny, nx).
  const StateView<3, float> v("v", 2, 2, 3, 2);
  const auto start = CartesianMesh<3>::rows<2>(v, 4); // z = 1, y = 1
  REQUIRE(start[0] == &v(0, 1, 1, 0));
  REQUIRE(start[1] == &v(1, 1, 1, 0));
}

TEST_CASE("the only row of a 1D array starts at its first cell") {
  const StateView<1, float> v("v", 2, 4);
  const auto start = CartesianMesh<1>::rows<2>(v, 0);
  REQUIRE(start[1] == &v(1, 0));
}

TEST_CASE("the row of a field starts at x = 0") {
  const FieldView<2, float> v("v", 3, 4);
  REQUIRE(CartesianMesh<2>::row(v, 2) == &v(2, 0));
}

TEST_CASE("strides step to the next cell along each direction") {
  const StateView<3, float> v("v", 1, 5, 4, 3);
  REQUIRE(CartesianMesh<3>::stride<0>(v) == 1);
  REQUIRE(CartesianMesh<3>::stride<1>(v) == 3);
  REQUIRE(CartesianMesh<3>::stride<2>(v) == 12);
}

TEST_CASE("row loops visit every cell of a block once") {
  const StateView<3, float> v("v", 1, 2, 2, 3);
  const auto kernel = KOKKOS_LAMBDA(const CartesianMesh<3>::RowTeam &team, int r) {
    const auto p = CartesianMesh<3>::rows<1>(v, r);
    CartesianMesh<3>::row_loop(team, 3, [=](int i) { p[0][i] += static_cast<float>(10 * r + i); });
  };
  CartesianMesh<3>::for_each_row("visit", {3, 2, 2}, kernel);
  REQUIRE(values(v) == std::vector<float>{0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32});
}

TEST_CASE("lower and upper faces bracket each cell") {
  REQUIRE(CartesianMesh<1>::lower_faces<0>({3}) == Index<1>{3});
  REQUIRE(CartesianMesh<1>::upper_faces<0>({3}) == Index<1>{4});
}

TEST_CASE("upper faces step along their own direction only") {
  REQUIRE(CartesianMesh<2>::upper_faces<1>({2, 0}) == Index<2>{2, 1});
}

TEST_CASE("ghost extents have ng cells along d and the block elsewhere") {
  const auto mesh =
      CartesianMesh<3>::whole({3, 4, 5}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, {false, false, false});
  REQUIRE(mesh.ghost_extents<1>(2) == Index<3>{3, 2, 5});
}

// With 3 cells and 2 ghosts per side, the low slab holds cells -2, -1 and the high one 3, 4.
TEST_CASE("mirror cells reflect each ghost across its face") {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {false});
  REQUIRE(mesh.mirror_cells<0>({0}, 0, 2) == Index<1>{1});
  REQUIRE(mesh.mirror_cells<0>({1}, 0, 2) == Index<1>{0});
  REQUIRE(mesh.mirror_cells<0>({0}, 1, 2) == Index<1>{2});
  REQUIRE(mesh.mirror_cells<0>({1}, 1, 2) == Index<1>{1});
}

TEST_CASE("edge cells are the block cells next to each face") {
  const auto mesh = CartesianMesh<2>::whole({2, 3}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  REQUIRE(mesh.edge_cells<1>({1, 1}, 0) == Index<2>{1, 0});
  REQUIRE(mesh.edge_cells<1>({1, 1}, 1) == Index<2>{1, 2});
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
