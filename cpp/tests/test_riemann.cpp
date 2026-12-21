#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/riemann.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using fvkokkos::Rusanov;
using fvkokkos::ShallowWater;
using fvkokkos::testing::values;

TEST_CASE("equal states give the physical flux") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U{2.0, 6.0}; // h = 2, u = 3
  const auto F = Rusanov{}.flux<0>(system, U, U);
  REQUIRE_THAT(values(F), Approx(std::vector<float>{6.0, 38.0}));
}

TEST_CASE("rusanov flux averages and adds dissipation at the faster speed") {
  const ShallowWater<1> system(10.0);
  // Still water; wave speeds sqrt(g h) are 4 on the left and 2 on the right.
  const ShallowWater<1>::State U_left{1.6, 0.0};
  const ShallowWater<1>::State U_right{0.4, 0.0};
  const auto F = Rusanov{}.flux<0>(system, U_left, U_right);
  REQUIRE_THAT(values(F), Approx(std::vector<float>{2.4, 6.8}));
}

TEST_CASE("dissipation uses the right speed when it is faster") {
  const ShallowWater<1> system(10.0);
  const ShallowWater<1>::State U_left{0.4, 0.0};
  const ShallowWater<1>::State U_right{1.6, 0.0};
  const auto F = Rusanov{}.flux<0>(system, U_left, U_right);
  REQUIRE_THAT(values(F), Approx(std::vector<float>{-2.4, 6.8}));
}

TEST_CASE("y flux uses the y velocity for the wave speed") {
  const ShallowWater<2> system(10.0);
  // u = 1, v = 0 on both sides: the y speed is sqrt(g h), the x speed one more.
  const ShallowWater<2>::State U_left{1.6, 1.6, 0.0};
  const ShallowWater<2>::State U_right{0.4, 0.4, 0.0};
  const auto F = Rusanov{}.flux<1>(system, U_left, U_right);
  REQUIRE_THAT(values(F), Approx(std::vector<float>{2.4, 2.4, 6.8}));
}
