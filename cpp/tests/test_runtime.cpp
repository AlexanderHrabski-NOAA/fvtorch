#include <catch2/catch_test_macros.hpp>

#include "runtime.hpp"

using fvkokkos::testing::runtime;

TEST_CASE("a single process is rank 0 of 1") {
  REQUIRE(runtime().rank() == 0);
  REQUIRE(runtime().world_size() == 1);
  REQUIRE(runtime().local_rank() == 0);
}
