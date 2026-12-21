#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

#include "runtime.hpp"

using fvkokkos::testing::runtime;

TEST_CASE("every rank holds a distinct index below the world size", "[ranks=any]") {
  std::vector<int> ranks(runtime().world_size());
  const int rank = runtime().rank();
  MPI_Allgather(&rank, 1, MPI_INT, ranks.data(), 1, MPI_INT, runtime().comm());
  std::vector<int> expected(runtime().world_size());
  for (int r = 0; r < runtime().world_size(); ++r) {
    expected[r] = r;
  }
  REQUIRE(ranks == expected);
}

TEST_CASE("on one node the local rank is the rank", "[ranks=any]") {
  REQUIRE(runtime().local_rank() == runtime().rank());
}
