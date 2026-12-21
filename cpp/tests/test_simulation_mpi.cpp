#include <Kokkos_Core.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/initial.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/simulation.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "fvkokkos/time.hpp"
#include "runtime.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using fvkokkos::Boundaries;
using fvkokkos::CartesianDecomposition;
using fvkokkos::CartesianMesh;
using fvkokkos::create_simulation;
using fvkokkos::DamBreak;
using fvkokkos::MUSCL;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::SSPRK2;
using fvkokkos::testing::runtime;
using fvkokkos::testing::values;

TEST_CASE("two ranks reproduce the serial run", "[ranks=2]") {
  const auto domain = CartesianMesh<1>::whole({8}, {1.0}, {0.0}, {false});
  const ShallowWater<1> system;
  const DamBreak<0> initial(3.0, {2.0, 1.0});
  const auto boundaries = Boundaries<ShallowWater<1>>::uniform(Reflective{}, domain);
  auto serial = create_simulation(SerialDecomposition<1>(domain), system, MUSCL<>{}, Rusanov{},
                                  boundaries, SSPRK2{}, initial);
  auto split = create_simulation(CartesianDecomposition<1>::create(runtime(), domain), system,
                                 MUSCL<>{}, Rusanov{}, boundaries, SSPRK2{}, initial);
  REQUIRE(serial.advance(0.5) == split.advance(0.5));
  // Two blocks of four cells.
  const auto cells = Kokkos::pair(4 * runtime().rank(), (4 * runtime().rank()) + 4);
  REQUIRE_THAT(values(split.U()), Approx(values(Kokkos::subview(serial.U(), Kokkos::ALL, cells))));
}
