#include <vector>

#include <Kokkos_Core.hpp>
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
#include "runtime.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::Boundaries;
using fvkokkos::CartesianDecomposition;
using fvkokkos::CartesianMesh;
using fvkokkos::FiniteVolume;
using fvkokkos::MUSCL;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::StateView;
using fvkokkos::testing::filled;
using fvkokkos::testing::runtime;
using fvkokkos::testing::values;

TEST_CASE("two ranks give the serial tendency and time step", "[ranks=2]") {
  const auto domain = CartesianMesh<1>::whole({8}, {1.0}, {0.0}, {true});
  const ShallowWater<1> system;
  const auto boundaries = Boundaries<ShallowWater<1>>::uniform(Reflective{}, domain);
  const auto U = filled(StateView<1, float>("U", 2, 8), {1.0, 2.0, 1.5, 3.0, 1.0, 2.5, 2.0, 1.0,
                                                         0.1, -0.3, 0.0, 0.4, 0.2, -0.1, 0.0, 0.3});
  const FiniteVolume serial(system, MUSCL<>{}, Rusanov{}, boundaries,
                            SerialDecomposition<1>(domain));
  const FiniteVolume split(system, MUSCL<>{}, Rusanov{}, boundaries,
                           CartesianDecomposition<1>::create(runtime(), domain));
  // Two blocks of four cells.
  const auto cells = Kokkos::pair(4 * runtime().rank(), (4 * runtime().rank()) + 4);
  const auto block = Kokkos::subview(U, Kokkos::ALL, cells);
  const StateView<1, float> mine("block", 2, 4);
  Kokkos::deep_copy(mine, block);
  REQUIRE_THAT(values(split(mine)), Approx(values(Kokkos::subview(serial(U), Kokkos::ALL, cells))));
  REQUIRE_THAT(split.max_dt(mine), WithinRel(serial.max_dt(U)));
}
