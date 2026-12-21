#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "files.hpp"
#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/initial.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/output.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/simulation.hpp"
#include "fvkokkos/systems/shallow_water.hpp"
#include "fvkokkos/time.hpp"
#include "runtime.hpp"
#include "states.hpp"
#include "views.hpp"

using Catch::Matchers::Approx;
using Catch::Matchers::WithinRel;
using fvkokkos::Boundaries;
using fvkokkos::CartesianMesh;
using fvkokkos::Checkpoints;
using fvkokkos::create_simulation;
using fvkokkos::DamBreak;
using fvkokkos::FiniteVolume;
using fvkokkos::LakeAtRest;
using fvkokkos::MUSCL;
using fvkokkos::Reflective;
using fvkokkos::Rusanov;
using fvkokkos::SerialDecomposition;
using fvkokkos::ShallowWater;
using fvkokkos::Simulation;
using fvkokkos::SSPRK2;
using fvkokkos::StateView;
using fvkokkos::testing::Bump;
using fvkokkos::testing::filled;
using fvkokkos::testing::floats;
using fvkokkos::testing::runtime;
using fvkokkos::testing::scratch_directory;
using fvkokkos::testing::values;
using fvkokkos::testing::variable_sums;

namespace {

// Bottom elevation x.
struct Uphill {
  template <class Real, std::size_t N>
  KOKKOS_INLINE_FUNCTION Real operator()(const Kokkos::Array<Real, N> &x) const {
    return x[0];
  }
};

// Serial MUSCL, Rusanov and SSPRK2 simulation with reflective walls.
template <class S, class IC>
auto simulate(const CartesianMesh<S::ndim> &mesh, const S &system, const IC &initial,
              double cfl = 0.4, std::optional<Checkpoints> output = {}) {
  using Real = typename S::RealType;
  return create_simulation(SerialDecomposition<S::ndim, Real>(mesh), system, MUSCL<>{}, Rusanov{},
                           Boundaries<S>::uniform(Reflective{}, mesh), SSPRK2{}, initial, cfl, 0.0,
                           std::move(output));
}

// Celerity 1 at rest on three periodic cells of width 1, so every full step at cfl 0.5 is 0.5.
auto still_ring(std::optional<Checkpoints> output = {}) {
  const auto mesh = CartesianMesh<1>::whole({3}, {1.0}, {0.0}, {true});
  return simulate(mesh, ShallowWater<1>(1.0), LakeAtRest(1.0), 0.5, std::move(output));
}

// The times of every frame in `directory`, in order.
std::vector<float> frame_times(const std::filesystem::path &directory) {
  std::vector<std::filesystem::path> frames;
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().filename().string().starts_with("frame_")) {
      frames.push_back(entry.path());
    }
  }
  std::ranges::sort(frames);
  std::vector<float> times;
  times.reserve(frames.size());
  for (const auto &frame : frames) {
    times.push_back(floats(frame / "t.bin").at(0));
  }
  return times;
}

} // namespace

TEST_CASE("create starts from the initial condition at time zero") {
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  const auto simulation = simulate(mesh, ShallowWater<1, float, Uphill>(), LakeAtRest(3.0));
  // The bottom is 0.5 and 1.5 at the cell centers.
  REQUIRE(values(simulation.U()) == std::vector<float>{2.5, 1.5, 0, 0});
  REQUIRE(simulation.t() == 0.0f);
}

TEST_CASE("a step advances time by the ssp scaled cfl step") {
  const auto mesh = CartesianMesh<1>::whole({2}, {0.5}, {0.0}, {false});
  const ShallowWater<1> system(1.0);
  const FiniteVolume rhs(system, MUSCL<>{}, Rusanov{},
                         Boundaries<ShallowWater<1>>::uniform(Reflective{}, mesh),
                         SerialDecomposition<1>(mesh), 0.5);
  const auto U = filled(StateView<1, float>("U", 2, 2), {1, 1, 1, 0}); // wave speeds 2 and 1
  Simulation simulation(rhs, SSPRK2{}, mesh, U, 1.0f);
  simulation.step();
  REQUIRE_THAT(simulation.t(), WithinRel(1.125f));
}

TEST_CASE("advance stops exactly at the end time") {
  auto simulation = still_ring();
  simulation.advance(1.25);
  REQUIRE(simulation.t() == 1.25f);
}

TEST_CASE("advance returns the number of steps taken") {
  // Steps of 0.5, 0.5 and 0.25.
  REQUIRE(still_ring().advance(1.25) == 3);
}

TEST_CASE("advance past the end time takes no step") {
  auto simulation = still_ring();
  simulation.advance(1.25);
  REQUIRE(simulation.advance(1.0) == 0);
}

TEST_CASE("a lake at rest stays at rest through a run") {
  const auto mesh = CartesianMesh<2>::whole({6, 5}, {1.0, 1.0}, {0.0, 0.0}, {false, false});
  auto simulation = simulate(mesh, ShallowWater<2, double, Bump>(), LakeAtRest(2.0));
  const auto U0 = values(simulation.U());
  simulation.advance(0.5);
  REQUIRE_THAT(values(simulation.U()), Approx(U0).margin(1e-12));
}

TEST_CASE("a periodic dam break conserves every variable") {
  const auto mesh = CartesianMesh<2>::whole({5, 4}, {0.5, 1.0}, {0.0, 0.0}, {true, true});
  auto simulation = simulate(mesh, ShallowWater<2>(), DamBreak<0>(1.25, {2.0, 1.0}));
  const auto totals = variable_sums(values(simulation.U()), 3);
  simulation.advance(0.5);
  REQUIRE_THAT(variable_sums(values(simulation.U()), 3), Approx(totals).margin(1e-5));
}

TEST_CASE("advance writes a frame at every output time") {
  const auto directory = scratch_directory("every_output_time");
  auto simulation = still_ring(Checkpoints(runtime(), directory, 0.25));
  simulation.advance(0.5);
  REQUIRE(frame_times(directory) == std::vector<float>{0.0, 0.25, 0.5});
}

TEST_CASE("advance shortens steps to land on output times") {
  // Full steps are 0.5; landing on frames 0.3, 0.6, 0.9, then 1.0 takes four steps, not two.
  const auto directory = scratch_directory("shortened_steps");
  REQUIRE(still_ring(Checkpoints(runtime(), directory, 0.3, 0.3)).advance(1.0) == 4);
}

TEST_CASE("a frame at the end time is written despite rounding") {
  const auto directory = scratch_directory("end_time_frame");
  auto simulation = still_ring(Checkpoints(runtime(), directory, 0.1)); // frame 3 at 0.3000...04
  simulation.advance(0.3);
  REQUIRE(frame_times(directory).size() == 4);
}

TEST_CASE("a second advance continues the frame numbering") {
  const auto directory = scratch_directory("second_advance");
  auto simulation = still_ring(Checkpoints(runtime(), directory, 0.25));
  simulation.advance(0.25);
  simulation.advance(0.5);
  REQUIRE(floats(directory / "frame_00002" / "t.bin") == std::vector<float>{0.5});
}

TEST_CASE("create writes the coordinates and bathymetry to the grid") {
  const auto directory = scratch_directory("grid");
  const auto mesh = CartesianMesh<1>::whole({2}, {1.0}, {0.0}, {false});
  static_cast<void>(simulate(mesh, ShallowWater<1, float, Uphill>(), LakeAtRest(3.0), 0.4,
                             Checkpoints(runtime(), directory, 1.0)));
  REQUIRE(floats(directory / "grid" / "coords.bin") == std::vector<float>{0.5, 1.5});
  REQUIRE(floats(directory / "grid" / "b.bin") == std::vector<float>{0.5, 1.5});
}

TEST_CASE("advance without output writes no files") {
  const auto directory = scratch_directory("no_output");
  const auto previous = std::filesystem::current_path();
  std::filesystem::current_path(directory);
  still_ring().advance(0.5);
  std::filesystem::current_path(previous);
  REQUIRE(std::filesystem::is_empty(directory));
}
