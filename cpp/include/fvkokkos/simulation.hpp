/// @file
/// @brief Simulation: assembly of the components and the time loop.
///
/// `Simulation` is the one stateful object of the solver. It owns the current state, time and
/// output frame count, and replaces the state with a new View on every step; every other
/// component is stateless static configuration.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <Kokkos_Core.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/initial.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/output.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems.hpp"
#include "fvkokkos/time.hpp"

namespace fvkokkos {

/// @brief Owner of the state of one rank's block, advanced in time by an integrator. Mirrors
/// the Python `Simulation`.
///
/// Steps replace the state with a new View and never write into it, so a View read from
/// `U` stays valid. Under several ranks every rank runs the same sequence of steps, since
/// the time step is reduced over all ranks and `t` is therefore identical everywhere.
///
/// With an output, `advance` writes a frame at each of the output's times it reaches,
/// starting with the first at or after the initial time.
///
/// @tparam Rhs Time derivative of the state on this rank's block.
/// @tparam Integrator One-step method that advances the state.
template <RHS Rhs, TimeIntegrator Integrator> class Simulation final {
public:
  /// @brief Number of spatial dimensions.
  static constexpr int ndim = Rhs::ndim;

  /// @brief Floating-point type of the state and time.
  using RealType = typename Rhs::RealType;

  /// @param rhs Time derivative of the state on this rank's block.
  /// @param integrator One-step method that advances the state.
  /// @param mesh This rank's block, which places its frames in the global arrays.
  /// @param U Initial conservative state on the block's interior cells, extents
  /// (nvar, *spatial).
  /// @param t Initial time.
  /// @param output Where frames go. Empty writes nothing.
  Simulation(Rhs rhs, Integrator integrator, const CartesianMesh<ndim> &mesh,
             StateView<ndim, RealType> U, RealType t, std::optional<Checkpoints> output = {})
      : rhs_(std::move(rhs)), integrator_(integrator), mesh_(mesh), output_(std::move(output)),
        U_(std::move(U)), t_(t), frame_(output_ ? first_frame(*output_, t) : 0) {}

  Simulation(const Simulation &) = delete;
  Simulation &operator=(const Simulation &) = delete;
  Simulation(Simulation &&) noexcept = default;
  Simulation &operator=(Simulation &&) noexcept = default;
  ~Simulation() = default;

  /// @brief Time derivative of the state.
  [[nodiscard]] const Rhs &rhs() const { return rhs_; }

  /// @brief This rank's block.
  [[nodiscard]] const CartesianMesh<ndim> &mesh() const { return mesh_; }

  /// @brief Current conservative state, extents (nvar, *spatial).
  [[nodiscard]] ConstStateView<ndim, RealType> U() const { return U_; }

  /// @brief Current time, the same on every rank.
  [[nodiscard]] RealType t() const { return t_; }

  /// @brief Largest stable step: the integrator's SSP coefficient times the RHS's `max_dt`,
  /// the same on every rank.
  [[nodiscard]] RealType time_step() const {
    return static_cast<RealType>(Integrator::ssp_coefficient) * rhs_.max_dt(U_);
  }

  /// @brief Advance the state and time by one step.
  /// @param dt Step size. Defaults to `time_step`.
  void step(std::optional<RealType> dt = {}) {
    std::tie(U_, t_) = integrator_.step(rhs_, U_, t_, dt ? *dt : time_step());
  }

  /// @brief Step until the time reaches `t_end`, ending on it exactly.
  ///
  /// Each step takes `time_step`, shortened to land on `t_end` and on every output time up
  /// to it, where the frame is written; a frame due at `t_end` is written too. Every rank
  /// holds the same time, so all ranks stop after the same step and write the same frames.
  /// Nothing happens if the time is already at or past `t_end`.
  ///
  /// @param t_end Time to stop at.
  /// @return Number of steps taken.
  int advance(double t_end) {
    int steps = 0;
    const Checkpoints *output = output_ ? &*output_ : nullptr;
    // Rounding to the time's type counts a frame at t_end (e.g. 3 * 0.1 = 0.3) as due.
    while (output != nullptr && round(output->time(frame_)) <= round(t_end)) {
      steps += step_to(round(output->time(frame_)));
      const Snapshot<ndim, RealType> frame{.blocks = {{.name = "U", .view = U_}},
                                           .scalars = {{.name = "t", .value = t_}}};
      output->write_frame(frame_, mesh_, frame);
      ++frame_;
    }
    return steps + step_to(round(t_end));
  }

private:
  static RealType round(double time) { return static_cast<RealType>(time); }

  /// Steps until the time reaches `target`, the last step shortened to land on it.
  int step_to(RealType target) {
    int steps = 0;
    while (t_ < target) {
      step(std::min(time_step(), target - t_));
      ++steps;
    }
    return steps;
  }

  /// Index of the first frame whose time, rounded to `RealType`, is at or after `t`.
  static int first_frame(const OutputBase &output, RealType t) {
    int frame = std::max(0, static_cast<int>(std::floor((static_cast<double>(t) - output.start()) /
                                                        output.interval())));
    while (round(output.time(frame)) < t) {
      ++frame;
    }
    return frame;
  }

  Rhs rhs_;
  Integrator integrator_;
  CartesianMesh<ndim> mesh_;
  std::optional<Checkpoints> output_;
  StateView<ndim, RealType> U_;
  RealType t_;
  int frame_;
};

/// @brief Finite-volume simulation of the block of `decomposition`. Mirrors the Python
/// `Simulation.create`.
///
/// The caller picks the decomposition, `SerialDecomposition` for one rank or
/// `CartesianDecomposition` for several, so the choice is a type. The initial state is
/// evaluated on this rank's block with the static fields the right-hand side uses.
///
/// With an output, this writes its grid: the cell-center coordinates `"coords"`, extents
/// (ndim, *spatial) with x first, and each static field on the cells, extents
/// (1, *spatial).
///
/// @param decomposition This rank's block, built from the whole domain.
/// @param system, reconstruction, riemann, boundaries The components of `FiniteVolume`.
/// @param integrator One-step method that advances the state.
/// @param initial State at `t0`.
/// @param cfl Courant number of the right-hand side's `max_dt`.
/// @param t0 Initial time.
/// @param output Where the grid and frames go. Empty writes nothing.
template <Decomposition Dc, System S, Reconstruction R, RiemannSolver<S> Riemann,
          TimeIntegrator Integrator, class IC>
[[nodiscard]] auto create_simulation(const Dc &decomposition, const S &system,
                                     const R &reconstruction, const Riemann &riemann,
                                     const Boundaries<S> &boundaries, const Integrator &integrator,
                                     const IC &initial, double cfl = 0.4, double t0 = 0.0,
                                     std::optional<Checkpoints> output = {}) {
  constexpr int N = S::ndim;
  using Real = typename S::RealType;
  using M = typename Dc::MeshType;
  FiniteVolume rhs(system, reconstruction, riemann, boundaries, decomposition, cfl);
  const M &mesh = decomposition.mesh();
  auto U = initial_state(initial, system, mesh, rhs.static_fields().cells);
  if (output) {
    const std::string label = "fvkokkos::create_simulation::grid";
    const auto points = mesh.template coords<Real>();
    auto coords = M::template state_view<Real>(label, N, mesh.cell_extents());
    for (int d = 0; d < N; ++d) {
      Kokkos::deep_copy(M::variable(coords, d), points[d]);
    }
    Snapshot<N, Real> grid{.blocks = {{.name = "coords", .view = coords}}, .scalars = {}};
    rhs.static_fields().cells.for_each_named([&](const std::string &name, const auto &field) {
      auto block = M::template state_view<Real>(label, 1, mesh.cell_extents());
      Kokkos::deep_copy(M::variable(block, 0), field);
      grid.blocks.push_back({.name = name, .view = block});
    });
    output->write_grid(mesh, grid);
  }
  return Simulation<decltype(rhs), Integrator>(std::move(rhs), integrator, mesh, std::move(U),
                                               static_cast<Real>(t0), std::move(output));
}

} // namespace fvkokkos
