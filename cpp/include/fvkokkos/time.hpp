/// @file
/// @brief Time integrators: advance the state of a semi-discrete system by one step.
#pragma once

#include <concepts>
#include <cstddef>
#include <string>
#include <utility>

#include <Kokkos_Core.hpp>

#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/rhs.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems/shallow_water.hpp"

namespace fvkokkos {

/// @brief Explicit one-step method for `dU/dt = rhs(U)`. Mirrors the Python
/// `TimeIntegrator` ABC.
///
/// An integrator is stateless static configuration. `step(rhs, U, t, dt)` evaluates the
/// right-hand side once per stage and returns the new state, in a fresh View, and the new
/// time. It is the only code that advances time; the caller carries the state and the time
/// between steps. The right-hand side is autonomous, so stage times are never formed.
/// `ssp_coefficient` is the largest stable step as a multiple of the forward-Euler step of
/// the RHS.
template <class I>
concept TimeIntegrator =
    requires {
      { I::ssp_coefficient } -> std::convertible_to<double>;
    } &&
    requires(const I &integrator,
             const FiniteVolume<ShallowWater<1>, PiecewiseConstant, Rusanov, SerialDecomposition<1>>
                 &rhs,
             const ConstStateView<1, float> &U, float t) {
      { integrator.step(rhs, U, t, t) } -> std::same_as<std::pair<StateView<1, float>, float>>;
    };

/// @brief Two-stage second-order strong-stability-preserving Runge-Kutta (Heun) method.
/// Mirrors the Python `SSPRK2`.
///
/// Written in Shu-Osher form: each stage is a forward-Euler step and the result is a convex
/// combination of them. Any property forward Euler keeps under the RHS's `max_dt`, such as
/// positive depth, is therefore kept under the same step; the SSP coefficient is 1. Each
/// stage writes a fresh View, in torch's order of operations.
class SSPRK2 final {
public:
  /// @brief One: the forward-Euler step.
  static constexpr double ssp_coefficient = 1.0;

  /// @brief State and time after one SSPRK2 step of size `dt`.
  /// @param rhs Time derivative of the state.
  /// @param U Conservative state on the block's interior cells, extents (nvar, *spatial).
  /// @param t Current time.
  /// @param dt Step size.
  /// @return The new state, extents (nvar, *spatial), and `t + dt`.
  template <RHS F>
  [[nodiscard]] std::pair<StateView<F::ndim, typename F::RealType>, typename F::RealType>
  step(const F &rhs, const ConstStateView<F::ndim, typename F::RealType> &U, typename F::RealType t,
       typename F::RealType dt) const {
    using Real = typename F::RealType;
    const auto L = rhs(U);
    const auto U1 = fresh_like(U, "fvkokkos::SSPRK2::U1");
    const Real *u = U.data();
    const Real *l = L.data();
    Real *u1 = U1.data();
    const auto stage = KOKKOS_LAMBDA(std::size_t k) { u1[k] = u[k] + dt * l[k]; };
    elementwise("fvkokkos::SSPRK2::stage_1", U, stage);
    const auto L1 = rhs(U1);
    const auto U_new = fresh_like(U, "fvkokkos::SSPRK2::U_new");
    const Real *l1 = L1.data();
    Real *u_new = U_new.data();
    const auto kernel = KOKKOS_LAMBDA(std::size_t k) {
      u_new[k] = Real(0.5) * u[k] + Real(0.5) * (u1[k] + dt * l1[k]);
    };
    elementwise("fvkokkos::SSPRK2::stage_2", U, kernel);
    return {U_new, t + dt};
  }

private:
  /// An uninitialized View with the extents of `U`.
  template <class View> static auto fresh_like(const View &U, const std::string &label) {
    return Kokkos::View<typename View::non_const_data_type, Kokkos::LayoutRight, MemorySpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, label), U.layout());
  }

  /// Calls `f(k)` for every element `k` of the contiguous View `U`.
  template <class View, class Kernel>
  static void elementwise(const std::string &label, const View &U, const Kernel &f) {
    Kokkos::parallel_for(label, Kokkos::RangePolicy<ExecutionSpace>(0, U.span()), f);
  }
};

static_assert(TimeIntegrator<SSPRK2>);

} // namespace fvkokkos
