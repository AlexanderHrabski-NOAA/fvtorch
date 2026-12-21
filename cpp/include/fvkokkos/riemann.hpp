/// @file
/// @brief Riemann solvers: the numerical flux across each face from the states on its sides.
#pragma once

#include <concepts>

#include <Kokkos_Core.hpp>

#include "fvkokkos/systems.hpp"
#include "fvkokkos/systems/shallow_water.hpp"

namespace fvkokkos {

/// @brief Numerical flux across a face from the conservative states on either side. Mirrors
/// the Python `RiemannSolver` ABC.
///
/// "Left" is the side lower along direction `D` and "right" the side higher along `D`, as in
/// `Reconstruction`. A solver is stateless static configuration and receives the system on
/// each call. Members templated on a direction are checked at `D = 0`.
///
/// @tparam R The solver.
/// @tparam S The system it is used with.
template <class R, class S>
concept RiemannSolver = System<S> && requires(const R &r, const S &s, const typename S::State &U) {
  { r.template flux<0>(s, U, U) } -> std::same_as<typename S::State>;
};

/// @brief Rusanov (local Lax-Friedrichs) flux. Mirrors the Python `Rusanov`.
///
/// The flux is the mean of the physical fluxes on both sides minus a dissipation
/// `a (U_right - U_left) / 2`, where `a` is the larger of the two sides' fastest wave speeds.
/// Equal states give the physical flux with no dissipation, so a lake at rest, whose face
/// states agree on both sides, stays at rest. Arithmetic follows torch's order, so float
/// results match the Python bitwise.
class Rusanov final {
public:
  /// @brief Rusanov flux along `D` through one face.
  /// @tparam D Direction normal to the face, x=0, y=1, ...
  /// @param system The physics, which supplies the physical flux and wave speeds.
  /// @param U_left, U_right Conservative states on the left and right of the face.
  /// @return Numerical flux of each variable.
  template <int D, System S>
    requires(0 <= D && D < S::ndim)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION typename S::State
  flux(const S &system, const typename S::State &U_left, const typename S::State &U_right) const {
    using Real = typename S::RealType;
    const Real speed = Kokkos::max(system.template max_wave_speed<D>(U_left),
                                   system.template max_wave_speed<D>(U_right));
    const typename S::State F_left = system.template flux<D>(U_left);
    const typename S::State F_right = system.template flux<D>(U_right);
    typename S::State F;
    for (int k = 0; k < S::nvar; ++k) {
      const Real mean = Real(0.5) * (F_left[k] + F_right[k]);
      F[k] = mean - Real(0.5) * speed * (U_right[k] - U_left[k]);
    }
    return F;
  }
};

static_assert(RiemannSolver<Rusanov, ShallowWater<1>>);
static_assert(RiemannSolver<Rusanov, ShallowWater<2>>);
static_assert(RiemannSolver<Rusanov, ShallowWater<3, double>>);

} // namespace fvkokkos
