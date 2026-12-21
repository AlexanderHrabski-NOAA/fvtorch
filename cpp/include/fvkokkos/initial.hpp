/// @file
/// @brief Initial conditions: the conservative state the simulation starts from.
#pragma once

#include <array>
#include <concepts>
#include <stdexcept>
#include <string>

#include <Kokkos_Core.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems.hpp"
#include "fvkokkos/systems/shallow_water.hpp"

namespace fvkokkos {

/// @brief Initial state on the block's interior cells, stated in primitive variables.
/// Mirrors the Python `InitialCondition` ABC.
///
/// `primitive<Real>(mesh, cells)` gives the primitive state on the cells of `mesh`, extents
/// (nvar, *spatial), from the static fields `cells` at the cell centers; `nvar(ndim)` is its
/// variable count. `initial_state` converts it to conservative form. A condition is
/// stateless static configuration.
///
/// @tparam IC The condition.
/// @tparam M The mesh it is evaluated on.
template <class IC, class M>
concept InitialCondition =
    Mesh<M> &&
    requires(const IC &ic, const M &mesh, const typename ShallowWater<M::ndim>::Fields &cells) {
      { IC::nvar(M::ndim) } -> std::same_as<int>;
      { ic.template primitive<float>(mesh, cells) } -> std::same_as<StateView<M::ndim, float>>;
    };

namespace detail {

/// Primitive shallow-water state `(eta(i), 0, ...)` on the cells of `mesh`.
template <class Real, Mesh M, class Eta>
StateView<M::ndim, Real> still_water(const std::string &label, const M &mesh, const Eta &eta) {
  constexpr int N = M::ndim;
  auto W = M::template state_view<Real>(label, N + 1, mesh.cell_extents());
  const auto kernel = KOKKOS_LAMBDA(const Index<N> &i) {
    M::at(W, 0, i) = eta(i);
    for (int var = 1; var <= N; ++var) {
      M::at(W, var, i) = Real(0);
    }
  };
  M::for_each(label, mesh.cell_extents(), kernel);
  return W;
}

/// The cell-center coordinates of `mesh`, in a device-callable array.
template <class Real, Mesh M>
Kokkos::Array<FieldView<M::ndim, Real>, M::ndim> coords(const M &mesh) {
  const auto x = mesh.template coords<Real>();
  Kokkos::Array<FieldView<M::ndim, Real>, M::ndim> points;
  for (int d = 0; d < M::ndim; ++d) {
    points[d] = x[d];
  }
  return points;
}

} // namespace detail

/// @brief Shallow water at rest: flat surface elevation and zero velocity. Mirrors the
/// Python `LakeAtRest`.
///
/// The depth is `eta - b` with the bottom at the cell centers, so the well-balanced scheme
/// keeps the state exactly at rest. The water must be wet: `eta > b`.
class LakeAtRest final {
public:
  /// @param eta Surface elevation.
  explicit LakeAtRest(double eta) : eta_(eta) {}

  /// @brief Surface elevation.
  [[nodiscard]] double eta() const { return eta_; }

  /// @brief Shallow water has one depth and `ndim` momenta.
  [[nodiscard]] static constexpr int nvar(int ndim) { return ndim + 1; }

  /// @brief `(eta, 0, ...)` on every cell.
  /// @param mesh The block the state covers.
  /// @param cells Unused.
  /// @return Extents (ndim + 1, *spatial).
  template <class Real, Mesh M, class Fields>
  [[nodiscard]] StateView<M::ndim, Real> primitive(const M &mesh, const Fields & /*cells*/) const {
    const Real eta = static_cast<Real>(eta_);
    const auto surface = KOKKOS_LAMBDA(const Index<M::ndim> & /*i*/) { return eta; };
    return detail::still_water<Real>("fvkokkos::LakeAtRest", mesh, surface);
  }

private:
  double eta_;
};

/// @brief Planar shallow-water dam break: still water with a surface step across a plane.
/// Mirrors the Python `DamBreak`.
///
/// The dam is the plane `x_D = position` in global coordinates. Each cell takes the surface
/// elevation of the side its center lies on; a center on the dam takes the high side. The
/// water must be wet on both sides: `eta > b`. The direction is a template parameter, so a
/// dam along a direction the mesh lacks does not compile.
///
/// @tparam D Direction normal to the dam, x=0, y=1, ...
template <int D> class DamBreak final {
  static_assert(D >= 0, "the direction must be non-negative");

public:
  /// @param position Coordinate of the dam along `D`.
  /// @param eta Surface elevation on the low (`eta[0]`, `x_D < position`) and high (`eta[1]`)
  /// side along `D`.
  DamBreak(double position, const std::array<double, 2> &eta) : position_(position), eta_(eta) {}

  /// @brief Coordinate of the dam along `D`.
  [[nodiscard]] double position() const { return position_; }

  /// @brief Surface elevation on the low and high side.
  [[nodiscard]] const std::array<double, 2> &eta() const { return eta_; }

  /// @brief Shallow water has one depth and `ndim` momenta.
  [[nodiscard]] static constexpr int nvar(int ndim) { return ndim + 1; }

  /// @brief `(eta[side], 0, ...)` on each side of the dam.
  /// @param mesh The block the state covers. It needs direction `D`.
  /// @param cells Unused.
  /// @return Extents (ndim + 1, *spatial).
  template <class Real, Mesh M, class Fields>
    requires(D < M::ndim)
  [[nodiscard]] StateView<M::ndim, Real> primitive(const M &mesh, const Fields & /*cells*/) const {
    const auto x = mesh.template coords<Real>()[D];
    const Real position = static_cast<Real>(position_);
    const Real low = static_cast<Real>(eta_[0]);
    const Real high = static_cast<Real>(eta_[1]);
    const auto eta = KOKKOS_LAMBDA(const Index<M::ndim> &i) {
      return M::at(x, i) < position ? low : high;
    };
    return detail::still_water<Real>("fvkokkos::DamBreak", mesh, eta);
  }

private:
  double position_;
  std::array<double, 2> eta_;
};

/// @brief Radial shallow-water dam break: still water raised inside a ball. Mirrors the
/// Python `RadialDamBreak`.
///
/// The dam is the circle (2D), sphere (3D) or pair of points (1D) of `radius` around
/// `center`, in global coordinates. Each cell takes the surface elevation of the side its
/// center lies on; a center on the dam is outside. The water must be wet: `eta > b`.
///
/// @tparam N Number of spatial dimensions, the coordinates of `center`.
template <int N> class RadialDamBreak final {
public:
  /// @param center Center of the dam, x first.
  /// @param radius Radius of the dam.
  /// @param eta_inside Surface elevation inside the dam.
  /// @param eta_outside Surface elevation outside the dam.
  /// @throws std::invalid_argument if `radius` is not positive.
  RadialDamBreak(const std::array<double, N> &center, double radius, double eta_inside,
                 double eta_outside)
      : center_(center), radius_(radius), eta_inside_(eta_inside), eta_outside_(eta_outside) {
    if (!(radius > 0)) {
      throw std::invalid_argument("the radius must be positive");
    }
  }

  /// @brief Shallow water has one depth and `ndim` momenta.
  [[nodiscard]] static constexpr int nvar(int ndim) { return ndim + 1; }

  /// @brief `(eta_inside, 0, ...)` inside the dam, `(eta_outside, 0, ...)` outside.
  /// @param mesh The block the state covers, with `N` dimensions.
  /// @param cells Unused.
  /// @return Extents (N + 1, *spatial).
  template <class Real, Mesh M, class Fields>
    requires(M::ndim == N)
  [[nodiscard]] StateView<N, Real> primitive(const M &mesh, const Fields & /*cells*/) const {
    const auto x = detail::coords<Real>(mesh);
    Kokkos::Array<Real, N> center{};
    for (int d = 0; d < N; ++d) {
      center[d] = static_cast<Real>(center_[d]);
    }
    // The square of the radius is formed in double, as Python does, and rounded once.
    const Real r2_dam = static_cast<Real>(radius_ * radius_);
    const Real inside = static_cast<Real>(eta_inside_);
    const Real outside = static_cast<Real>(eta_outside_);
    const auto eta = KOKKOS_LAMBDA(const Index<N> &i) {
      Real r2 = 0;
      for (int d = 0; d < N; ++d) {
        const Real offset = M::at(x[d], i) - center[d];
        r2 += offset * offset;
      }
      return r2 < r2_dam ? inside : outside;
    };
    return detail::still_water<Real>("fvkokkos::RadialDamBreak", mesh, eta);
  }

private:
  std::array<double, N> center_;
  double radius_;
  double eta_inside_;
  double eta_outside_;
};

/// @brief Conservative initial state on the cells of `mesh`: the condition's primitive state
/// converted with the system and the static fields at the cell centers.
///
/// These are the fields the right-hand side uses, so a state the system keeps steady, such
/// as a lake at rest, starts exactly steady. A condition with another variable count than
/// the system, or a mesh of another dimension, does not compile.
///
/// @param ic The initial condition.
/// @param system The physics, which converts the primitive state.
/// @param mesh The block the state covers.
/// @param cells Static fields at the cell centers, e.g. `FiniteVolume::static_fields().cells`.
/// @return Extents (nvar, *spatial).
template <System S, Mesh M, class IC>
  requires(M::ndim == S::ndim && InitialCondition<IC, M>)
[[nodiscard]] StateView<S::ndim, typename S::RealType>
initial_state(const IC &ic, const S &system, const M &mesh, const typename S::Fields &cells) {
  static_assert(IC::nvar(S::ndim) == S::nvar, "the condition and the system differ in nvar");
  using Real = typename S::RealType;
  const auto W = ic.template primitive<Real>(mesh, cells);
  auto U = M::template state_view<Real>("fvkokkos::initial_state", S::nvar, mesh.cell_extents());
  const auto kernel = KOKKOS_LAMBDA(const Index<S::ndim> &i) {
    typename S::State w;
    for (int var = 0; var < S::nvar; ++var) {
      w[var] = M::at(W, var, i);
    }
    const typename S::State u = system.to_conservative(w, cells.at(i));
    for (int var = 0; var < S::nvar; ++var) {
      M::at(U, var, i) = u[var];
    }
  };
  M::for_each("fvkokkos::initial_state", mesh.cell_extents(), kernel);
  return U;
}

static_assert(InitialCondition<LakeAtRest, CartesianMesh<3>>);
static_assert(InitialCondition<DamBreak<1>, CartesianMesh<2>>);
static_assert(InitialCondition<RadialDamBreak<2>, CartesianMesh<2>>);

} // namespace fvkokkos
