/// @file
/// @brief Shallow-water equations over a bottom topography.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems.hpp"

namespace fvkokkos {

/// @brief Bottom elevation zero everywhere.
struct FlatBottom {
  /// @param x Coordinates, x first.
  template <class Real, std::size_t N>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr Real
  operator()(const Kokkos::Array<Real, N> & /*x*/) const {
    return Real(0);
  }
};

/// @brief Shallow-water equations with well-balanced surface reconstruction over a
/// continuous bottom. Mirrors the Python `ShallowWater`.
///
/// The equations are `dh/dt + div(h u) = 0` and
/// `d(h u)/dt + div(h u u + g h^2 / 2 I) = -g h grad(b)`. Here `h` is the water depth, `u`
/// the velocity, `g` the gravitational acceleration and `b` the bottom elevation.
///
/// The conservative variables are `(h, h u_x, h u_y, ...)`. The primitive variables are
/// `(eta, u_x, u_y, ...)`, where `eta = h + b` is the surface elevation. Index `1 + d` is
/// the momentum or velocity along direction `d`.
///
/// The scheme keeps a lake at rest (`eta` constant, `u = 0`) exactly at rest:
///
/// - The bottom is sampled at the cell vertices. Faces and cells take the mean of their
///   vertices, so `b` has one value per face, shared by both sides.
/// - At rest `eta` is flat, so its reconstructed face values agree on both sides.
/// - The source balances the pressure flux difference, see `source`.
///
/// The water is assumed wet everywhere: `h > 0` in every cell and in every reconstructed
/// face state. A dry state gives infinite or NaN values.
///
/// Arithmetic follows torch's order and rounding: constants built from `g` are formed in
/// double, as Python does, and rounded to `Real` once.
///
/// @tparam N Number of spatial dimensions.
/// @tparam Real Floating-point type of the state.
/// @tparam Bottom Device-callable functor giving the bottom elevation `b(x)` at global
/// coordinates `x` (x first) as a `Kokkos::Array<Real, N>`.
template <int N, class Real = float, class Bottom = FlatBottom>
  requires std::is_invocable_r_v<Real, const Bottom &, const Kokkos::Array<Real, N> &>
class ShallowWater final {
  static_assert(N >= 1, "the system needs at least one spatial dimension");
  static_assert(std::is_trivially_copyable_v<Bottom>, "kernels capture the bottom by value");

public:
  /// @brief Number of spatial dimensions.
  static constexpr int ndim = N;

  /// @brief Depth plus one momentum per direction: `ndim + 1`.
  static constexpr int nvar = N + 1;

  /// @brief Floating-point type of the state.
  using RealType = Real;

  /// @brief The `nvar` variables at one point, conservative or primitive.
  using State = Kokkos::Array<Real, nvar>;

  /// @brief Static fields at one point.
  struct StaticPoint {
    /// @brief Bottom elevation.
    Real b;
  };

  /// @brief Static fields along one row, indexed by the position along x.
  struct StaticRow {
    /// @brief Bottom elevation.
    const Real *b;

    /// @brief Values at position `i`.
    [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION StaticPoint operator[](int i) const { return {b[i]}; }
  };

  /// @brief The named static fields on one set of points, each with extents (*spatial).
  struct Fields {
    /// @brief Bottom elevation.
    ConstFieldView<N, Real> b;

    /// @brief Values at physics-order index `i`.
    [[nodiscard]] KOKKOS_INLINE_FUNCTION StaticPoint at(const Index<N> &i) const {
      return {MeshBase<N>::at(b, i)};
    }

    /// @brief Values along the row from physics-order index `start`.
    [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION StaticRow row(const Index<N> &start) const {
      return {MeshBase<N>::row(b, start)};
    }

    /// @brief Calls `f(name, view)` for each field, with the names of the Python mapping.
    template <class F> void for_each_named(const F &f) const { f("b", b); }
  };

  /// @brief Bottom elevation on the cells and faces of a block.
  using StaticFields = fvkokkos::StaticFields<Fields, N>;

  /// @param g Gravitational acceleration.
  /// @param bottom Bottom elevation functor.
  /// @throws std::invalid_argument if `g` is not positive.
  explicit ShallowWater(double g = 9.81, Bottom bottom = {}) : g_(g), bottom_(bottom) {
    if (!(g > 0)) {
      throw std::invalid_argument("gravitational acceleration must be positive");
    }
  }

  /// @brief Gravitational acceleration.
  [[nodiscard]] double g() const { return g_; }

  /// @brief Bottom elevation functor.
  [[nodiscard]] const Bottom &bottom() const { return bottom_; }

  /// @brief Bottom elevation `b` on the cells and faces of `mesh`, from vertex samples.
  /// @return `cells.b` with extents (*spatial), and `faces[d].b` with `n + 1` faces along
  /// `d`.
  template <Mesh M>
    requires(M::ndim == N)
  [[nodiscard]] StaticFields static_fields(const M &mesh) const {
    const std::string label = "fvkokkos::ShallowWater::static_fields";
    const auto coords = mesh.template vertex_coords<Real>();
    // Kokkos::Array, unlike std::array, is device-callable inside the kernel.
    Kokkos::Array<FieldView<N, Real>, N> x;
    for (int d = 0; d < N; ++d) {
      x[d] = coords[d];
    }
    const Index<N> extents = mesh.vertex_extents();
    const auto vertices = M::template state_view<Real>(label, 1, extents);
    const Bottom bottom = bottom_;
    const auto kernel = KOKKOS_LAMBDA(const Index<N> &i) {
      Kokkos::Array<Real, N> point{};
      for (int d = 0; d < N; ++d) {
        point[d] = M::at(x[d], i);
      }
      M::at(vertices, 0, i) = bottom(point);
    };
    M::for_each(label, extents, kernel);

    StaticFields fields;
    fields.cells.b = M::variable(mesh.vertex_to_cells(vertices), 0);
    for_each_direction<N>([&](auto D) {
      fields.faces[D].b = M::variable(mesh.template vertex_to_faces<D>(vertices), 0);
    });
    return fields;
  }

  /// @brief Surface elevation and velocity from depth and momentum.
  /// @param U Conservative state `(h, h u_x, ...)`.
  /// @param point Static fields at the same point.
  /// @return Primitive state `(eta, u_x, ...)`.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION State to_primitive(const State &U,
                                                          const StaticPoint &point) const {
    const Real h = U[0];
    State W;
    W[0] = h + point.b;
    for (int k = 1; k < nvar; ++k) {
      W[k] = U[k] / h;
    }
    return W;
  }

  /// @brief Depth and momentum from surface elevation and velocity.
  /// @param W Primitive state `(eta, u_x, ...)`.
  /// @param point Static fields at the same point.
  /// @return Conservative state `(h, h u_x, ...)`.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION State to_conservative(const State &W,
                                                             const StaticPoint &point) const {
    const Real h = W[0] - point.b;
    State U;
    U[0] = h;
    for (int k = 1; k < nvar; ++k) {
      U[k] = h * W[k];
    }
    return U;
  }

  /// @brief Shallow-water flux along `D`: `(h u_D, h u u_D + g h^2 / 2 e_D)`.
  /// @param U Conservative state.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION State flux(const State &U) const {
    const Real h = U[0];
    const Real u = U[1 + D] / h;
    State F;
    F[0] = U[1 + D];
    for (int k = 1; k < nvar; ++k) {
      F[k] = U[k] * u;
    }
    F[1 + D] += static_cast<Real>(0.5 * g_) * h * h;
    return F;
  }

  /// @brief Flow speed plus gravity-wave celerity along `D`: `|u_D| + sqrt(g h)`.
  /// @param U Conservative state.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION Real max_wave_speed(const State &U) const {
    const Real h = U[0];
    return Kokkos::abs(U[1 + D] / h) + Kokkos::sqrt(static_cast<Real>(g_) * h);
  }

  /// @brief Factor that mirrors primitive variable `var` across a wall normal to `D`: `-1`
  /// for the velocity normal to `D`, `1` for `eta` and the rest.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr Real reflection_sign(int var) {
    return var == 1 + D ? Real(-1) : Real(1);
  }

  /// @brief Well-balanced bottom-slope source along `D`.
  ///
  /// The momentum along `D` gets `-g (h_lower + h_upper) / 2 (b_upper - b_lower) / dx`. The
  /// depths are those just inside the cell's faces. At rest this cancels the pressure flux
  /// difference `g (h_upper^2 - h_lower^2) / 2 / dx` exactly, because
  /// `h_upper - h_lower = -(b_upper - b_lower)` when `eta` is flat.
  ///
  /// @param U_lower, U_upper Conservative states just inside the cell's lower and upper
  /// faces along `D`.
  /// @param static_lower, static_upper Static fields at those faces.
  /// @param dx Cell width along `D`.
  /// @return Zero except in the momentum along `D`.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION State source(const State &U_lower, const State &U_upper,
                                                    const StaticPoint &static_lower,
                                                    const StaticPoint &static_upper,
                                                    Real dx) const {
    const Real depth = Real(0.5) * (U_lower[0] + U_upper[0]);
    const Real slope = (static_upper.b - static_lower.b) / dx;
    State S{};
    S[1 + D] = static_cast<Real>(-g_) * depth * slope;
    return S;
  }

private:
  double g_;
  Bottom bottom_;
};

static_assert(System<ShallowWater<1>>);
static_assert(System<ShallowWater<2>>);
static_assert(System<ShallowWater<3, double>>);

} // namespace fvkokkos
