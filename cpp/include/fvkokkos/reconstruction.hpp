/// @file
/// @brief Reconstruction: cell values to the states on either side of each face.
#pragma once

#include <concepts>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"

namespace fvkokkos {

/// @brief The states on the left and right of one face.
///
/// "Left" is the side lower along the face's direction and "right" the side higher along
/// it, in every direction.
///
/// @tparam Real Floating-point type of the state.
/// @tparam Nvar Number of variables.
template <class Real, int Nvar> struct FaceStates {
  /// @brief State on the side lower along the direction.
  Kokkos::Array<Real, Nvar> left;
  /// @brief State on the side higher along the direction.
  Kokkos::Array<Real, Nvar> right;
};

/// @brief Minmod slope limiter. Mirrors the Python `minmod`.
///
/// Returns the argument of smaller magnitude where `a` and `b` share a sign, and zero where
/// they differ or either is zero. It is branch-free, and follows torch's order of operations
/// so float results match the Python bitwise.
class Minmod final {
public:
  /// @param a, b One-sided differences on either side of a cell.
  /// @return Limited difference across the cell.
  template <class Real> [[nodiscard]] KOKKOS_INLINE_FUNCTION Real operator()(Real a, Real b) const {
    return Real(0.5) * (sign(a) + sign(b)) * Kokkos::min(Kokkos::abs(a), Kokkos::abs(b));
  }

private:
  /// -1, 0, or 1 by the sign of `x`, with no branch.
  template <class Real> KOKKOS_INLINE_FUNCTION static Real sign(Real x) {
    return static_cast<Real>(Real(0) < x) - static_cast<Real>(x < Real(0));
  }
};

/// @brief Reconstruction of face states from cell values, one direction at a time. Mirrors
/// the Python `Reconstruction` ABC.
///
/// The input is a primitive state padded with `ng` ghost cells along direction `D` only.
/// `interface_states` gives the pair of states on either side of one of the `n + 1` faces
/// normal to `D`, reading the `2 * ng` cells around it. Every variable is reconstructed the
/// same way, so a reconstruction knows nothing about the system. Members templated on a
/// direction are checked at `D = 0`.
template <class R>
concept Reconstruction =
    requires {
      { R::ng } -> std::convertible_to<int>;
    } && requires(const R &r, const ConstStateView<1, float> &W, const CartesianMesh<1> &mesh,
                  const Index<1> &face) {
      { r.template interface_states<0, 1>(W, mesh, face) } -> std::same_as<FaceStates<float, 1>>;
    };

/// @brief Piecewise-constant (first-order) reconstruction: each face state is the value of
/// the adjacent cell. Mirrors the Python `PiecewiseConstant`.
class PiecewiseConstant final {
public:
  /// @brief One ghost cell per side.
  static constexpr int ng = 1;

  /// @brief The cell values to the left and right of one face normal to `D`.
  /// @tparam D Direction, x=0, y=1, ...
  /// @tparam Nvar Number of variables.
  /// @param W Primitive state padded with one ghost cell on each side along `D`, extents
  /// (nvar, *spatial).
  /// @param mesh The block, which supplies the stencil indices.
  /// @param face Face index, with `n + 1` faces along `D` and the block's cells along every
  /// other direction.
  template <int D, int Nvar, Mesh M, class View>
    requires(0 <= D && D < M::ndim)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION FaceStates<typename View::non_const_value_type, Nvar>
  interface_states(const View &W, const M & /*mesh*/, const Index<M::ndim> &face) const {
    static_assert(View::rank() == M::ndim + 1, "expected extents (nvar, *spatial)");
    const Index<M::ndim> l = M::template left_cells<D, ng>(face);
    const Index<M::ndim> r = M::template right_cells<D, ng>(face);
    FaceStates<typename View::non_const_value_type, Nvar> states{};
    for (int var = 0; var < Nvar; ++var) {
      states.left[var] = M::at(W, var, l);
      states.right[var] = M::at(W, var, r);
    }
    return states;
  }
};

/// @brief Piecewise-linear MUSCL reconstruction with a slope limiter. Mirrors the Python
/// `MUSCL`.
///
/// Each cell gets a linear profile whose slope is the limited pair of one-sided differences
/// to its neighbors, evaluated at the cell's faces. It is second order where the solution
/// is smooth, and the limiter keeps it free of new extrema. A constant state is reproduced
/// exactly.
///
/// @tparam Limiter Device-callable functor mapping the backward and forward differences of
/// a cell to its limited difference.
template <class Limiter = Minmod>
  requires std::is_invocable_r_v<float, const Limiter &, float, float>
class MUSCL final {
  static_assert(std::is_trivially_copyable_v<Limiter>, "kernels capture the limiter by value");

public:
  /// @brief Two ghost cells per side: the cell next to a boundary face needs its outer
  /// neighbor for its slope.
  static constexpr int ng = 2;

  /// @param limiter Slope limiter.
  explicit MUSCL(Limiter limiter = {}) : limiter_(limiter) {}

  /// @brief Slope limiter.
  [[nodiscard]] const Limiter &limiter() const { return limiter_; }

  /// @brief Limited linear extrapolation to one face normal to `D` from either side.
  /// @tparam D Direction, x=0, y=1, ...
  /// @tparam Nvar Number of variables.
  /// @param W Primitive state padded with two ghost cells on each side along `D`, extents
  /// (nvar, *spatial).
  /// @param mesh The block, which supplies the stencil indices.
  /// @param face Face index, with `n + 1` faces along `D` and the block's cells along every
  /// other direction.
  template <int D, int Nvar, Mesh M, class View>
    requires(0 <= D && D < M::ndim)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION FaceStates<typename View::non_const_value_type, Nvar>
  interface_states(const View &W, const M & /*mesh*/, const Index<M::ndim> &face) const {
    static_assert(View::rank() == M::ndim + 1, "expected extents (nvar, *spatial)");
    using Real = typename View::non_const_value_type;
    // The four cells around the face, from two on the left to two on the right.
    const Index<M::ndim> ll = M::template face_stencil<D, ng, -2>(face);
    const Index<M::ndim> l = M::template face_stencil<D, ng, -1>(face);
    const Index<M::ndim> r = M::template face_stencil<D, ng, 0>(face);
    const Index<M::ndim> rr = M::template face_stencil<D, ng, 1>(face);
    FaceStates<Real, Nvar> states{};
    for (int var = 0; var < Nvar; ++var) {
      const Real w_ll = M::at(W, var, ll);
      const Real w_l = M::at(W, var, l);
      const Real w_r = M::at(W, var, r);
      const Real w_rr = M::at(W, var, rr);
      states.left[var] = w_l + Real(0.5) * limiter_(w_l - w_ll, w_r - w_l);
      states.right[var] = w_r - Real(0.5) * limiter_(w_r - w_l, w_rr - w_r);
    }
    return states;
  }

private:
  Limiter limiter_;
};

static_assert(Reconstruction<PiecewiseConstant>);
static_assert(Reconstruction<MUSCL<>>);

} // namespace fvkokkos
