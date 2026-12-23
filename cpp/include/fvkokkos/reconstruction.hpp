/// @file
/// @brief Reconstruction: cell values to the states on either side of each face.
#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

#include <Kokkos_Core.hpp>

namespace fvkokkos {

/// @brief One variable's values in the `Ng` cells on each side of one face, from lowest to
/// highest along the face's direction.
/// @tparam Real Floating-point type of the state.
/// @tparam Ng Stencil width.
template <class Real, int Ng> using Stencil = Kokkos::Array<Real, std::size_t{2} * Ng>;

/// @brief One variable's values on the left and right of one face.
///
/// "Left" is the side lower along the face's direction and "right" the side higher along
/// it, in every direction.
///
/// @tparam Real Floating-point type of the state.
template <class Real> struct FaceValues {
  /// @brief Value on the side lower along the direction.
  Real left;
  /// @brief Value on the side higher along the direction.
  Real right;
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
/// `interface_states(w)` gives one variable's values on either side of one face from the
/// `2 * ng` cells around it, ordered from lowest to highest along the face's direction. Every
/// variable is reconstructed the same way, so a reconstruction knows nothing about the system.
template <class R>
concept Reconstruction = requires {
  { R::ng } -> std::convertible_to<int>;
} && requires(const R &r, const Stencil<float, R::ng> &w) {
  { r.interface_states(w) } -> std::same_as<FaceValues<float>>;
};

/// @brief Piecewise-constant (first-order) reconstruction: each face state is the value of
/// the adjacent cell. Mirrors the Python `PiecewiseConstant`.
class PiecewiseConstant final {
public:
  /// @brief One ghost cell per side.
  static constexpr int ng = 1;

  /// @brief The cell values to the left and right of one face.
  /// @param w Primitive variable in the cells to the left and right of the face.
  template <class Real>
  [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION FaceValues<Real>
  interface_states(const Stencil<Real, ng> &w) const {
    return {w[0], w[1]};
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

  /// @brief Limited linear extrapolation to one face from either side.
  /// @param w Primitive variable in the four cells around the face, from two on the left to
  /// two on the right.
  template <class Real>
  [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION FaceValues<Real>
  interface_states(const Stencil<Real, ng> &w) const {
    const Real w_ll = w[0];
    const Real w_l = w[1];
    const Real w_r = w[2];
    const Real w_rr = w[3];
    return {w_l + Real(0.5) * limiter_(w_l - w_ll, w_r - w_l),
            w_r - Real(0.5) * limiter_(w_r - w_l, w_rr - w_r)};
  }

private:
  Limiter limiter_;
};

static_assert(Reconstruction<PiecewiseConstant>);
static_assert(Reconstruction<MUSCL<>>);

} // namespace fvkokkos
