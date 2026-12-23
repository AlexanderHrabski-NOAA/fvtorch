/// @file
/// @brief Boundary conditions: ghost cells on the physical faces of the domain.
#pragma once

#include <array>
#include <concepts>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

#include <Kokkos_Core.hpp>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems.hpp"
#include "fvkokkos/systems/shallow_water.hpp"

namespace fvkokkos {

/// @brief Ghost cells beyond one physical face, built from the block's interior. Mirrors the
/// Python `BoundaryCondition` ABC.
///
/// A condition acts on primitive variables. `ghost_cells<D>(W, system, mesh, side, ng, out)`
/// fills the caller's ghost slab `out`, `ng` cells along `D` in increasing order along `D`
/// and the block's cells along every other direction, and never writes into the state. A
/// condition is stateless static configuration and receives the system on each call, as a
/// `RiemannSolver` does. Members templated on a direction are checked at `D = 0`.
///
/// @tparam B The condition.
/// @tparam S The system it is used with.
template <class B, class S>
concept BoundaryCondition =
    System<S> && requires(const B &b, const S &s, const CartesianMesh<S::ndim> &mesh,
                          const ConstStateView<S::ndim, typename S::RealType> &W,
                          const StateView<S::ndim, typename S::RealType> &out, int side,
                          int ng) { b.template ghost_cells<0>(W, s, mesh, side, ng, out); };

/// @brief Reflective (solid wall) condition. Mirrors the Python `Reflective`.
///
/// The ghost cells mirror the interior across the face, with each variable scaled by the
/// system's reflection sign, so the normal velocity changes sign. The other primitives are
/// mirrored unchanged, so a lake at rest stays at rest.
class Reflective final {
public:
  /// @brief Interior cells mirrored across the low (`side = 0`) or high (`side = 1`) face
  /// along `D`, normal velocity reversed.
  /// @param W Primitive state on the block's interior cells, extents (nvar, *spatial).
  /// @param system The physics, which supplies the reflection signs.
  /// @param mesh The block, which supplies the indices. It needs at least `ng` cells along
  /// `D`.
  /// @param side 0 for the low face, 1 for the high face.
  /// @param ng Number of ghost cells.
  /// @param out Ghost slab to fill, extents (nvar, *ghost_extents<D>(ng)).
  template <int D, System S, Mesh M, class WView, class OutView>
    requires(0 <= D && D < M::ndim && M::ndim == S::ndim)
  void ghost_cells(const WView &W, const S & /*system*/, const M &mesh, int side, int ng,
                   const OutView &out) const {
    const auto extents = mesh.template ghost_extents<D>(ng);
    const auto kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<M::ndim> &row) {
      const auto ghost = M::template rows<S::nvar>(out, row);
      const auto inner = M::template rows<S::nvar>(W, mesh.template mirror_cells<D>(row, side, ng));
      // Across an x face the interior is read backwards.
      constexpr int step = D == 0 ? -1 : 1;
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team, extents[0]), [=](int i) {
        for (int var = 0; var < S::nvar; ++var) {
          ghost[var][i] = inner[var][step * i] * S::template reflection_sign<D>(var);
        }
      });
    };
    M::for_each_row("fvkokkos::Reflective::ghost_cells", extents, kernel);
  }

  friend bool operator==(const Reflective &, const Reflective &) = default;
};

/// @brief Zero-gradient (transmissive) condition: every ghost cell copies the cell next to
/// the face. Mirrors the Python `ZeroGradient`.
class ZeroGradient final {
public:
  /// @brief The cell next to the low (`side = 0`) or high (`side = 1`) face along `D`,
  /// repeated `ng` times along `D`.
  /// @param W Primitive state on the block's interior cells, extents (nvar, *spatial).
  /// @param system Unused.
  /// @param mesh The block, which supplies the indices.
  /// @param side 0 for the low face, 1 for the high face.
  /// @param ng Number of ghost cells.
  /// @param out Ghost slab to fill, extents (nvar, *ghost_extents<D>(ng)).
  template <int D, System S, Mesh M, class WView, class OutView>
    requires(0 <= D && D < M::ndim && M::ndim == S::ndim)
  void ghost_cells(const WView &W, const S & /*system*/, const M &mesh, int side, int ng,
                   const OutView &out) const {
    const auto extents = mesh.template ghost_extents<D>(ng);
    const auto kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<M::ndim> &row) {
      const auto ghost = M::template rows<S::nvar>(out, row);
      const auto inner = M::template rows<S::nvar>(W, mesh.template edge_cells<D>(row, side));
      // Across an x face every ghost cell reads the same cell.
      constexpr int step = D == 0 ? 0 : 1;
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team, extents[0]), [=](int i) {
        for (int var = 0; var < S::nvar; ++var) {
          ghost[var][i] = inner[var][step * i];
        }
      });
    };
    M::for_each_row("fvkokkos::ZeroGradient::ghost_cells", extents, kernel);
  }

  friend bool operator==(const ZeroGradient &, const ZeroGradient &) = default;
};

/// @brief Dirichlet condition: every ghost cell holds a fixed primitive state. Mirrors the
/// Python `Dirichlet`.
///
/// The ghost cells hold the state, not the face. The flux through the face follows from the
/// Riemann solver between the ghost and interior states, so the face value is not imposed
/// exactly. The number of values is a template parameter, so a condition used with a system
/// of another variable count does not compile.
///
/// @tparam Nvar Number of primitive variables.
/// @tparam Real Floating-point type of the state.
template <int Nvar, class Real = float> class Dirichlet final {
  static_assert(Nvar >= 1, "a Dirichlet condition needs one value per variable");

public:
  /// @param values One value per primitive variable, e.g. `(eta, u_x, ...)` for shallow
  /// water.
  explicit Dirichlet(const Kokkos::Array<Real, Nvar> &values) : values_(values) {}

  /// @brief The prescribed primitive state.
  [[nodiscard]] const Kokkos::Array<Real, Nvar> &values() const { return values_; }

  /// @brief Ghost cells filled with the prescribed state.
  /// @param W Unused: the ghost cells do not depend on the interior.
  /// @param system The physics; its `nvar` must be `Nvar`.
  /// @param mesh The block, which supplies the variable subviews.
  /// @param side 0 for the low face, 1 for the high face.
  /// @param ng Number of ghost cells.
  /// @param out Ghost slab to fill, extents (nvar, *ghost_extents<D>(ng)).
  template <int D, System S, Mesh M, class WView, class OutView>
    requires(0 <= D && D < M::ndim && M::ndim == S::ndim && S::nvar == Nvar)
  void ghost_cells(const WView & /*W*/, const S & /*system*/, const M & /*mesh*/, int /*side*/,
                   int /*ng*/, const OutView &out) const {
    for (int var = 0; var < Nvar; ++var) {
      Kokkos::deep_copy(M::variable(out, var), values_[var]);
    }
  }

  friend bool operator==(const Dirichlet &a, const Dirichlet &b) {
    for (int var = 0; var < Nvar; ++var) {
      if (a.values_[var] != b.values_[var]) {
        return false;
      }
    }
    return true;
  }

private:
  Kokkos::Array<Real, Nvar> values_;
};

/// @brief The boundary condition on each face of the global domain. Mirrors the Python
/// `Boundaries`.
///
/// Every rank holds the same mapping. A rank applies a condition only on the faces of its
/// block that are physical (`MeshBase::physical`); its other faces get halos from the
/// decomposition. The conditions are a `std::variant`, visited on the host to launch one
/// monomorphic kernel.
///
/// @tparam S The system the conditions act on.
template <System S> class Boundaries final {
public:
  /// @brief Number of spatial dimensions.
  static constexpr int ndim = S::ndim;

  /// @brief Any one condition.
  using Condition =
      std::variant<Reflective, ZeroGradient, Dirichlet<S::nvar, typename S::RealType>>;

  /// @brief `faces[d][side]` is the condition on the low (`side = 0`) or high (`side = 1`)
  /// face along `d`, and empty in a periodic direction.
  using Faces = std::array<std::array<std::optional<Condition>, 2>, ndim>;

  /// @param faces The condition on each face.
  explicit Boundaries(const Faces &faces) : faces_(faces) {}

  /// @brief The same condition on every face of `mesh` that is not periodic.
  template <Mesh M>
    requires(M::ndim == ndim)
  [[nodiscard]] static Boundaries uniform(const Condition &condition, const M &mesh) {
    Faces faces;
    for (int d = 0; d < ndim; ++d) {
      if (!mesh.periodic()[d]) {
        faces[d] = {condition, condition};
      }
    }
    return Boundaries(faces);
  }

  /// @brief The condition on each face.
  [[nodiscard]] const Faces &faces() const { return faces_; }

  /// @brief Check that every non-periodic face of `mesh`, and only those, has a condition.
  /// @throws std::invalid_argument otherwise.
  template <Mesh M>
    requires(M::ndim == ndim)
  void check(const M &mesh) const {
    for (int d = 0; d < ndim; ++d) {
      const bool low = faces_[d][0].has_value();
      const bool high = faces_[d][1].has_value();
      if (mesh.periodic()[d] && (low || high)) {
        throw std::invalid_argument("direction " + std::to_string(d) +
                                    " is periodic and takes no boundary condition");
      }
      if (!mesh.periodic()[d] && !(low && high)) {
        throw std::invalid_argument("direction " + std::to_string(d) +
                                    " needs a boundary condition on both faces");
      }
    }
  }

  /// @brief Ghost cells from the condition on face `(D, side)`.
  /// @param W Primitive state on the block's interior cells, extents (nvar, *spatial).
  /// @param system The physics, passed on to the condition.
  /// @param mesh The block, which supplies the indices.
  /// @param side 0 for the low face, 1 for the high face.
  /// @param ng Number of ghost cells.
  /// @param out Ghost slab to fill, extents (nvar, *ghost_extents<D>(ng)).
  /// @throws std::invalid_argument if the face has no condition.
  template <int D, Mesh M, class WView, class OutView>
    requires(0 <= D && D < ndim && M::ndim == ndim)
  void ghost_cells(const WView &W, const S &system, const M &mesh, int side, int ng,
                   const OutView &out) const {
    const auto &condition = faces_[D][side];
    if (!condition) {
      throw std::invalid_argument("face " + std::to_string(side) + " along direction " +
                                  std::to_string(D) + " has no boundary condition");
    }
    std::visit([&](const auto &c) { c.template ghost_cells<D>(W, system, mesh, side, ng, out); },
               *condition);
  }

private:
  Faces faces_;
};

static_assert(BoundaryCondition<Reflective, ShallowWater<2>>);
static_assert(BoundaryCondition<ZeroGradient, ShallowWater<2>>);
static_assert(BoundaryCondition<Dirichlet<3>, ShallowWater<2>>);

} // namespace fvkokkos
