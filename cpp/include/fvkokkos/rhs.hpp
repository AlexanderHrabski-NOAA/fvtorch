/// @file
/// @brief Right-hand sides: the semi-discrete time derivative `dU/dt` and its stable time step.
#pragma once

#include <concepts>
#include <stdexcept>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "fvkokkos/boundary.hpp"
#include "fvkokkos/decomposition.hpp"
#include "fvkokkos/mesh.hpp"
#include "fvkokkos/reconstruction.hpp"
#include "fvkokkos/riemann.hpp"
#include "fvkokkos/runtime.hpp"
#include "fvkokkos/systems.hpp"

namespace fvkokkos {

/// @brief Semi-discrete right-hand side `dU/dt = L(U)` of a conservation law. Mirrors the
/// Python `RHS` ABC.
///
/// The integrator calls it once per stage with the state on the block's interior cells and
/// nothing else. `rhs(U)` returns a fresh View with the time derivative, extents
/// (nvar, *spatial), and `rhs.max_dt(U)` the largest stable time step, the same on every
/// rank. It is stateless with respect to `U`.
template <class F>
concept RHS = requires {
  { F::ndim } -> std::convertible_to<int>;
  typename F::RealType;
} && requires(const F &f, const ConstStateView<F::ndim, typename F::RealType> &U) {
  { f(U) } -> std::same_as<StateView<F::ndim, typename F::RealType>>;
  { f.max_dt(U) } -> std::same_as<typename F::RealType>;
};

/// @brief Unsplit dimension-by-dimension finite-volume semi-discretization. Mirrors the
/// Python `FiniteVolume`.
///
/// Each direction contributes the flux difference across every cell and the system's
/// source along that direction; the contributions are summed. Per direction, the primitive
/// state is padded with ghost cells along that direction only. One face kernel then
/// reconstructs the face states, converts them back to conservative form with the static
/// fields on the faces, and stores them with the Riemann flux; one cell kernel adds the
/// source minus the flux difference. Each face value is computed once, so the scheme is
/// exactly conservative and a well-balanced source cancels the flux difference exactly.
///
/// A call converts to primitives and exchanges halos, the only communication, then calls
/// `tendency`, which uses Views alone. The state is assumed wet, as the system requires.
///
/// The constructor does what the Python `FiniteVolume.create` does: it checks the
/// boundaries and builds the static fields and cell widths of the block.
///
/// @tparam S The physics.
/// @tparam R Cell values to face states; its `ng` sets the halo and ghost width.
/// @tparam Riemann Face states to numerical fluxes.
/// @tparam Dc This rank's block, halo exchange and the global reduction for `max_dt`.
template <System S, Reconstruction R, RiemannSolver<S> Riemann, Decomposition Dc>
  requires(S::ndim == Dc::MeshType::ndim &&
           std::is_same_v<typename S::RealType, typename Dc::RealType>)
class FiniteVolume final {
public:
  /// @brief Number of spatial dimensions.
  static constexpr int ndim = S::ndim;

  /// @brief Number of variables.
  static constexpr int nvar = S::nvar;

  /// @brief Floating-point type of the state.
  using RealType = typename S::RealType;

  /// @brief The mesh type of the block.
  using MeshType = typename Dc::MeshType;

  /// @param system The physics.
  /// @param reconstruction Cell values to face states.
  /// @param riemann Face states to numerical fluxes.
  /// @param boundaries Ghost cells on the physical faces of the block.
  /// @param decomposition This rank's block, halo exchange and global reductions.
  /// @param cfl Courant number of `max_dt`. The default is below the limit 1/2 of MUSCL with
  /// forward Euler, which SSP Runge-Kutta methods inherit.
  /// @throws std::invalid_argument if the boundaries do not fit the block or `cfl` is not
  /// positive.
  FiniteVolume(const S &system, const R &reconstruction, const Riemann &riemann,
               const Boundaries<S> &boundaries, const Dc &decomposition, double cfl = 0.4)
      : system_(system), reconstruction_(reconstruction), riemann_(riemann),
        boundaries_(checked(boundaries, decomposition.mesh())), decomposition_(decomposition),
        static_(system.static_fields(decomposition.mesh())), dx_(widths(decomposition.mesh())),
        cfl_(cfl) {
    if (!(cfl > 0)) {
      throw std::invalid_argument("the Courant number must be positive");
    }
  }

  /// @brief The physics.
  [[nodiscard]] const S &system() const { return system_; }

  /// @brief The reconstruction.
  [[nodiscard]] const R &reconstruction() const { return reconstruction_; }

  /// @brief The decomposition.
  [[nodiscard]] const Dc &decomposition() const { return decomposition_; }

  /// @brief This rank's block.
  [[nodiscard]] const MeshType &mesh() const { return decomposition_.mesh(); }

  /// @brief The system's static fields on the block, owned by this object.
  [[nodiscard]] const typename S::StaticFields &static_fields() const { return static_; }

  /// @brief Cell width per direction.
  [[nodiscard]] const Kokkos::Array<RealType, ndim> &dx() const { return dx_; }

  /// @brief Courant number of `max_dt`.
  [[nodiscard]] double cfl() const { return cfl_; }

  /// @brief Time derivative of the state: primitives, halo exchange, then `tendency`.
  /// @param U Conservative state on the block's interior cells, extents (nvar, *spatial).
  /// @return Extents (nvar, *spatial).
  [[nodiscard]] StateView<ndim, RealType>
  operator()(const ConstStateView<ndim, RealType> &U) const {
    const auto W = to_primitive(U);
    const auto halos = decomposition_.halos(W, R::ng);
    return tendency(W, halos, static_, dx_);
  }

  /// @brief Time derivative from the primitive state and its halos, without communication.
  ///
  /// Ghost cells on physical faces come from the boundary conditions, all others from
  /// `halos`. The source along each direction uses the same face states and cell width as
  /// the flux difference.
  ///
  /// @param W Primitive state on the block's interior cells, extents (nvar, *spatial).
  /// @param halos Halos of `W`, `ng` cells wide, empty on physical faces.
  /// @param fields Static fields on the block's cells and faces.
  /// @param dx Cell width per direction.
  /// @return Extents (nvar, *spatial).
  [[nodiscard]] StateView<ndim, RealType> tendency(const ConstStateView<ndim, RealType> &W,
                                                   const Halos<ndim, RealType> &halos,
                                                   const typename S::StaticFields &fields,
                                                   const Kokkos::Array<RealType, ndim> &dx) const {
    using M = MeshType;
    using Real = RealType;
    using State = typename S::State;
    constexpr int ng = R::ng;
    const ScopedRegion region("fvkokkos::tendency");
    const M &mesh = this->mesh();
    const S system = system_;
    const R reconstruction = reconstruction_;
    const Riemann riemann = riemann_;
    const auto cell_extents = mesh.cell_extents();
    auto dUdt = M::template state_view<Real>("fvkokkos::FiniteVolume::dUdt", nvar, cell_extents);
    for_each_direction<ndim>([&](auto D) {
      // Pad along D only: the scheme is unsplit and never reads corner ghosts.
      const auto padded = M::template state_view<Real>("fvkokkos::FiniteVolume::padded", nvar,
                                                       mesh.template padded_extents<D>(ng));
      Kokkos::deep_copy(mesh.template interior<D>(padded, ng), W);
      for (int side = 0; side < 2; ++side) {
        const auto ghost = mesh.template ghost<D>(padded, side, ng);
        if (mesh.physical(D, side)) {
          boundaries_.template ghost_cells<D>(W, system, mesh, side, ng, ghost);
        } else {
          Kokkos::deep_copy(ghost, *halos[D][side]);
        }
      }

      const auto face_extents = mesh.template face_extents<D>();
      const auto F = M::template state_view<Real>("fvkokkos::FiniteVolume::F", nvar, face_extents);
      const auto U_left =
          M::template state_view<Real>("fvkokkos::FiniteVolume::U_left", nvar, face_extents);
      const auto U_right =
          M::template state_view<Real>("fvkokkos::FiniteVolume::U_right", nvar, face_extents);
      const auto faces = fields.faces[D];
      const int nx = face_extents[0];
      const auto s = M::template stride<D>(padded);
      const auto face_kernel =
          KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<ndim> &row) {
        // Padded by ng along D, so w[var][i] is the lowest cell of face i's stencil.
        const auto w = M::template rows<nvar>(padded, row);
        const auto f = M::template rows<nvar>(F, row);
        const auto u_left = M::template rows<nvar>(U_left, row);
        const auto u_right = M::template rows<nvar>(U_right, row);
        const auto fixed = faces.row(row);
        Kokkos::parallel_for(Kokkos::TeamVectorRange(team, nx), [=](int i) {
          State W_left;
          State W_right;
          for (int var = 0; var < nvar; ++var) {
            Stencil<Real, ng> stencil{};
            for (int k = 0; k < 2 * ng; ++k) {
              stencil[k] = w[var][i + k * s];
            }
            const auto values = reconstruction.interface_states(stencil);
            W_left[var] = values.left;
            W_right[var] = values.right;
          }
          const State left = system.to_conservative(W_left, fixed[i]);
          const State right = system.to_conservative(W_right, fixed[i]);
          const State flux = riemann.template flux<D>(system, left, right);
          for (int var = 0; var < nvar; ++var) {
            f[var][i] = flux[var];
            u_left[var][i] = left[var];
            u_right[var][i] = right[var];
          }
        });
      };
      M::for_each_row("fvkokkos::FiniteVolume::faces", face_extents, face_kernel);

      const Real width = dx[D];
      const auto up = M::template stride<D>(F);
      const auto cell_kernel =
          KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<ndim> &row) {
        // Face i is the lower face of cell i along D, and face i + up its upper face.
        const auto f = M::template rows<nvar>(F, row);
        const auto u_left = M::template rows<nvar>(U_left, row);
        const auto u_right = M::template rows<nvar>(U_right, row);
        const auto fixed = faces.row(row);
        const auto out = M::template rows<nvar>(dUdt, row);
        Kokkos::parallel_for(Kokkos::TeamVectorRange(team, cell_extents[0]), [=](int i) {
          // Inside a cell: the right state of its lower face, the left of its upper face.
          State U_lower;
          State U_upper;
          for (int var = 0; var < nvar; ++var) {
            U_lower[var] = u_right[var][i];
            U_upper[var] = u_left[var][i + up];
          }
          const State source =
              system.template source<D>(U_lower, U_upper, fixed[i], fixed[i + up], width);
          for (int var = 0; var < nvar; ++var) {
            const Real previous = D == 0 ? Real(0) : out[var][i];
            const Real difference = f[var][i + up] - f[var][i];
            out[var][i] = previous + source[var] - difference / width;
          }
        });
      };
      M::for_each_row("fvkokkos::FiniteVolume::cells", cell_extents, cell_kernel);
    });
    return dUdt;
  }

  /// @brief Unsplit CFL time step `cfl / max(sum_d a_d / dx_d)` over all ranks.
  ///
  /// `a_d` is the system's fastest wave speed along `d` in each cell.
  /// @param U Conservative state on the block's interior cells, extents (nvar, *spatial).
  [[nodiscard]] RealType max_dt(const ConstStateView<ndim, RealType> &U) const {
    using M = MeshType;
    using Real = RealType;
    const S system = system_;
    const Kokkos::Array<Real, ndim> dx = dx_;
    const auto extents = mesh().cell_extents();
    const auto rate = M::template field_view<Real>("fvkokkos::FiniteVolume::rate", extents);
    const auto kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<ndim> &row) {
      const auto u = M::template rows<nvar>(U, row);
      Real *out = M::row(rate, row);
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team, extents[0]), [=](int i) {
        typename S::State state;
        for (int var = 0; var < nvar; ++var) {
          state[var] = u[var][i];
        }
        Real sum = 0;
        for_each_direction<ndim>(
            [&](auto D) { sum += system.template max_wave_speed<D>(state) / dx[D]; });
        out[i] = sum;
      });
    };
    M::for_each_row("fvkokkos::FiniteVolume::max_dt", extents, kernel);
    return static_cast<Real>(cfl_) / decomposition_.max(rate);
  }

private:
  /// Primitive state on the block's cells, with the static fields at the cell centers.
  [[nodiscard]] StateView<ndim, RealType>
  to_primitive(const ConstStateView<ndim, RealType> &U) const {
    using M = MeshType;
    const S system = system_;
    const auto cells = static_.cells;
    const auto extents = mesh().cell_extents();
    auto W = M::template state_view<RealType>("fvkokkos::FiniteVolume::W", nvar, extents);
    const auto kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<ndim> &row) {
      const auto u = M::template rows<nvar>(U, row);
      const auto w = M::template rows<nvar>(W, row);
      const auto fixed = cells.row(row);
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team, extents[0]), [=](int i) {
        typename S::State state;
        for (int var = 0; var < nvar; ++var) {
          state[var] = u[var][i];
        }
        const typename S::State primitive = system.to_primitive(state, fixed[i]);
        for (int var = 0; var < nvar; ++var) {
          w[var][i] = primitive[var];
        }
      });
    };
    M::for_each_row("fvkokkos::FiniteVolume::to_primitive", extents, kernel);
    return W;
  }

  static Boundaries<S> checked(const Boundaries<S> &boundaries, const MeshType &mesh) {
    boundaries.check(mesh);
    return boundaries;
  }

  static Kokkos::Array<RealType, ndim> widths(const MeshType &mesh) {
    Kokkos::Array<RealType, ndim> dx{};
    for (int d = 0; d < ndim; ++d) {
      dx[d] = mesh.template length_scale<RealType>(d);
    }
    return dx;
  }

  S system_;
  R reconstruction_;
  Riemann riemann_;
  Boundaries<S> boundaries_;
  Dc decomposition_;
  typename S::StaticFields static_;
  Kokkos::Array<RealType, ndim> dx_;
  double cfl_;
};

static_assert(RHS<FiniteVolume<ShallowWater<2>, MUSCL<>, Rusanov, SerialDecomposition<2>>>);
static_assert(RHS<FiniteVolume<ShallowWater<3, double>, PiecewiseConstant, Rusanov,
                               CartesianDecomposition<3, double>>>);

} // namespace fvkokkos
