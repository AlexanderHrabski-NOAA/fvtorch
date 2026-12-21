/// @file
/// @brief Domain decomposition: which rank owns which block, halo exchange, global
/// reductions.
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include "fvkokkos/mesh.hpp"
#include "fvkokkos/runtime.hpp"

namespace fvkokkos {

/// @brief One halo, extents (nvar, *ghost_extents<D>(ng)): a receive buffer or a subview of
/// the block's own cells, so it may be strided.
template <int N, class Real>
using HaloView = Kokkos::View<add_rank_t<const Real, N + 1>, Kokkos::LayoutStride, MemorySpace>;

/// @brief `halos[d][side]` lies beyond the low (`side = 0`) or high (`side = 1`) face along
/// `d`; empty if the face is physical.
template <int N, class Real>
using Halos = std::array<std::array<std::optional<HaloView<N, Real>>, 2>, N>;

/// @brief Balanced split of `n` cells into `parts` contiguous blocks. Mirrors the Python
/// `split`.
///
/// The first `n % parts` blocks get one extra cell.
/// @param n Number of cells.
/// @param parts Number of blocks, at most `n`.
/// @param index Which block, from 0.
/// @return `(start, size)` of block `index`.
/// @throws std::invalid_argument if a block would be empty or `index` is out of range.
[[nodiscard]] std::pair<int, int> split(int n, int parts, int index);

/// @brief Process grid that cuts the fewest faces. Mirrors the Python `process_grid`.
///
/// Among the ways to write `world_size` as a product of one factor per direction, with no
/// more ranks than cells in any direction, picks the one minimizing the number of faces
/// between blocks, `sum_d (dims[d] - 1) * prod_{e != d} N_e`. Ties go to the grid with fewer
/// ranks along x.
/// @param world_size Number of ranks.
/// @param global_shape Cells per direction in the whole domain, x first.
/// @return Ranks per direction, x first.
/// @throws std::invalid_argument if no grid fits.
[[nodiscard]] std::vector<int> process_grid(int world_size, const std::vector<int> &global_shape);

template <int N, class Real> class DecompositionBase;

/// @brief Halo exchange in flight between `begin_halo_exchange` and `finish_halo_exchange`,
/// the analogue of an array of MPI requests. Mirrors the Python `PendingHalos`.
///
/// It owns the per-call send and receive buffers and the requests. It is move-only, and
/// destroying it waits for any requests still open, so no buffer is freed under MPI.
template <int N, class Real> class PendingHalos final {
public:
  PendingHalos(const PendingHalos &) = delete;
  PendingHalos &operator=(const PendingHalos &) = delete;
  PendingHalos(PendingHalos &&) noexcept = default;
  PendingHalos &operator=(PendingHalos &&) = delete;

  ~PendingHalos() { wait(); }

private:
  friend class DecompositionBase<N, Real>;

  PendingHalos() = default;

  void wait() {
    if (!requests_.empty()) {
      MPI_Waitall(static_cast<int>(requests_.size()), requests_.data(), MPI_STATUSES_IGNORE);
      requests_.clear();
    }
  }

  /// Every halo: self-wrap subviews, and receive buffers to read after the wait.
  Halos<N, Real> halos_;
  std::vector<StateView<N, Real>> sent_;
  std::vector<MPI_Request> requests_;
};

/// @brief Split of the global domain into one block per rank, with halo exchange and global
/// reductions. The shared part of the Python `Decomposition` ABC.
///
/// This is the only component of the numerics that communicates between ranks. Derived
/// classes define the topology by passing the neighbor table to the constructor, and supply
/// `max` and `sum`; the halo exchange is shared.
///
/// Halos hold whatever is passed in, primitive variables in the solver. They cover the
/// faces of the block that are not physical: faces shared with another rank's block, and the
/// wrap-around faces of a periodic direction.
///
/// @tparam N Number of spatial dimensions.
/// @tparam Real Floating-point type of the exchanged state.
template <int N, class Real> class DecompositionBase {
public:
  /// @brief The mesh type of the blocks.
  using MeshType = CartesianMesh<N>;

  /// @brief Floating-point type of the exchanged state.
  using RealType = Real;

  /// @brief `neighbors[d][side]`, as returned by `neighbor`.
  using Neighbors = std::array<std::array<std::optional<int>, 2>, N>;

  /// @brief This rank's block, in global coordinates.
  [[nodiscard]] const MeshType &mesh() const { return mesh_; }

  /// @brief Index of this process.
  [[nodiscard]] int rank() const { return rank_; }

  /// @brief Rank owning the cells beyond the low (`side = 0`) or high (`side = 1`) face along
  /// `d`.
  ///
  /// This rank itself across a periodic direction with a single block, and empty exactly
  /// when the face is physical (`MeshBase::physical`).
  [[nodiscard]] std::optional<int> neighbor(int d, int side) const { return neighbors_[d][side]; }

  /// @brief Start the halo exchange in every direction at once.
  ///
  /// The directions are independent because the scheme never needs corner cells. The edges
  /// are packed into fresh contiguous buffers, then receives are posted before sends.
  ///
  /// @param W State on the block's interior cells, extents (nvar, *spatial). The block needs
  /// at least `ng` cells in every direction with a halo. It must outlive the exchange, since
  /// self-wrap halos are subviews of it.
  /// @param ng Halo width.
  /// @return Pass it to `finish_halo_exchange` before reading any halo.
  template <class View>
  [[nodiscard]] PendingHalos<N, Real> begin_halo_exchange(const View &W, int ng) const {
    static_assert(View::rank() == N + 1, "expected extents (nvar, *spatial)");
    const ScopedRegion region("fvkokkos::halo_post");
    const int nvar = static_cast<int>(W.extent(0));
    PendingHalos<N, Real> pending;
    std::vector<Message> messages;
    std::vector<StateView<N, Real>> received;
    for_each_direction<N>([&](auto D) {
      for (int side = 0; side < 2; ++side) {
        const std::optional<int> peer = neighbors_[D][side];
        if (peer == rank_) {
          // Wrapping onto itself: the low halo is the block's own high edge.
          pending.halos_[D][side] = mesh_.template edge<D>(W, 1 - side, ng);
        } else if (peer) {
          const auto extents = mesh_.template ghost_extents<D>(ng);
          auto sent = MeshType::template state_view<Real>("fvkokkos::halo_send", nvar, extents);
          auto buffer = MeshType::template state_view<Real>("fvkokkos::halo_recv", nvar, extents);
          Kokkos::deep_copy(sent, mesh_.template edge<D>(W, side, ng));
          messages.push_back({D, side, *peer});
          pending.sent_.push_back(sent);
          received.push_back(buffer);
          pending.halos_[D][side] = buffer;
        }
      }
    });
    if (messages.empty()) {
      return pending;
    }
    ExecutionSpace().fence("fvkokkos::DecompositionBase::begin_halo_exchange");
    post(messages, pending.sent_, received, pending.requests_);
    return pending;
  }

  /// @brief Wait for the messages of a halo exchange and return every halo.
  /// @param pending The exchange returned by `begin_halo_exchange`.
  /// @return `halos[d][side]` has `ng` cells along `d` and the block's cells along every
  /// other direction, the extents of a boundary ghost slab, or is empty on a physical face.
  [[nodiscard]] Halos<N, Real> finish_halo_exchange(PendingHalos<N, Real> pending) const {
    const ScopedRegion region("fvkokkos::halo_wait");
    pending.wait();
    return pending.halos_;
  }

  /// @brief Halo exchange without overlap: `begin_halo_exchange` then
  /// `finish_halo_exchange`.
  /// @param W State on the block's interior cells, extents (nvar, *spatial).
  /// @param ng Halo width.
  template <class View> [[nodiscard]] Halos<N, Real> halos(const View &W, int ng) const {
    return finish_halo_exchange(begin_halo_exchange(W, ng));
  }

protected:
  /// @param mesh This rank's block.
  /// @param rank Index of this process.
  /// @param comm Communicator of the halo exchange; `MPI_COMM_NULL` if no face has a
  /// neighbor other than this rank.
  /// @param neighbors Rank beyond each face, as returned by `neighbor`.
  DecompositionBase(const MeshType &mesh, int rank, MPI_Comm comm, const Neighbors &neighbors)
      : mesh_(mesh), rank_(rank), comm_(comm), neighbors_(neighbors) {}

  /// @brief Communicator of the halo exchange and reductions.
  [[nodiscard]] MPI_Comm comm() const { return comm_; }

  /// @brief Largest element of a contiguous View on this rank.
  template <class View> [[nodiscard]] static Real local_max(const View &x) {
    Real result{};
    const auto *data = x.data();
    const auto kernel = KOKKOS_LAMBDA(std::size_t k, Real &m) { m = Kokkos::max(m, data[k]); };
    Kokkos::parallel_reduce("fvkokkos::local_max", contiguous_range(x), kernel,
                            Kokkos::Max<Real>(result));
    return result;
  }

  /// @brief Sum of the elements of a contiguous View on this rank.
  template <class View> [[nodiscard]] static Real local_sum(const View &x) {
    Real result{};
    const auto *data = x.data();
    const auto kernel = KOKKOS_LAMBDA(std::size_t k, Real &s) { s += data[k]; };
    Kokkos::parallel_reduce("fvkokkos::local_sum", contiguous_range(x), kernel,
                            Kokkos::Sum<Real>(result));
    return result;
  }

private:
  /// One halo slab exchanged with `peer` across face `(d, side)` of this block.
  struct Message {
    int d;
    int side;
    int peer;
  };

  /// Message tag naming the face of the receiving block the slab belongs to.
  static int tag(int d, int receiving_side) { return (2 * d) + receiving_side; }

  /// Flat range over the elements of a View whose span is contiguous.
  template <class View> static Kokkos::RangePolicy<ExecutionSpace> contiguous_range(const View &x) {
    if (!x.span_is_contiguous()) {
      throw std::invalid_argument("a reduction needs a contiguous View");
    }
    return {0, x.span()};
  }

  /// Posts the receives of every message, then its sends, appending the requests.
  ///
  /// The slab received for message `i` belongs to face `(d, side)` of this block; the slab
  /// sent lands on face `(d, 1 - side)` of the peer. Sends are posted in the order of the
  /// face they land on, as in the Python, so the messages between two ranks also match in
  /// order.
  void post(const std::vector<Message> &messages, const std::vector<StateView<N, Real>> &sent,
            const std::vector<StateView<N, Real>> &received,
            std::vector<MPI_Request> &requests) const {
    MPI_Datatype type = mpi_datatype<Real>();
    for (std::size_t i = 0; i < messages.size(); ++i) {
      const Message &m = messages[i];
      MPI_Request &request = requests.emplace_back();
      MPI_Irecv(received[i].data(), static_cast<int>(received[i].size()), type, m.peer,
                tag(m.d, m.side), comm_, &request);
    }
    // Each face has at most one message, so the keys are distinct.
    std::vector<std::size_t> order(messages.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const Message &ma = messages[a];
      const Message &mb = messages[b];
      return std::pair(ma.d, 1 - ma.side) < std::pair(mb.d, 1 - mb.side);
    });
    for (const std::size_t i : order) {
      const Message &m = messages[i];
      MPI_Request &request = requests.emplace_back();
      MPI_Isend(sent[i].data(), static_cast<int>(sent[i].size()), type, m.peer,
                tag(m.d, 1 - m.side), comm_, &request);
    }
  }

  MeshType mesh_;
  int rank_;
  MPI_Comm comm_;
  Neighbors neighbors_;
};

namespace detail {

/// Throws unless `mesh` covers the whole domain.
template <int N> void check_whole(const CartesianMesh<N> &mesh) {
  for (int d = 0; d < N; ++d) {
    if (mesh.start()[d] != 0 || mesh.shape()[d] != mesh.global_shape()[d]) {
      throw std::invalid_argument("a decomposition starts from a mesh of the whole domain");
    }
  }
}

} // namespace detail

/// @brief A single process covering the whole domain. Mirrors the Python
/// `SerialDecomposition`.
///
/// Periodic directions wrap the block onto itself; every other face is physical. It never
/// calls MPI.
///
/// @tparam N Number of spatial dimensions.
/// @tparam Real Floating-point type of the exchanged state.
template <int N, class Real = float>
class SerialDecomposition final : public DecompositionBase<N, Real> {
  using Base = DecompositionBase<N, Real>;

public:
  /// @param mesh The whole domain.
  /// @throws std::invalid_argument if `mesh` is a block of a larger domain.
  explicit SerialDecomposition(const CartesianMesh<N> &mesh)
      : Base(whole(mesh), 0, MPI_COMM_NULL, neighbors(mesh)) {}

  /// @brief Largest element of a contiguous View.
  template <class View> [[nodiscard]] Real max(const View &x) const {
    const ScopedRegion region("fvkokkos::max");
    return Base::local_max(x);
  }

  /// @brief Sum of the elements of a contiguous View.
  template <class View> [[nodiscard]] Real sum(const View &x) const { return Base::local_sum(x); }

private:
  static CartesianMesh<N> whole(const CartesianMesh<N> &mesh) {
    detail::check_whole(mesh);
    return mesh;
  }

  /// Rank 0 across a periodic direction, else none.
  static typename Base::Neighbors neighbors(const CartesianMesh<N> &mesh) {
    typename Base::Neighbors table;
    for (int d = 0; d < N; ++d) {
      if (mesh.periodic()[d]) {
        table[d] = {0, 0};
      }
    }
    return table;
  }
};

/// @brief Cartesian process grid with one block per rank. Mirrors the Python
/// `CartesianDecomposition`.
///
/// Rank `r` sits at grid position `coords`, with x varying fastest:
/// `coords[d] = (r / prod(dims[:d])) % dims[d]`. Each direction is split into `split`
/// blocks, so block sizes differ by at most one cell. Neighbors across a periodic direction
/// wrap around the grid. Construction does not communicate; the halo exchange and the
/// reductions use the runtime's communicator.
///
/// @tparam N Number of spatial dimensions.
/// @tparam Real Floating-point type of the exchanged state.
template <int N, class Real = float>
class CartesianDecomposition final : public DecompositionBase<N, Real> {
  using Base = DecompositionBase<N, Real>;

public:
  /// @param runtime Supplies this process's rank, the number of ranks and the communicator.
  /// @param domain The whole domain.
  /// @param dims Ranks per direction, x first. Their product is the number of ranks.
  /// @throws std::invalid_argument if `domain` is not whole or `dims` does not fit.
  CartesianDecomposition(const Runtime &runtime, const CartesianMesh<N> &domain,
                         const std::array<int, N> &dims)
      : Base(block(runtime, domain, dims), runtime.rank(), runtime.comm(),
             neighbors(runtime.rank(), domain, dims)),
        domain_(domain), dims_(dims), world_size_(runtime.world_size()) {}

  /// @brief Decomposition of `domain` over the ranks of `runtime`.
  /// @param runtime Supplies this process's rank and the number of ranks.
  /// @param domain The whole domain.
  /// @param dims Ranks per direction, x first. Defaults to `process_grid`.
  [[nodiscard]] static CartesianDecomposition
  create(const Runtime &runtime, const CartesianMesh<N> &domain,
         const std::optional<std::array<int, N>> &dims = std::nullopt) {
    if (dims) {
      return {runtime, domain, *dims};
    }
    const auto &shape = domain.global_shape();
    const std::vector<int> grid =
        process_grid(runtime.world_size(), std::vector<int>(shape.begin(), shape.end()));
    std::array<int, N> chosen{};
    for (int d = 0; d < N; ++d) {
      chosen[d] = grid[d];
    }
    return {runtime, domain, chosen};
  }

  /// @brief The whole domain.
  [[nodiscard]] const CartesianMesh<N> &domain() const { return domain_; }

  /// @brief Ranks per direction, x first.
  [[nodiscard]] const std::array<int, N> &dims() const { return dims_; }

  /// @brief Position of this rank in the process grid, x first.
  [[nodiscard]] std::array<int, N> coords() const { return grid_coords(this->rank(), dims_); }

  /// @brief Largest element of a contiguous View over all ranks: one all-reduce with MAX.
  template <class View> [[nodiscard]] Real max(const View &x) const {
    const ScopedRegion region("fvkokkos::max");
    return all_reduce(Base::local_max(x), MPI_MAX);
  }

  /// @brief Sum of the elements of a contiguous View over all ranks: one all-reduce with SUM.
  template <class View> [[nodiscard]] Real sum(const View &x) const {
    return all_reduce(Base::local_sum(x), MPI_SUM);
  }

private:
  [[nodiscard]] Real all_reduce(Real local, MPI_Op op) const {
    if (world_size_ == 1) {
      return local;
    }
    Real global{};
    MPI_Allreduce(&local, &global, 1, mpi_datatype<Real>(), op, this->comm());
    return global;
  }

  static std::array<int, N> grid_coords(int rank, const std::array<int, N> &dims) {
    std::array<int, N> coords{};
    int stride = 1;
    for (int d = 0; d < N; ++d) {
      coords[d] = (rank / stride) % dims[d];
      stride *= dims[d];
    }
    return coords;
  }

  static CartesianMesh<N> block(const Runtime &runtime, const CartesianMesh<N> &domain,
                                const std::array<int, N> &dims) {
    detail::check_whole(domain);
    int ranks = 1;
    for (int d = 0; d < N; ++d) {
      if (dims[d] < 1 || dims[d] > domain.global_shape()[d]) {
        throw std::invalid_argument("the grid has a direction without a cell for every rank");
      }
      ranks *= dims[d];
    }
    if (ranks != runtime.world_size()) {
      throw std::invalid_argument("the grid does not hold " + std::to_string(runtime.world_size()) +
                                  " ranks");
    }
    const std::array<int, N> coords = grid_coords(runtime.rank(), dims);
    std::array<int, N> start{};
    std::array<int, N> shape{};
    for (int d = 0; d < N; ++d) {
      std::tie(start[d], shape[d]) = split(domain.global_shape()[d], dims[d], coords[d]);
    }
    return domain.block(start, shape);
  }

  /// Rank one grid step down or up along each direction, wrapping if periodic.
  static typename Base::Neighbors neighbors(int rank, const CartesianMesh<N> &domain,
                                            const std::array<int, N> &dims) {
    const std::array<int, N> coords = grid_coords(rank, dims);
    typename Base::Neighbors table;
    for (int d = 0; d < N; ++d) {
      for (int side = 0; side < 2; ++side) {
        const int step = coords[d] + (2 * side) - 1;
        if (!domain.periodic()[d] && (step < 0 || step >= dims[d])) {
          continue;
        }
        std::array<int, N> other = coords;
        other[d] = (step + dims[d]) % dims[d];
        int peer = 0;
        int stride = 1;
        for (int e = 0; e < N; ++e) {
          peer += other[e] * stride;
          stride *= dims[e];
        }
        table[d][side] = peer;
      }
    }
    return table;
  }

  CartesianMesh<N> domain_;
  std::array<int, N> dims_;
  int world_size_;
};

/// @brief Split of the global domain into one block per rank, with halo exchange and global
/// reductions. Mirrors the Python `Decomposition` ABC.
template <class D>
concept Decomposition =
    requires {
      typename D::MeshType;
      typename D::RealType;
    } && std::derived_from<D, DecompositionBase<D::MeshType::ndim, typename D::RealType>> &&
    requires(const D &d, const FieldView<D::MeshType::ndim, typename D::RealType> &x) {
      { d.max(x) } -> std::same_as<typename D::RealType>;
      { d.sum(x) } -> std::same_as<typename D::RealType>;
    };

static_assert(Decomposition<SerialDecomposition<2>>);
static_assert(Decomposition<CartesianDecomposition<3, double>>);

} // namespace fvkokkos
