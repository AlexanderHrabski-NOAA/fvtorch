/// @file
/// @brief Process context: which process this is, where its Views live, and the View types.
///
/// The runtime is the single source of device and dtype. Here the device is the Kokkos
/// default execution space, and the dtype is the `Real` parameter of each View alias.
#pragma once

#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include <mpi.h>

namespace fvkokkos {

/// @brief Execution context of this process: RAII owner of MPI and Kokkos. Mirrors the
/// Python `Runtime`.
///
/// Created once at startup and passed explicitly. The MPI launcher, or singleton MPI init
/// in a single process, takes the place of the Python launcher detection. Each process
/// drives the device numbered by its rank among the processes on its node.
class Runtime final {
public:
  /// @brief Initialize MPI (`MPI_THREAD_FUNNELED`), then Kokkos on this process's device.
  /// @param argc, argv The program's arguments; MPI removes those it consumes.
  /// @throws std::runtime_error if MPI cannot provide funneled threading.
  Runtime(int &argc, char **&argv);

  Runtime(const Runtime &) = delete;
  Runtime(Runtime &&) = delete;
  Runtime &operator=(const Runtime &) = delete;
  Runtime &operator=(Runtime &&) = delete;

  /// @brief Finalize Kokkos, free the communicator, then finalize MPI.
  ~Runtime();

  /// @brief Index of this process among all processes.
  [[nodiscard]] int rank() const { return rank_; }

  /// @brief Number of processes.
  [[nodiscard]] int world_size() const { return world_size_; }

  /// @brief Index of this process among the processes on its node, which picks its device.
  [[nodiscard]] int local_rank() const { return local_rank_; }

  /// @brief The solver's communicator, a duplicate of `MPI_COMM_WORLD`.
  [[nodiscard]] MPI_Comm comm() const { return comm_; }

private:
  int rank_ = 0;
  int world_size_ = 1;
  int local_rank_ = 0;
  MPI_Comm comm_ = MPI_COMM_NULL;
};

/// @brief The MPI datatype of `Real`, `float` or `double`.
template <class Real> [[nodiscard]] MPI_Datatype mpi_datatype() {
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                "only float and double have an MPI datatype here");
  if constexpr (std::is_same_v<Real, float>) {
    return MPI_FLOAT;
  } else {
    return MPI_DOUBLE;
  }
}

/// @brief A named Kokkos profiling region for the lifetime of the object, which Kokkos tools
/// and the driver's `--profile` time.
class ScopedRegion final {
public:
  /// @param name Region name, `fvkokkos::<what>`.
  explicit ScopedRegion(const std::string &name) { Kokkos::Profiling::pushRegion(name); }
  ScopedRegion(const ScopedRegion &) = delete;
  ScopedRegion(ScopedRegion &&) = delete;
  ScopedRegion &operator=(const ScopedRegion &) = delete;
  ScopedRegion &operator=(ScopedRegion &&) = delete;
  ~ScopedRegion() { Kokkos::Profiling::popRegion(); }
};

/// @brief Where kernels run.
using ExecutionSpace = Kokkos::DefaultExecutionSpace;

/// @brief Where Views live: the memory of `ExecutionSpace`.
using MemorySpace = ExecutionSpace::memory_space;

/// @brief Index of a cell, face, or vertex in physics order (x first).
template <int N> using Index = Kokkos::Array<int, N>;

/// @brief `T` with `N` pointer levels, the Kokkos data type of a rank-`N` View.
template <class T, int N> struct add_rank {
  using type = typename add_rank<T, N - 1>::type *;
};

template <class T> struct add_rank<T, 0> {
  using type = T;
};

template <class T, int N> using add_rank_t = typename add_rank<T, N>::type;

/// @brief One value per point, extents (..., ny, nx).
template <int N, class Real>
using FieldView = Kokkos::View<add_rank_t<Real, N>, Kokkos::LayoutRight, MemorySpace>;

/// @brief Read-only `FieldView`.
template <int N, class Real> using ConstFieldView = FieldView<N, const Real>;

/// @brief `nvar` values per point, extents (nvar, ..., ny, nx): the layout of `U`.
template <int N, class Real> using StateView = FieldView<N + 1, Real>;

/// @brief Read-only `StateView`.
template <int N, class Real> using ConstStateView = StateView<N, const Real>;

} // namespace fvkokkos
