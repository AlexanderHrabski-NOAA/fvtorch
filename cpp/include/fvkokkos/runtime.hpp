/// @file
/// @brief Process context: the execution and memory spaces, and the View types on them.
///
/// The runtime is the single source of device and dtype. Here the device is the Kokkos
/// default execution space, and the dtype is the `Real` parameter of each View alias.
#pragma once

#include <Kokkos_Core.hpp>

namespace fvkokkos {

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
