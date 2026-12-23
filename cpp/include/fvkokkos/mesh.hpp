/// @file
/// @brief Structured meshes: the global domain, this rank's block of it, and index helpers.
#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <Kokkos_Core.hpp>

#include "fvkokkos/runtime.hpp"

namespace fvkokkos {

/// @brief Logically rectangular block of cells within a global domain. Mirrors the concrete
/// part of the Python `Mesh`.
///
/// The state has extents (nvar, *spatial) with x fastest, so direction `d` (x=0, y=1, ...)
/// is View axis `N - d`. This class is the only place that translates a direction to an
/// axis. It hands out three kinds of helper so no other code writes one:
///
/// - bulk helpers (`slab`, `interior`, `ghost`, `edge`), host functions returning subviews,
///   for copies into and out of padded arrays;
/// - row helpers (`for_each_row`, `row_loop`, `rows`, `row`, `stride`), for stencil kernels:
///   pointers to rows of cells contiguous along x, and the stride to the next cell along `D`;
/// - pointwise helpers (`lower_faces`, `at`, ...), device functions on one physics-order
///   `Index`, for kernels launched by `for_each`.
///
/// Padded arrays carry `ng` ghost cells along one direction only, since the scheme is
/// unsplit and never needs corner ghosts. Geometry is left to derived classes.
///
/// @tparam N Number of spatial dimensions.
template <int N> class MeshBase {
  static_assert(N >= 1, "a mesh needs at least one direction");

public:
  /// @brief Number of spatial dimensions.
  static constexpr int ndim = N;

  /// @brief Cells per direction in the whole domain, in physics order (x first).
  [[nodiscard]] const std::array<int, N> &global_shape() const { return global_shape_; }

  /// @brief Global index of this block's first cell in each direction.
  [[nodiscard]] const std::array<int, N> &start() const { return start_; }

  /// @brief Cells per direction in this block.
  [[nodiscard]] const std::array<int, N> &shape() const { return shape_; }

  /// @brief Whether the domain wraps around in each direction.
  [[nodiscard]] const std::array<bool, N> &periodic() const { return periodic_; }

  /// @brief View axis along direction `d`.
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr int axis(int d) {
    // Axis 0 is the variables and x is the fastest, i.e. last, spatial axis.
    return N - d;
  }

  /// @brief Whether the low (`side = 0`) or high (`side = 1`) face along `d` is a physical
  /// boundary: not periodic and at the end of the domain.
  [[nodiscard]] bool physical(int d, int side) const {
    const bool at_end = side == 0 ? start_[d] == 0 : start_[d] + shape_[d] == global_shape_[d];
    return at_end && !periodic_[d];
  }

  /// @brief Where this block's (nvar, *spatial) array sits in the global array.
  /// @param nvar Length of the leading axis, which the block shares with the global array.
  /// @return `(global_shape, offset)` in View-axis order: the extents of the global
  /// (nvar, *spatial) array and the global index of this block's first element.
  [[nodiscard]] std::pair<std::array<int, N + 1>, std::array<int, N + 1>>
  placement(int nvar) const {
    std::array<int, N + 1> shape{};
    std::array<int, N + 1> offset{};
    shape[0] = nvar;
    for (int d = 0; d < N; ++d) {
      shape[axis(d)] = global_shape_[d];
      offset[axis(d)] = start_[d];
    }
    return {shape, offset};
  }

  // Bulk helpers.

  /// @brief Subview selecting `start:stop` along direction `D` and everything else.
  /// @param v View with extents (nvar, *spatial).
  template <int D, class View> [[nodiscard]] static auto slab(const View &v, int start, int stop) {
    static_assert(0 <= D && D < N, "no such direction");
    static_assert(View::rank() == N + 1, "expected extents (nvar, *spatial)");
    return slab_along<axis(D)>(v, Kokkos::pair<int, int>(start, stop),
                               std::make_integer_sequence<int, N + 1>{});
  }

  /// @brief Interior cells of an array padded by `ng` along `D`.
  template <int D, class View> [[nodiscard]] auto interior(const View &v, int ng) const {
    return slab<D>(v, ng, ng + shape_[D]);
  }

  /// @brief Low (`side = 0`) or high (`side = 1`) ghost cells of an array padded by `ng`
  /// along `D`.
  template <int D, class View> [[nodiscard]] auto ghost(const View &v, int side, int ng) const {
    const int n = shape_[D];
    return side == 0 ? slab<D>(v, 0, ng) : slab<D>(v, ng + n, 2 * ng + n);
  }

  /// @brief The `width` cells of an unpadded block nearest its low (`side = 0`) or high
  /// (`side = 1`) face along `D`.
  /// @throws std::invalid_argument if the edge does not fit in the block.
  template <int D, class View> [[nodiscard]] auto edge(const View &v, int side, int width) const {
    const int n = shape_[D];
    if (width < 1 || width > n) {
      throw std::invalid_argument("an edge of " + std::to_string(width) +
                                  " cells does not fit in " + std::to_string(n) + " cells");
    }
    return side == 0 ? slab<D>(v, 0, width) : slab<D>(v, n - width, n);
  }

  /// @brief Subview of variable `var`, extents (*spatial): the analogue of `U[var]`.
  /// @param v View with extents (nvar, *spatial).
  template <class View> [[nodiscard]] static auto variable(const View &v, int var) {
    static_assert(View::rank() == N + 1, "expected extents (nvar, *spatial)");
    return variable_of(v, var, std::make_integer_sequence<int, N>{});
  }

  // Pointwise helpers.

  /// @brief Lower face along `D` of a cell, in a face array with `n + 1` faces.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr Index<N> lower_faces(Index<N> cell) {
    return cell;
  }

  /// @brief Upper face along `D` of a cell, in a face array with `n + 1` faces.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static constexpr Index<N> upper_faces(Index<N> cell) {
    cell[D] += 1;
    return cell;
  }

  /// @brief Interior cell that a ghost cell mirrors across the low (`side = 0`) or high
  /// (`side = 1`) face along `D`: the cell `k` places inside the face for the ghost `k`
  /// places outside it.
  /// @param ghost Index into a ghost slab with `ng` cells along `D`, in increasing order.
  /// @return Index into the unpadded block.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr Index<N> mirror_cells(Index<N> ghost, int side,
                                                                       int ng) const {
    // Low slab cell k lies ng - k places outside the face, high slab cell k lies k + 1.
    ghost[D] = side == 0 ? ng - 1 - ghost[D] : shape_[D] - 1 - ghost[D];
    return ghost;
  }

  /// @brief Interior cell next to the low (`side = 0`) or high (`side = 1`) face along `D`,
  /// in line with a ghost cell.
  /// @param ghost Index into a ghost slab along `D`.
  /// @return Index into the unpadded block.
  template <int D>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr Index<N> edge_cells(Index<N> ghost,
                                                                     int side) const {
    ghost[D] = side == 0 ? 0 : shape_[D] - 1;
    return ghost;
  }

  /// @brief Element `var` at physics-order index `i` of a View with extents (nvar, *spatial).
  template <class View>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static decltype(auto) at(const View &v, int var,
                                                                const Index<N> &i) {
    return at_axes(v, i, std::make_integer_sequence<int, N>{}, var);
  }

  /// @brief Element at physics-order index `i` of a View with extents (*spatial).
  template <class View>
  [[nodiscard]] KOKKOS_INLINE_FUNCTION static decltype(auto) at(const View &v, const Index<N> &i) {
    return at_axes(v, i, std::make_integer_sequence<int, N>{});
  }

  // Extents, allocation, and iteration. Extents are in physics order.

  /// @brief Cells per direction.
  [[nodiscard]] Index<N> cell_extents() const { return grown(0); }

  /// @brief Faces normal to `D`: `n + 1` along `D` and `n` along every other direction.
  template <int D> [[nodiscard]] Index<N> face_extents() const {
    Index<N> e = grown(0);
    e[D] += 1;
    return e;
  }

  /// @brief Cells of a ghost slab or halo: `ng` along `D` and the block's cells along every
  /// other direction.
  template <int D> [[nodiscard]] Index<N> ghost_extents(int ng) const {
    Index<N> e = grown(0);
    e[D] = ng;
    return e;
  }

  /// @brief Vertices per direction, `n + 1`.
  [[nodiscard]] Index<N> vertex_extents() const { return grown(1); }

  /// @brief Cells of an array padded by `ng` along `D`.
  template <int D> [[nodiscard]] Index<N> padded_extents(int ng) const {
    Index<N> e = grown(0);
    e[D] += 2 * ng;
    return e;
  }

  /// @brief Uninitialized View with extents (nvar, *extents).
  template <class Real>
  [[nodiscard]] static StateView<N, Real> state_view(const std::string &label, int nvar,
                                                     const Index<N> &extents) {
    return allocate<StateView<N, Real>>(label, extents, std::make_integer_sequence<int, N>{},
                                        static_cast<std::size_t>(nvar));
  }

  /// @brief Uninitialized View with extents (*extents).
  template <class Real>
  [[nodiscard]] static FieldView<N, Real> field_view(const std::string &label,
                                                     const Index<N> &extents) {
    return allocate<FieldView<N, Real>>(label, extents, std::make_integer_sequence<int, N>{});
  }

  /// @brief Parallel loop calling `f(Index<N>)` once for each index within `extents`.
  template <class F>
  static void for_each(const std::string &label, const Index<N> &extents, const F &f) {
    const Kokkos::Array<std::int64_t, N> begin{};
    Kokkos::Array<std::int64_t, N> end{};
    for (int d = 0; d < N; ++d) {
      end[axis(d) - 1] = extents[d];
    }
    Kokkos::parallel_for(label, Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<N>>(begin, end),
                         PhysicsOrder<F>{f});
  }

  // Rows. A row is the cells or faces contiguous along x at one position in every other
  // direction. Rows are numbered with y fastest.

  /// @brief One row's team, passed by `for_each_row`.
  using RowTeam = Kokkos::TeamPolicy<ExecutionSpace>::member_type;

  /// @brief Parallel loop calling `f(team, r)` once for each row `r` within `extents`.
  ///
  /// `f` resolves the row's pointers, then loops over x with `row_loop`.
  template <class F>
  static void for_each_row(const std::string &label, const Index<N> &extents, const F &f) {
    int count = 1;
    for (int d = 1; d < N; ++d) {
      count *= extents[d];
    }
    const auto kernel = KOKKOS_LAMBDA(const RowTeam &team) { f(team, team.league_rank()); };
    if constexpr (on_host) {
      // One thread per row, whose x loop is SIMD.
      Kokkos::parallel_for(label, Kokkos::TeamPolicy<ExecutionSpace>(count, 1), kernel);
    } else {
      Kokkos::parallel_for(label, Kokkos::TeamPolicy<ExecutionSpace>(count, Kokkos::AUTO), kernel);
    }
  }

  /// @brief Loop calling `f(i)` for `i` in `[0, n)` along a row: SIMD on a CPU, spread over the
  /// team's threads and vector lanes on a GPU.
  ///
  /// Iterations must be independent: the compiler is told so and does not check.
  template <class F>
  KOKKOS_FORCEINLINE_FUNCTION static void row_loop(const RowTeam &team, int n, const F &f) {
    if constexpr (on_host) {
#pragma omp simd
      for (int i = 0; i < n; ++i) {
        // A call left in the loop prevents SIMD.
#ifdef __clang__
        [[clang::always_inline]]
#endif
        f(i);
      }
    } else {
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team, n), f);
    }
  }

  /// @brief Pointers to the start of row `r` of each variable.
  /// @tparam Nvar Number of variables.
  /// @param v Contiguous View with extents (nvar, *spatial).
  template <int Nvar, class View>
  [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION static auto rows(const View &v, int r) {
    static_assert(View::rank() == N + 1, "expected extents (nvar, *spatial)");
    KOKKOS_ASSERT(v.span_is_contiguous());
    Kokkos::Array<typename View::pointer_type, Nvar> p{};
    for (int var = 0; var < Nvar; ++var) {
      p[var] = v.data() + var * v.stride(0) + r * v.extent(N);
    }
    return p;
  }

  /// @brief Pointer to the start of row `r` of a field.
  /// @param v Contiguous View with extents (*spatial).
  template <class View>
  [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION static auto row(const View &v, int r) {
    static_assert(View::rank() == N, "expected extents (*spatial)");
    KOKKOS_ASSERT(v.span_is_contiguous());
    return v.data() + r * v.extent(N - 1);
  }

  /// @brief Distance in memory between neighbors along `D`.
  /// @param v View with extents (nvar, *spatial).
  template <int D, class View>
    requires(0 <= D && D < N)
  [[nodiscard]] KOKKOS_FORCEINLINE_FUNCTION static std::ptrdiff_t stride(const View &v) {
    static_assert(View::rank() == N + 1, "expected extents (nvar, *spatial)");
    return static_cast<std::ptrdiff_t>(v.stride(axis(D)));
  }

  /// @brief Mean of each cell's `2^N` corner values.
  /// @param V Values at the vertices, extents (nvar, *vertices) with `n + 1` per direction.
  /// @return Extents (nvar, *spatial).
  template <class View> [[nodiscard]] auto vertex_to_cells(const View &V) const {
    return average_corners<(1u << N) - 1>("fvkokkos::vertex_to_cells", V, cell_extents());
  }

  /// @brief Mean of the corner values of each face normal to `D`.
  /// @param V Values at the vertices, extents (nvar, *vertices) with `n + 1` per direction.
  /// @return `n + 1` faces along `D` and `n` cells along every other direction.
  template <int D, class View> [[nodiscard]] auto vertex_to_faces(const View &V) const {
    return average_corners<((1u << N) - 1) & ~(1u << D)>("fvkokkos::vertex_to_faces", V,
                                                         face_extents<D>());
  }

protected:
  MeshBase(const std::array<int, N> &global_shape, const std::array<int, N> &start,
           const std::array<int, N> &shape, const std::array<bool, N> &periodic)
      : global_shape_(global_shape), start_(start), shape_(shape), periodic_(periodic) {}

private:
  static constexpr bool on_host = std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

  std::array<int, N> global_shape_;
  std::array<int, N> start_;
  std::array<int, N> shape_;
  std::array<bool, N> periodic_;

  /// Kernel functor: MDRange passes View-axis indices, `f` receives physics order.
  template <class F> struct PhysicsOrder {
    F f;

    template <class... I> KOKKOS_INLINE_FUNCTION void operator()(I... i) const {
      const Kokkos::Array<int, N> axes{static_cast<int>(i)...};
      Index<N> index;
      for (int d = 0; d < N; ++d) {
        index[d] = axes[axis(d) - 1];
      }
      f(index);
    }
  };

  template <int Axis, class View, int... K>
  static auto slab_along(const View &v, Kokkos::pair<int, int> range,
                         std::integer_sequence<int, K...>) {
    return Kokkos::subview(v, cut_or_all<K == Axis>(range)...);
  }

  template <class View, int... K>
  static auto variable_of(const View &v, int var, std::integer_sequence<int, K...>) {
    return Kokkos::subview(v, var, (static_cast<void>(K), Kokkos::ALL)...);
  }

  template <bool Cut> static constexpr auto cut_or_all(Kokkos::pair<int, int> range) {
    if constexpr (Cut) {
      return range;
    } else {
      return Kokkos::ALL;
    }
  }

  // Spatial View axis k + 1 is direction N - 1 - k; `leading` is the variable, if any.
  template <class View, int... K, class... Leading>
  KOKKOS_INLINE_FUNCTION static decltype(auto)
  at_axes(const View &v, const Index<N> &i, std::integer_sequence<int, K...>, Leading... leading) {
    return v(leading..., i[N - 1 - K]...);
  }

  template <class View, int... K, class... Leading>
  static View allocate(const std::string &label, const Index<N> &extents,
                       std::integer_sequence<int, K...>, Leading... leading) {
    return View(Kokkos::view_alloc(Kokkos::WithoutInitializing, label), leading...,
                static_cast<std::size_t>(extents[N - 1 - K])...);
  }

  [[nodiscard]] Index<N> grown(int extra) const {
    Index<N> e;
    for (int d = 0; d < N; ++d) {
      e[d] = shape_[d] + extra;
    }
    return e;
  }

  /// Mean over the corners spanned by the directions in `Mask`, starting at vertex `i`.
  // Peeling the highest direction last reproduces Python's x-first chain of pairwise means.
  template <unsigned Mask, class View>
  KOKKOS_INLINE_FUNCTION static typename View::non_const_value_type
  corner_mean(const View &V, int var, Index<N> i) {
    using Real = typename View::non_const_value_type;
    if constexpr (Mask == 0) {
      return at(V, var, i);
    } else {
      constexpr int e = std::bit_width(Mask) - 1;
      constexpr unsigned rest = Mask & ~(1u << e);
      const Real lower = corner_mean<rest>(V, var, i);
      i[e] += 1;
      const Real upper = corner_mean<rest>(V, var, i);
      return Real(0.5) * (lower + upper);
    }
  }

  template <unsigned Mask, class View>
  static auto average_corners(const std::string &label, const View &V, const Index<N> &extents) {
    static_assert(View::rank() == N + 1, "expected extents (nvar, *vertices)");
    using Real = typename View::non_const_value_type;
    const int nvar = static_cast<int>(V.extent(0));
    auto out = state_view<Real>(label, nvar, extents);
    const auto kernel = KOKKOS_LAMBDA(const Index<N> &i) {
      for (int var = 0; var < nvar; ++var) {
        at(out, var, i) = corner_mean<Mask>(V, var, i);
      }
    };
    for_each(label, extents, kernel);
    return out;
  }
};

namespace detail {

template <class F, int... D>
KOKKOS_INLINE_FUNCTION constexpr void for_each_direction(const F &f,
                                                         std::integer_sequence<int, D...>) {
  (f(std::integral_constant<int, D>{}), ...);
}

} // namespace detail

/// @brief Calls `f(std::integral_constant<int, D>{})` for each direction `D = 0, ..., N - 1`,
/// in physics order, so `f` can pass `D` on as a template argument. Callable on the device.
template <int N, class F> KOKKOS_INLINE_FUNCTION constexpr void for_each_direction(const F &f) {
  detail::for_each_direction(f, std::make_integer_sequence<int, N>{});
}

/// @brief Uniform Cartesian block. Mirrors the Python `CartesianMesh`.
/// @tparam N Number of spatial dimensions.
template <int N> class CartesianMesh final : public MeshBase<N> {
  using Base = MeshBase<N>;

public:
  /// @param global_shape Cells per direction in the whole domain, in physics order.
  /// @param dx Cell width per direction.
  /// @param origin Coordinates of the domain's lower corner.
  /// @param periodic Whether the domain wraps around in each direction.
  /// @param start Global index of this block's first cell in each direction.
  /// @param shape Cells per direction in this block.
  /// @throws std::invalid_argument if a direction has no cells or the block leaves the
  /// domain.
  CartesianMesh(const std::array<int, N> &global_shape, const std::array<double, N> &dx,
                const std::array<double, N> &origin, const std::array<bool, N> &periodic,
                const std::array<int, N> &start, const std::array<int, N> &shape)
      : Base(global_shape, start, shape, periodic), dx_(dx), origin_(origin) {
    for (int d = 0; d < N; ++d) {
      if (shape[d] < 1) {
        throw std::invalid_argument("every direction needs at least one cell");
      }
      if (start[d] < 0 || start[d] + shape[d] > global_shape[d]) {
        throw std::invalid_argument("the block must lie inside the domain");
      }
    }
  }

  /// @brief Mesh whose block is the entire domain.
  [[nodiscard]] static CartesianMesh whole(const std::array<int, N> &global_shape,
                                           const std::array<double, N> &dx,
                                           const std::array<double, N> &origin,
                                           const std::array<bool, N> &periodic) {
    return CartesianMesh(global_shape, dx, origin, periodic, std::array<int, N>{}, global_shape);
  }

  /// @brief The same domain restricted to cells `start` to `start + shape`.
  [[nodiscard]] CartesianMesh block(const std::array<int, N> &start,
                                    const std::array<int, N> &shape) const {
    return CartesianMesh(this->global_shape(), dx_, origin_, this->periodic(), start, shape);
  }

  /// @brief Cell width per direction.
  [[nodiscard]] const std::array<double, N> &dx() const { return dx_; }

  /// @brief Coordinates of the domain's lower corner.
  [[nodiscard]] const std::array<double, N> &origin() const { return origin_; }

  /// @brief Cell-center coordinates (x first), global, each with extents (*spatial).
  template <class Real> [[nodiscard]] std::array<FieldView<N, Real>, N> coords() const {
    return grid<Real>("fvkokkos::coords", 0.5, this->cell_extents());
  }

  /// @brief Vertex coordinates (x first), global, `n + 1` points per direction.
  template <class Real> [[nodiscard]] std::array<FieldView<N, Real>, N> vertex_coords() const {
    return grid<Real>("fvkokkos::vertex_coords", 0.0, this->vertex_extents());
  }

  /// @brief Cell volume.
  template <class Real> [[nodiscard]] Real cell_volume() const {
    double volume = 1.0;
    for (int d = 0; d < N; ++d) {
      volume *= dx_[d];
    }
    return static_cast<Real>(volume);
  }

  /// @brief Area of the faces normal to `d` (1 in 1D).
  template <class Real> [[nodiscard]] Real face_area(int d) const {
    double area = 1.0;
    for (int e = 0; e < N; ++e) {
      if (e != d) {
        area *= dx_[e];
      }
    }
    return static_cast<Real>(area);
  }

  /// @brief Cell width `dx[d]`.
  template <class Real> [[nodiscard]] Real length_scale(int d) const {
    return static_cast<Real>(dx_[d]);
  }

private:
  /// Points `offset` cells past each global index, over `extents`.
  template <class Real>
  [[nodiscard]] std::array<FieldView<N, Real>, N> grid(const std::string &label, double offset,
                                                       const Index<N> &extents) const {
    std::array<FieldView<N, Real>, N> points;
    for (int d = 0; d < N; ++d) {
      auto x = Base::template field_view<Real>(label, extents);
      // Rounded to Real before the arithmetic, as torch does with Python scalars.
      const Real o = static_cast<Real>(origin_[d]);
      const Real w = static_cast<Real>(dx_[d]);
      const Real shift = static_cast<Real>(offset);
      const int s = this->start()[d];
      const auto kernel = KOKKOS_LAMBDA(const Index<N> &i) {
        Base::at(x, i) = o + (static_cast<Real>(s + i[d]) + shift) * w;
      };
      Base::for_each(label, extents, kernel);
      points[d] = x;
    }
    return points;
  }

  std::array<double, N> dx_;
  std::array<double, N> origin_;
};

/// @brief Structured mesh: a `MeshBase` with geometry. Mirrors the Python `Mesh` ABC.
template <class M>
concept Mesh =
    requires {
      { M::ndim } -> std::convertible_to<int>;
    } && std::derived_from<M, MeshBase<M::ndim>> &&
    requires(const M &m, const std::array<int, M::ndim> &a, int d) {
      { m.block(a, a) } -> std::same_as<M>;
      m.template coords<float>();
      m.template vertex_coords<float>();
      { m.template cell_volume<float>() } -> std::same_as<float>;
      { m.template face_area<float>(d) } -> std::same_as<float>;
      { m.template length_scale<float>(d) } -> std::same_as<float>;
    };

static_assert(Mesh<CartesianMesh<1>>);
static_assert(Mesh<CartesianMesh<2>>);
static_assert(Mesh<CartesianMesh<3>>);

} // namespace fvkokkos
