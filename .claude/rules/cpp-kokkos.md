---
paths:
  - "cpp/**"
---

# C++/Kokkos/MPI mirror

`cpp/` mirrors `src/fvtorch` in C++20 with Kokkos and MPI, as a performance baseline
for the distributed solver. `design.md` stays authoritative for both trees. This file
maps each of its rules onto C++ and lists the deliberate deviations. A design change
lands in both trees, or the gap is recorded here.

The mirror keeps the architecture: the same components with the same roles and names, the
same numerics, and the same results. There is one header per Python module with the same
name (`mesh.hpp`, `rhs.hpp`, `systems/shallow_water.hpp`, ...), in namespace `fvkokkos`.
Inside a component, signatures and loops follow C++ and Kokkos practice, not the Python's
whole-array operations. See "Kernels".

## Toolchain and layout

- Environment: `spack env activate fvtorch`. It provides Kokkos 5.3.1 (Serial
  backend, `cxxstd=20`), OpenMPI 5.0.11, mdspan, and Catch2 3.16.
- Compiler: `clang++` 22.1.8, the same version Kokkos was built with. C++20.
- Build: one `CMakeLists.txt`, no presets. `configure.sh` runs `ccmake` with a chosen
  compiler, into `cpp/build`; then `make`. `BUILD_TESTING=OFF` builds the driver alone,
  without Catch2. Use `find_package(Kokkos)`, `find_package(MPI COMPONENTS CXX)`, and
  `find_package(Catch2 3)`. Configure with the env active, so MPI is the env's OpenMPI and
  not Intel MPI.
- Warnings: `-Wall -Wextra -Wpedantic -Wshadow`.
- Optimization flags come from the build type and from Kokkos, whose `Kokkos_ARCH_*` setting
  supplies the instruction set. `CMakeLists.txt` adds only what `row_loop` needs:
  `-fno-math-errno`, or `sqrt` stays a scalar call, and `-fopenmp-simd`, which honors
  `#pragma omp simd` without the OpenMP runtime (`-qopenmp-simd` for icpx).
- Formatting and lint: clang-format and clang-tidy 22 from the LLVM apt repository
  (`/usr/bin`, not spack). `cpp/.clang-format` is based on LLVM with a 100-column
  limit, matching ruff. The pre-commit hook runs clang-format on `cpp/`. clang-tidy
  reads the build's `compile_commands.json`, so `CMakeLists.txt` sets
  `CMAKE_EXPORT_COMPILE_COMMANDS`. Call `run-clang-tidy-22`, because Intel oneAPI's
  `run-clang-tidy` comes first on PATH. The code stays free of `cpp/.clang-tidy`
  warnings. Fix a finding rather than adding `NOLINT`, and change the config, with a
  reason, only when a check conflicts with these rules.
- Layout:
  - `cpp/include/fvkokkos/*.hpp`: the library, header-only templates. `runtime.hpp`
    also holds the space aliases and `Index`, `FieldView`, and `StateView`.
  - `cpp/src/*.cpp`: non-template code only (`split`, `process_grid`, `Runtime`).
  - `cpp/tests/test_<module>.cpp`: tests, sharing `cpp/tests/main.cpp`, with helpers in
    `views.hpp` (host copies), `runtime.hpp` (the session runtime), and `states.hpp`
    (shared shallow-water states and bottoms).
  - `cpp/apps/run.cpp`: mirrors `run.py`, with the same options and report format,
    except `--device` and `--compile`, which have no C++ meaning (the device is the
    build's backend and everything is compiled). Arguments are parsed by hand.
  - `cpp/tools/read.py`: the Python reader of the C++ snapshots.
- Backend: Serial for now. OpenMP and CUDA builds follow, so every rule below keeps
  the code GPU-ready.

## Mapping principles

### Polymorphism

- **Static polymorphism.** Each Python ABC becomes a C++20 concept of the same name,
  in that module's header. Implementations are `final` classes. Follow each one with
  `static_assert(Concept<Impl>)`, so a broken implementation fails where it is defined.
  Components compose as template parameters, e.g.
  `FiniteVolume<System, Reconstruction, Riemann, Decomposition>`.
- **No virtual functions** in anything called inside a kernel or once per stage.
- **Inheritance for shared implementation**, where the Python ABC has concrete methods.
  The concept keeps the ABC's name and the base class is `<Name>Base`, since the two
  cannot share a name. Bases are non-virtual with protected constructors and private
  members, and the concept requires `std::derived_from` the base.
  - `MeshBase<N>` → `CartesianMesh<N>`: index helpers in the base, geometry in the
    derived class.
  - `DecompositionBase<N, Real>` → `SerialDecomposition`, `CartesianDecomposition`. The
    base holds the mesh, the neighbor table, and the halo exchange. Derived classes set
    the neighbors and supply `max` and `sum`.
  - `OutputBase` provides `time(frame)`.

### Compile time and runtime

- Compile time:
  - `N` (ndim) and `Real` (default `float`);
  - `nvar` and `ng`;
  - the direction `D` inside the RHS, iterated by a `for_each_direction<N>` helper over
    `std::integral_constant`;
  - reflection signs (`constexpr`);
  - limiter and bottom functor types;
  - the number of Dirichlet values.
- Runtime: mesh sizes, `dx`, `g`, `cfl`, and initial-condition parameters.
- **Runtime choices become types once, at the top.** The driver dispatches ndim,
  precision, and serial versus Cartesian decomposition to monomorphic instantiations.
  Per-face boundary conditions are a `std::variant`, visited on the host to launch a
  monomorphic kernel. Host-only choices taken at setup or per frame, such as an
  optional output, may stay runtime (`std::optional`).

### Objects and data

- **Frozen dataclass → immutable class.** The constructor validates and throws
  `std::invalid_argument`. Members are private, with `const` `[[nodiscard]]`
  accessors. Use `static_assert` for checks on template parameters. Objects are small
  and trivially copyable, so kernels capture them by value.
- **Tensor → `Kokkos::View`.** Both are reference-counted shallow handles with the same
  ownership semantics.
  - `(nvar, *spatial)` → a rank `N+1` `LayoutRight` View with extents
    `(nvar, ..., ny, nx)`, the same memory order as torch. Aliases are
    `StateView<N, Real>` and `ConstStateView<N, Real>`.
  - Inputs are const Views. A function returns only Views it freshly allocated.
  - Scratch Views are allocated per call with
    `view_alloc(WithoutInitializing, label)`.
- **Directions and axes.** Only `MeshBase` maps a direction to an axis
  (`axis(d) = N - d`). No other code writes an axis number, a `Kokkos::pair` slice, or
  View extents in axis order. Kernels index points by `Index<N>` (`Kokkos::Array<int, N>`)
  in physics order (x first), or by row and position along x. Kernels launch and address
  memory through the mesh's helpers, never a raw `MDRangePolicy` or `TeamPolicy`.

### GPU readiness

- Use `DefaultExecutionSpace` and its memory space. Mark device-callable code
  `KOKKOS_INLINE_FUNCTION`.
- Use `KOKKOS_LAMBDA` and copy members to locals first. `KOKKOS_CLASS_LAMBDA` copies
  all of `*this` into the kernel, so use it only on purpose.
- The host reads device Views only through `create_mirror_view_and_copy`, at output
  and in tests.
- Fence the execution space before MPI reads a packed buffer. Assume GPU-aware MPI:
  device pointers go straight to MPI.
- Label every kernel and View.
- The regions `run --profile` reports are `fvkokkos::ScopedRegion`s (Kokkos profiling
  regions): `fvkokkos::halo_post`, `halo_wait`, `max`, and `tendency`. The driver times
  them through the Kokkos Tools push/pop-region callbacks, so any Kokkos tool sees them too.

## Kernels

A kernel reads like the numerics: the loop, the stencil, and the scheme are in plain sight.
The face kernel of `FiniteVolume::tendency` is the reference:

```cpp
const auto face_kernel = KOKKOS_LAMBDA(const typename M::RowTeam &team, const Index<ndim> &row) {
  const auto w = M::template rows<nvar>(padded, row); // one pointer per variable
  const auto f = M::template rows<nvar>(F, row);
  M::row_loop(team, nx, [=](int i) {
    // read w[var][i + k * s], call the physics on values, write f[var][i]
  });
};
M::for_each_row("fvkokkos::FiniteVolume::faces", face_extents, face_kernel);
```

1. **Rows are the unit of work.** A kernel that runs every stage launches over rows and
   loops over x inside, two nested levels of parallelism. x is contiguous, so `row_loop` is
   SIMD on a CPU and spreads over the team's threads and vector lanes on a GPU.
2. **Resolve addressing once per row.** Get the pointers and the stride `s` along `D` from the
   mesh before the x loop. Inside it, index only `p[i]` and `p[i + k * s]`: no View access,
   `Index`, or axis logic.
3. **Memory in the loop body, physics in functions.** The loop body reads into local values,
   calls the physics, and writes the results. Limiters, reconstructions, conversions, fluxes,
   and sources take and return values (`Real`, `State`), never pointers, Views, or meshes.
   Accesses hidden in a nested function can lose the no-alias promise of `row_loop` and
   silently turn the loop scalar. Gathering static fields through `StaticRow` is the exception.
4. **No pass-through layers.** The loop body calls the physics directly. Do not add load,
   store, or forwarding helpers.
5. **Straight-line x loops.** Iterations are independent. No branch on data, early exit,
   allocation, or call that cannot be inlined. Loops over variables and stencil points have
   compile-time bounds.
6. **Use the simplest launch that fits.** A flat `RangePolicy` for elementwise updates and
   reductions over contiguous data, rows for stencils, and `Mesh::for_each` for setup and other
   code that is not hot. Use more of Kokkos (deeper nesting, scratch memory, `Kokkos::simd`)
   where a kernel gains from it.
7. **Check that hot kernels vectorize** with clang, and time them before and after a change.
   clang warns "loop not vectorized" when a row loop fails; treat that as an error.
   `-Rpass-analysis=loop-vectorize` gives the reason.
8. **`row_loop` is the one exception to native options** (`design.md`, "Performance"). Its host
   path is a loop with `#pragma omp simd` and a forced inline of the body, because
   `TeamVectorRange` leaves the loop scalar with clang and makes `tendency` 4 to 5 times slower.
   Do not write either in a kernel.

Raw pointers live only inside a kernel. Views own memory and cross every function and component
boundary.

## Components

| Module | C++ |
|---|---|
| `runtime` | `Runtime`: RAII owner of MPI and Kokkos |
| `mesh` | concept `Mesh`, `MeshBase<N>`, `CartesianMesh<N>` |
| `systems` | concept `System`, `ShallowWater<N, Real, Bottom = FlatBottom>` |
| `reconstruction` | concept `Reconstruction`, `PiecewiseConstant`, `MUSCL<Limiter = Minmod>` |
| `riemann` | concept `RiemannSolver`, `Rusanov` |
| `boundary` | concept `BoundaryCondition`, `Reflective`, `ZeroGradient`, `Dirichlet<Nvar, Real>`, `Boundaries<System>` |
| `decomposition` | concept `Decomposition`, `DecompositionBase<N, Real>`, `SerialDecomposition`, `CartesianDecomposition` |
| `rhs` | concept `RHS`, `FiniteVolume<System, Reconstruction, Riemann, Decomposition>` |
| `time` | concept `TimeIntegrator`, `SSPRK2` |
| `initial` | concept `InitialCondition`, `LakeAtRest`, `DamBreak<D>`, `RadialDamBreak<N>` |
| `output` | concept `Output`, `OutputBase`, `Checkpoints` (MPI-IO snapshots) |
| `simulation` | `Simulation<Rhs, Integrator>` |

The physics components are device functions on the values at one cell or face.
`FiniteVolume` composes them into a few kernels per direction.

### runtime

- `Runtime` is neither copyable nor movable.
- Its constructor calls `MPI_Init_thread(MPI_THREAD_FUNNELED)` and finds the local rank
  with `MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`. It then calls `Kokkos::initialize`
  with `device_id` set to the local rank, and dups `MPI_COMM_WORLD`.
- It holds the rank, world size, local rank, and communicator. Its destructor finalizes
  Kokkos, then MPI.
- The MPI launcher replaces the environment-variable launcher detection. A single
  process uses singleton MPI init.

### mesh

- `std::array` members, plus `block`, `physical`, and `placement`. `block` is in
  `CartesianMesh`, which validates.
- The direction is a template parameter `D` wherever it touches a View axis.
- The Python slices split into three kinds of helper:
  - Bulk, on the host: `slab<D>`, `interior<D>`, `ghost<D>`, and `edge<D>` return
    subviews, for `deep_copy` when padding, filling ghosts, and packing halos.
  - Rows, on the device: `for_each_row(label, extents, f)` launches `f(team, row)`, where `row`
    is the `Index` of the row's first point, and `row_loop(team, n, f)` calls `f(i)`
    along x. On a CPU a team is one thread.
    `rows<Nvar>(view, start)` gives a pointer per variable to the point `start`, `row(field,
    start)` does so for a field, and `stride<D>(view)` is the distance to the next point along
    `D`. The View must be contiguous along x, as ghost slabs are. A row is named by its index,
    not a number, because cell and face arrays have different numbers of rows.
  - Pointwise, on the device: `mirror_cells<D>` and `edge_cells<D>` map a ghost-slab `Index` to
    the interior cell a boundary condition copies.
- `at(view, var, i)` reads a View at a physics-order index. `for_each(label, extents, f)`
  calls `f(Index<N>)` over an `MDRangePolicy<Rank<N>>`. `state_view` and `field_view`
  allocate from physics-order extents (`cell_extents`, `face_extents<D>`,
  `ghost_extents<D>(ng)`, ...).
- Geometry takes `Real` as a template parameter, in place of the runtime's dtype:
  `coords<Real>()` and `vertex_coords<Real>()` are kernels returning one View per
  direction, and `cell_volume<Real>()`, `face_area<Real>(d)`, and
  `length_scale<Real>(d)` are host scalars.
- Arithmetic follows torch's order and rounding, so coordinates and vertex averages
  match the Python bitwise in float.

### systems

The `System` concept requires:

- `static constexpr int ndim` and `nvar`, and `State = Kokkos::Array<Real, nvar>`;
- a `StaticFields` struct of named Views: rank `N` on cells, and one per direction on
  faces. It replaces the string map and the leading length-1 axis;
- a `StaticPoint` holding the values at one point, gathered by `Fields::at(i)` or, along a
  row, by `Fields::row(start)[i]`, and
  `Fields::for_each_named(f)`, which calls `f(name, view)` per field for output;
- pointwise `to_primitive`, `to_conservative`, `flux<D>`, `max_wave_speed<D>`,
  `reflection_sign<D>(var)`, and `source<D>`;
- host-side `static_fields(mesh)`.

### reconstruction

- `static constexpr int ng`, and `interface_states(w)`, which maps a `Stencil`, one variable in the
  `2 * ng` cells around a face, lowest first, to `FaceValues<Real>` (`left`, `right`). The
  kernel gathers the values, so a reconstruction knows no mesh, direction, or system.
- Limiters are branch-free functors, such as `Minmod`.

### riemann

- `flux<D>(system, U_left, U_right) -> State`.

### boundary

- A condition fills a caller-allocated ghost slab in the RHS's scratch, never the state:
  `ghost_cells<D>(W, system, mesh, side, ng, out)`, with `out` usually
  `mesh.ghost<D>(padded, side, ng)`. The concept `BoundaryCondition<B, System>` is
  checked against a system, like `RiemannSolver`.
- `Boundaries<System>` holds
  `std::array<std::array<std::optional<std::variant<...>>, 2>, ndim>` and keeps
  `uniform` and `check`.
- `Dirichlet` values are a `Kokkos::Array<Real, nvar>`, so their count is checked at
  compile time.

### decomposition

- `DecompositionBase<N, Real>` holds a `CartesianMesh<N>` (`MeshType`), the rank, the
  communicator, and the neighbor table (`std::optional<int>` per face, empty on a
  physical face).
- `begin_halo_exchange` returns a move-only `PendingHalos`, the analogue of the Python
  class. It holds the per-call send and receive buffers, a `std::vector<MPI_Request>`,
  and the self-wrap subviews. Its destructor waits on open requests.
- `Halos<N, Real>` is `std::array<std::array<std::optional<HaloView>, 2>, N>`, where
  `HaloView` is a const `LayoutStride` View, so a receive buffer and a self-wrap subview
  share one type.
- Receives are posted first. Tags are `2 * d + receiving_side`, as in Python.
- `finish_halo_exchange` calls `MPI_Waitall`.
- Blocks come from the same `split` and `process_grid` arithmetic as Python, not from
  `MPI_Cart_create`, so both trees assign identical blocks.
- `max` and `sum` are a `parallel_reduce` over the flat span of a contiguous View,
  followed by `MPI_Allreduce`. `SerialDecomposition` never calls MPI.
- `CartesianDecomposition` takes the `Runtime`, so its topology is tested under
  `mpiexec`, with per-rank expectations indexed by rank.

### rhs

- The `RHS` concept has `operator()(U) -> StateView` and `max_dt(U) -> Real`.
- `FiniteVolume` converts to primitives, exchanges halos, then calls
  `tendency(W, halos, static, dx)`, the MPI-free core. Its constructor does what the
  Python `FiniteVolume.create` does (check the boundaries, build the static fields and
  `dx`), so class template argument deduction composes it from its components.
- Per direction `D`, `tendency` runs three steps:
  - Pad `W` along `D` with halos or boundary ghosts.
  - A face kernel, over rows, reconstructs, converts back to conservative, and writes the Riemann
    flux and both face states.
  - A cell kernel, over rows, adds the source minus the flux difference.
- Each face value is computed exactly once. This keeps the scheme exactly conservative
  and well-balanced.

### time

- The `TimeIntegrator` concept has `static constexpr double ssp_coefficient` (a Python
  float, rounded to `Real` where it scales a step) and
  `step(rhs, U, t, dt) -> std::pair<StateView, Real>`.
- Each stage allocates a fresh View. Stage updates are elementwise, a flat
  `RangePolicy` over the contiguous span, since they need no index.

### initial

- `primitive<Real>(mesh, static_cells) -> StateView`, and `static constexpr int
  nvar(ndim)`. The concept `InitialCondition<IC, Mesh>` is checked against a mesh.
- `DamBreak<D>` takes its direction and `RadialDamBreak<N>` its dimension as template
  parameters, so a dam along a missing direction or a center of another dimension fails
  to compile.
- The free function `initial_state(ic, system, mesh, static_cells)` converts to
  conservative form. It checks the variable count with `static_assert`.

### output

- DCP has no C++ writer. `Checkpoints(runtime, directory, interval, start)` writes each
  snapshot as a directory: one raw C-order `<name>.bin` per block field, written with
  `MPI_File_write_all` on the runtime's communicator through a subarray type built from
  `Mesh::placement`; one `.bin` per scalar from rank 0; and `metadata.json` from rank 0,
  listing each field's file, numpy dtype, and global shape.
- The Python mapping of names to tensors becomes a `Snapshot<N, Real>` of named
  `BlockField`s (extents `(k, *spatial)`) and `ScalarField`s.
- MPI-IO is used only between steps. RAII owners wrap `MPI_File` and `MPI_Datatype`.
- `cpp/tools/read.py` (numpy only) has the `read` and `frames` of `fvtorch.output`, with
  the same results. `plot.py` loads it for a directory whose `grid` holds
  `metadata.json`, and the cross-check reads both trees.

### simulation

- `Simulation<Rhs, Integrator>` owns `U`, `t`, the frame count, and an
  `std::optional<Checkpoints>`. It is movable, not copyable.
- The factory is the free function template `create_simulation(decomposition, system,
  reconstruction, riemann, boundaries, integrator, initial, cfl, t0, output)`, since the
  `Simulation` type depends on its arguments. It takes the decomposition in place of the
  runtime and domain, so the caller's serial or Cartesian choice is a type. It writes
  every static field to the grid through `Fields::for_each_named`.
- `advance` mirrors Python, including rounding frame times through `static_cast<Real>`.

## Deviations from design.md

- No automatic differentiation. Every autograd rule and `_HaloTransfer` drops out.
- dtype and device are compile-time (`Real`, the execution space), not `Runtime` fields.
- `t` and `dt` are host `Real`s. The `dt` reduction is the one host synchronization per
  step, which the blocking `MPI_Allreduce` needs anyway. "No host sync in the time
  loop" becomes: no host access to device Views, and no fences except at the `dt`
  reduction and halo packing.
- There is no eager/compiled split, because everything is compiled. `tendency` keeps
  its role as the pure, communication-free core.
- Boundary conditions and halo packing fill caller-allocated scratch instead of
  returning new slabs.
- Static fields are named structs without the length-1 variable axis.
- Snapshots are MPI-IO files, not DCP.

## Code style

- Python names stay snake_case. Types and concepts are PascalCase. Physics symbols are
  fine as names (`U`, `W`, `h`, `dx`).
- No host loops over cells outside `row_loop`. Loops over directions, variables, and
  stencil points are fine, and are unrolled when their bounds are compile-time.
- Every MPI handle has an RAII owner. No raw `new` or `delete`.
- A kernel longer than one line is a named local, `const auto kernel = KOKKOS_LAMBDA(...)
  {...};`, passed to the launch. clang-format mangles a multi-line `KOKKOS_LAMBDA` written
  inline as an argument, and its `Macros` option hangs on lambda-like macros.
- Throw only during setup, never in a kernel. Use `KOKKOS_ASSERT` and bounds checks in
  debug builds.
- Each header uses `#pragma once` and includes what it uses.

## Comments and docs

`comments-and-docs.md` applies, with docstrings written as Doxygen `///` comments:

- `@brief` names the algorithm. `@tparam`, `@param`, and `@return` give View extents,
  e.g. "extents (nvar, *spatial)".
- Each file starts with `/// @file` and a summary that mirrors the Python module
  docstring.
- A class may state once which Python class it mirrors.

## Tests

`testing.md` applies, translated to Catch2:

- `TEST_CASE("cell centers are half a cell from the faces")`. One file per header.
- `TEMPLATE_TEST_CASE` over N in {1, 2, 3} replaces `pytest.mark.parametrize`.
- Compare host copies of Views as `std::vector`s, x fastest: `==` for exact values,
  `Catch::Matchers::Approx` for computed ones, and `WithinRel` for scalars. Expected
  values are literals. Copy a strided subview into a contiguous View before mirroring
  it, which also works on a GPU.
- A check that something must not compile is a `STATIC_REQUIRE_FALSE` on a small
  concept.
- Every test executable shares the Catch2 main in `tests/main.cpp`, which creates the
  `Runtime` (singleton MPI init in a serial run) and hands it out as
  `testing::runtime()`.
- Distributed tests are separate executables, `tests/test_<module>_mpi.cpp`, registered
  with `mpi_test(<module> <rank counts>)`. ctest runs them under `${MPIEXEC_EXECUTABLE}`
  with `-n 2` and `-n 4`, as real processes. Each test case is tagged with the rank count
  it needs, `[ranks=2]`, or `[ranks=any]`; the main runs only the cases for the current
  world size, in declaration order on every rank so collectives match. Each MPI ctest
  entry times out after 60 s instead of hanging.
- A cross-language check, `cpp/tests/cross_check.py`, runs `run.py` and `cpp/apps/run`
  on the same small problem and compares the grid exactly and every frame within float
  tolerance, each tree read by its own reader. ctest runs it through `uv run`, with the
  C++ driver serial and on 2 ranks, when `uv` is on the PATH.
