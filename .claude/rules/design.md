# Design

Agreed architecture of `fvtorch`. Treat these as constraints. Raise a conflict
rather than working around it.

## Components

Each is an abstract base class (`abc.ABC`) with interchangeable implementations,
except `runtime`, which is a single concrete class. Compose them; do not subclass
to combine behavior. `Simulation` assembles them in plain Python. No config
framework.

| Module | Concept | First implementation |
|---|---|---|
| `runtime` | Process context: rank, world size, device, dtype | `Runtime` |
| `mesh` | Global domain and the block of it this rank covers | `CartesianMesh` |
| `systems` | The physics (`systems.shallow_water`) | `ShallowWater` |
| `reconstruction` | Cell values to interface states; limiters | `PiecewiseConstant`, `MUSCL` (minmod) |
| `riemann` | Interface flux | `Rusanov` |
| `boundary` | Ghost values on physical faces; `Boundaries` maps each face to its condition | `Reflective`, `ZeroGradient`, `Dirichlet` |
| `decomposition` | Ranks, halo exchange, global reductions | `SerialDecomposition`, `CartesianDecomposition` |
| `rhs` | Monolithic `rhs(U)` and `max_dt` | `FiniteVolume` |
| `time` | Time integrators | `SSPRK2` |
| `initial` | Initial conditions | dam break, lake at rest |
| `output` | Snapshots of the state, and of the grid once, at fixed simulated-time intervals | `Checkpoints` |
| `simulation` | Assembly and time loop | `Simulation` |

Diagnostics, IMEX, and operator splitting are out of scope for now.

## State and ownership

- State is one tensor `U[nvar, *spatial]` of conservative variables: variables
  first, physical dimensions last, x fastest, interior cells only. Ghost cells are
  derived data and exist only transiently inside the RHS.
- Only `Simulation` owns the current `U`, and the count of output frames written.
  Every other component is stateless with respect to `U`.
- Only the integrator tracks time, as a device tensor. A non-autonomous source
  would change the RHS signature, not the state.
- A function that returns a tensor gives up ownership of it. Objects shared across
  components (runtime, mesh, system, static fields) are immutable after setup.
- The runtime is created once at startup and passed explicitly. It is the single
  source of `device` and `dtype`. There is no global state.
- The mesh holds no `device` or `dtype`. Its methods that create tensors take the
  runtime.
- Static fields (e.g. bathymetry) are declared by the System, instantiated at setup
  from the mesh, owned by the RHS, and passed explicitly into the compiled core.
  Each is known on the block's own cells and on its faces in every direction, with
  one value per face. Static fields have no ghost values. Initial conditions may
  read them.
- The integrator calls one RHS object once per stage. It never builds RHSs.

## Numerics

- Solve conservation equations strictly. Reconstruct primitives from the
  conservative state, then convert interface states back to conservative form
  before the Riemann solver.
- Spatial accuracy is second order (MUSCL). Time integrators are SSP Runge-Kutta.
- The scheme is unsplit and dimension-by-dimension. Corner ghost cells are never
  needed.
- Code is dimension-generic. Never assume 1D or 2D.
- Directions use physics order (x=0, y=1). Only `Mesh` translates a direction to a
  tensor axis. No other code writes spatial axis numbers or slice literals.
- A reconstruction declares its stencil width. Halo and ghost sizes derive from it.
- Boundary conditions return ghost slabs. They never write into the state.
  Systems supply reflection signs so boundary conditions stay system-agnostic.
- Periodicity is declared by the mesh (`periodic` per direction) and realized by the
  decomposition as a neighbor relation, not a boundary condition. A face is a
  physical boundary when its direction is not periodic and the block touches that
  end of the domain.
- Ghost cells and halos hold primitive variables. Conversions between conservative
  and primitive form take the static fields at the same points, so static fields
  never need ghost values or halo exchange.
- When static fields admit a steady state (e.g. lake at rest), the System chooses
  primitives that are constant in that state, so reconstruction preserves it exactly.

## Performance

- Write portable code and get performance from the framework. Prefer a native option of
  Kokkos (C++) or PyTorch (Python) to a hand-written equivalent.
- Avoid optimization pragmas and compiler-specific attributes, intrinsics, and flags. Use one
  only where it is substantially faster than the native option in a measured run, keep it in
  one place behind a helper, and say there why it is needed. Kokkos macros that wrap them,
  such as `KOKKOS_FORCEINLINE_FUNCTION`, are native options.
- Optimizations for an architecture are allowed, with their pragmas and flags, such as the
  target instruction set or a CPU and a GPU path. Use the Kokkos option where one exists, e.g.
  its `Kokkos_ARCH_*` settings, which supply `-march`.
- clang is the compiler that C++ performance is judged and tuned with. icpx is a data point:
  its results are worth reporting, but do not drive changes to the code.

## Distributed execution

- Every rank holds only its local block. Meshes use global coordinates. A mesh
  knows the global domain and which block of it it covers.
- All inter-rank communication of the numerics goes through `Decomposition`.
  Numerics code never calls `torch.distributed` directly, and every communication it
  uses is autograd-aware. Output also communicates, through the collectives of
  `torch.distributed.checkpoint` on the default process group, only between steps.
- Halo exchange is split into begin and finish phases. Communication buffers are
  allocated per call.
- The runtime reads the launcher environment (`torchrun`, SLURM, MPI, or serial)
  and initializes the process group. The decomposition is built from the runtime
  and the whole-domain mesh, and derives each rank's mesh with `Mesh.block`.
- Communication runs eagerly outside the compiled region. The compiled core is a
  pure function of tensors.

## Output

- Output is optional. With none, `Simulation` writes nothing and its loop is unchanged.
- Frame `k` is written at simulated time `start + k * interval`. `Simulation` shortens
  the step to land on each frame time exactly, as on the end time. A frame holds `U`
  and `t`.
- The grid is written once at setup: the cell-center coordinates, shape
  `(ndim, *spatial)` with x first, and the static fields on the cells.
- Each snapshot is a `torch.distributed.checkpoint` directory. Every rank writes its
  block as a `CheckpointableTensor` shard placed by `Mesh.placement`, so a snapshot
  reads back on any number of ranks, or in one process as global numpy arrays.
- Writing is synchronous and is a synchronization boundary. Library code never
  detaches; DCP copies tensors out of the graph.
