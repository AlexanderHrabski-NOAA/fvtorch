# fvtorch

Finite-volume solvers for conservation laws in PyTorch on structured Cartesian
meshes; shallow water is the first system. Built as a tutorial for a computational physicist new to PyTorch, and intended to
grow into a testbed for physics codes in PyTorch. Scalability (distributed runs
via `torch.distributed`) and automatic-differentiation compatibility are
first-class requirements.

## Commands

- `uv sync` — install the environment (managed Python 3.14, torch from `uv.lock`)
- `uv run ruff check .` / `uv run ruff format .` — lint / format (also run by the pre-commit hook)
- `uv run pytest` — tests

Always run Python through `uv run`. Do not use the system Python.

## C++ mirror

`cpp/` is a C++20/Kokkos/MPI mirror of the solver with the same architecture, kept
as a performance baseline. Its conventions are in `.claude/rules/cpp-kokkos.md`.

- `spack env activate fvtorch` — Kokkos, OpenMPI and Catch2 (build with `clang++`)

Run the rest from `cpp/`, where `CMakePresets.json` lives; presets are `debug` and
`release`, built in `cpp/build/<preset>`.

- `cmake --preset release` / `cmake --build --preset release` — configure / build
- `ctest --preset release` — tests, including the MPI tests
- `mpiexec -n 4 build/release/apps/run` — the driver; use the env's OpenMPI `mpiexec`
- `clang-format -i` / `run-clang-tidy-22 -p build/debug` — format (also run by the pre-commit hook) / lint

## Conventions

Architecture, code style, tensor conventions, and documentation rules are in
`.claude/rules/` and apply to all work; `code-style.md` covers Python and
`cpp-kokkos.md` covers `cpp/`. Ask before adding a dependency.
