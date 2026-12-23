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

`cpp/` is a C++20/Kokkos/MPI mirror of the solver with the same components
and numerics, kept as a performance baseline. Its conventions are in `.claude/rules/cpp-kokkos.md`.

- `spack env activate fvtorch` — Kokkos, OpenMPI and Catch2 (build with `clang++`)

Run the rest from `cpp/`.

- `./configure.sh [compiler] [cmake options]` / `make -C build -j 8` — configure in `ccmake` / build
- `ctest --test-dir build` — tests, including the MPI tests
- `mpiexec -n 4 build/run` — the driver; use the env's OpenMPI `mpiexec`
- `clang-format -i` / `run-clang-tidy-22 -p build` — format (also run by the pre-commit hook) / lint

## Conventions

Architecture, code style, tensor conventions, and documentation rules are in
`.claude/rules/` and apply to all work; `code-style.md` covers both
languages, then Python; `cpp-kokkos.md` covers `cpp/`. Ask before adding a dependency.
