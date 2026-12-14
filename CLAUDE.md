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

## Conventions

Architecture, code style, tensor conventions, and documentation rules are in
`.claude/rules/` and apply to all work. Ask before adding a dependency.
