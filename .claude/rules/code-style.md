---
paths:
  - "**/*.py"
  - "cpp/**"
---

# Code style

## Both languages

- Code reads like the numerics. A reader should find the loop or array operation, the stencil,
  and the scheme without following calls through several files.
- The components of `design.md` are the architecture. Any further abstraction must earn its
  place, with a second real use or a clear gain in readability. Prefer a function to a class.
- No pass-through layers: a function that only forwards to another is removed.
- Write in the idiom of the language. Python works on whole tensors, C++ on rows and values.
  Neither copies the other's structure inside a component.
- Measure before claiming that code is fast, or complicating it to make it fast.

The rest of this file is for Python. The rest of the C++ style is in `cpp-kokkos.md`.

Ruff owns formatting, import order, and lint. These rules cover what it cannot.

## Structure

- Components are frozen dataclasses holding static configuration. Their methods
  are pure functions of their tensor arguments. Do not make them `nn.Module`s.
- Type-hint all public signatures.
- Physics symbols are acceptable names (`h`, `hu`, `g`, `dx`, `U`, `F`). Use
  descriptive names elsewhere.

## Dtype and device

- Always pass `dtype` and `device` explicitly, taken from the `Runtime`, or
  inherited from an input tensor (e.g. `torch.zeros_like`). Default dtype is
  `float32`. Never rely on torch defaults.

## Torch conventions

- No Python loops over cells or faces. Express stencils with slicing and
  whole-array operations. Loops over dimensions, variables, or time steps are fine.
- No host-device synchronization in the time loop: no `.item()`, `.cpu()`,
  `.numpy()`, `float(tensor)`, or Python `if` on tensor values. Keep scalars such
  as `dt` as device tensors. Synchronize only at output and diagnostics boundaries,
  and once per step in `Simulation.advance` to test the time against the end time.
- Branch with `torch.where`, not Python control flow, so code stays compilable
  with `torch.compile`.

## Automatic differentiation

Every function must be differentiable end to end, even though gradients are not
used yet.

- Do not modify input tensors in place. Return new tensors. In-place writes are
  allowed only on buffers the function itself just allocated.
- Do not call `.detach()`, `.item()`, `.numpy()`, or `torch.no_grad()` inside
  library code. The caller decides about gradients.
- Avoid non-differentiable operations on the solution path (hard `argmax`,
  integer casts, thresholds on values). If unavoidable, document it.
- `torch.where` with an invalid branch (e.g. `sqrt` or division) gives NaN
  gradients. Make the argument of the invalid branch safe first.
