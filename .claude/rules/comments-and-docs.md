# Comments and documentation

## Docstrings

- NumPy style. Every public module, class, function, and method has one.
- State tensor shapes and dtypes in the type field, e.g.
  `U : Tensor, shape (nvar, *spatial)`.
- Name the algorithm in the summary line (e.g. "Rusanov flux") and describe
  behavior and assumptions. Do not cite papers for standard algorithms.
- Private helpers need at most a one-line docstring, or none if the name suffices.

## Comments

- Short: one line, rarely two. Use as many as the code needs.
- Explain intent, invariants, and non-obvious tensor manipulation (which axis, why
  a slice is offset). Do not narrate what the code plainly says.
- Evergreen: describe what is true of the code now and will stay true. Never
  mention history, prior versions, "new", "now", "previously", "temporary",
  planned work, tasks, or the conversation. No commented-out code.
- Keep comments in sync with the code they describe, or delete them.
