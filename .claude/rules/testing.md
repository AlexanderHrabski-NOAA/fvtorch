# Testing

Tests are read as much as the code they check. Keep them as simple and readable as
the library.

## Layout

- One test file per module: `tests/test_<module>.py` tests `fvtorch/<module>.py`.
- Plain test functions. No test classes.

## Naming and documentation

- The name is the documentation: a full sentence stating one behavior, e.g.
  `test_cell_centers_are_half_a_cell_from_the_faces`.
- Tests have no docstrings; they are exempt from the docstring rule. Comment only
  a setup that is not obvious, such as the layout of a padded array.

## Inputs and expectations

- Use tiny, hand-checkable inputs, e.g. a 3-cell mesh with `dx=0.5`.
- Write expected values as literals in the test. Never recompute them with the
  formula under test.
- Tests may write literal shapes, axes, and slices. The rule that only `Mesh`
  writes them applies to library code, because tests need independent expectations.

## Structure

- Arrange, act, assert, in about 3 to 8 lines. One behavior per test.
- No loops or conditionals in a test body.
- Build setup inline in each test, so the reader sees every input. Add a helper or
  fixture only once the same setup appears three times. Module-level constants for
  shared, trivial values (e.g. a CPU `Runtime`) are fine.
- Use `@pytest.mark.parametrize` only for dimension-generic behavior, e.g.
  `ndim` in `[1, 2, 3]`.

## Assertions

- `torch.testing.assert_close` for tensors; plain `==` for ints, tuples, and
  dataclasses.
- Assert dtype and device where they matter.
- `pytest.raises` for rejected inputs.

## What to test

- Test behavior that would silently produce wrong physics if it broke: swapped
  axes, off-by-one slices, wrong signs. Skip trivial construction and getters.
- Check that tensor operations stay differentiable where autograd matters, e.g.
  a gradient flows through a slab.
- Set environment variables with `monkeypatch`, never by editing `os.environ` in
  the test process.
- Test distributed behavior with real processes (`torch.multiprocessing.spawn` and
  the gloo backend), not mocks.
