"""Cross-language check: ``run.py`` and the C++ ``run`` reach the same final state.

Both drivers run the same small 2D dam break with output, and the snapshots of each tree
are read with that tree's reader into global numpy arrays and compared within float
tolerance. Run it from ctest, through ``uv run``:

    uv run python cpp/tests/cross_check.py build/release/apps/run [LAUNCHER ...]

where an optional launcher, such as ``mpiexec -n 2``, runs the C++ driver on several ranks.
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import fvtorch.output

ROOT = Path(__file__).resolve().parents[2]
# A short run whose last frame is the end time: n = 32, t_end = 0.02, frames every 0.005.
OPTIONS = ["--n", "32", "--t-end", "0.02", "--warmup", "0", "--steps", "1"]
OPTIONS += ["--output-interval", "0.005"]


def cpp_reader():
    """The module ``cpp/tools/read.py``, loaded by path."""
    spec = importlib.util.spec_from_file_location("fvkokkos_read", ROOT / "cpp/tools/read.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    run_cpp, launcher = sys.argv[1], sys.argv[2:]
    with tempfile.TemporaryDirectory() as scratch:
        python_out, cpp_out = Path(scratch) / "python", Path(scratch) / "cpp"
        command = [sys.executable, "run.py", *OPTIONS, "--device", "cpu"]
        subprocess.run([*command, "--output", str(python_out)], cwd=ROOT, check=True)
        subprocess.run([*launcher, run_cpp, *OPTIONS, "--output", str(cpp_out)], check=True)

        cpp = cpp_reader()
        python_frames = fvtorch.output.frames(python_out)
        cpp_frames = cpp.frames(cpp_out)
        assert [f.name for f in python_frames] == [f.name for f in cpp_frames], "frames differ"

        python_grid = fvtorch.output.read(python_out / "grid")
        cpp_grid = cpp.read(cpp_out / "grid")
        assert python_grid.keys() == cpp_grid.keys(), "grid fields differ"
        for name, field in python_grid.items():
            np.testing.assert_array_equal(cpp_grid[name], field, err_msg=f"grid {name}")

        for python_frame, cpp_frame in zip(python_frames, cpp_frames, strict=True):
            expected, actual = fvtorch.output.read(python_frame), cpp.read(cpp_frame)
            np.testing.assert_allclose(actual["t"], expected["t"], rtol=1e-6)
            np.testing.assert_allclose(
                actual["U"], expected["U"], rtol=1e-4, atol=1e-5, err_msg=python_frame.name
            )
    print(f"{len(python_frames)} frames agree")


if __name__ == "__main__":
    main()
