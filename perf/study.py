"""Sweep the Python and C++ drivers over rank counts and write ``results.json``.

Single-threaded ranks, each pinned to its own core. Strong scaling fixes the global grid;
weak scaling fixes the cells per rank (the grid is n x n, so n grows as sqrt(ranks)).
Run from the repository root inside ``spack env activate fvtorch``:

    python perf/study.py   # with .venv/bin on PATH, for torchrun
"""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIN = str(ROOT / "perf" / "pin.sh")
PYTHON = str(ROOT / ".venv" / "bin" / "python")
CPP = str(ROOT / "cpp" / "build" / "release" / "apps" / "run")
RANKS = [1, 2, 4, 8]
REPS = 3
STEPS, WARMUP = 100, 10
REGION = re.compile(
    r"^(step|halo post|halo wait|dt reduction|tendency|other)\s+([\d.]+)\s+([\d.]+)"
)
RATE = re.compile(r"([\d.]+) ms/step")


def command(impl: str, ranks: int, n: int) -> list[str]:
    args = ["--n", str(n), "--steps", str(STEPS), "--warmup", str(WARMUP), "--t-end", "0.001"]
    args += ["--profile"]
    if impl == "cpp":
        return ["mpiexec", "-n", str(ranks), "--bind-to", "none", PIN, CPP, *args]
    extra = ["--device", "cpu"] + (["--compile"] if impl == "torch-compiled" else [])
    return [
        "torchrun", f"--nproc-per-node={ranks}", "--no-python", PIN, PYTHON, str(ROOT / "run.py"),
        *args, *extra,
    ]  # fmt: skip


def run_once(impl: str, ranks: int, n: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    out = subprocess.run(
        command(impl, ranks, n), capture_output=True, text=True, env=env, cwd=ROOT, check=True
    ).stdout
    regions = {m[1]: (float(m[2]), float(m[3])) for m in map(REGION.match, out.splitlines()) if m}
    return {"ms_step": float(RATE.search(out)[1]), "regions": regions}


def main() -> None:
    cases = [("strong", n, p) for n in (256, 1024) for p in RANKS]
    cases += [("weak", round(256 * math.sqrt(p)), p) for p in RANKS]
    results = []
    for kind, n, p in cases:
        for impl in ("cpp", "torch", "torch-compiled"):
            runs = [run_once(impl, p, n) for _ in range(REPS)]
            best = min(runs, key=lambda r: r["ms_step"])
            results.append(
                {"kind": kind, "impl": impl, "n": n, "ranks": p, "runs": runs, "best": best}
            )
            print(kind, impl, n, p, [r["ms_step"] for r in runs], flush=True)
            Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
