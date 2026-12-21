"""Sweep the Python and C++ drivers over rank counts and write ``results.json``.

Single-threaded ranks, one per core. Strong scaling fixes the global grid; weak scaling
fixes the cells per rank (the grid is n x n, so n grows as sqrt(ranks)). Finished cases
are kept in the output file and skipped on a rerun, so a job that hits its time limit
resumes where it stopped. See ``perf/README.md``.

Laptop (spack env active, ``.venv/bin`` on PATH):  python perf/study.py
Slurm (inside an allocation):                      python perf/study.py --ranks 1 2 4 8 192
"""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

from launch import ROOT, Launcher, default_launcher

IMPLS = ("cpp", "torch", "torch-compiled")
REGION = re.compile(
    r"^(step|halo post|halo wait|dt reduction|tendency|other)\s+([\d.]+)\s+([\d.]+)"
)
RATE = re.compile(r"([\d.]+) ms/step")


def driver_args(n: int, steps: int, warmup: int) -> list[str]:
    # A tiny end time skips the long final run; only the timed steps and the profile matter.
    timed = ["--steps", str(steps), "--warmup", str(warmup)]
    return ["--n", str(n), *timed, "--t-end", "0.001", "--profile"]


def run_once(launcher: Launcher, impl: str, ranks: int, n: int, args, port: int) -> dict:
    argv = driver_args(n, args.steps, args.warmup)
    if impl == "cpp":
        command = launcher.cpp(ranks, argv)
    else:
        extra = ["--device", "cpu"] + (["--compile"] if impl == "torch-compiled" else [])
        command = launcher.torch(ranks, argv + extra)
    out = subprocess.run(
        command, capture_output=True, text=True, env=launcher.env(port), cwd=ROOT, check=True
    ).stdout
    regions = {m[1]: (float(m[2]), float(m[3])) for m in map(REGION.match, out.splitlines()) if m}
    return {"ms_step": float(RATE.search(out)[1]), "regions": regions}


def cases(args) -> list[tuple[str, int, int]]:
    strong = [("strong", n, p) for n in args.strong_n for p in args.ranks]
    weak = [("weak", round(args.weak_n * math.sqrt(p)), p) for p in args.ranks]
    return strong + weak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--launcher", choices=["local", "slurm"], default=default_launcher())
    parser.add_argument("--cpp-launcher", choices=["srun", "mpirun"], default="srun")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--strong-n", type=int, nargs="+", default=[256, 1024])
    parser.add_argument("--weak-n", type=int, default=256, help="cells per rank, per direction")
    parser.add_argument("--impls", nargs="+", choices=IMPLS, default=list(IMPLS))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=100, help="timed steps")
    parser.add_argument("--warmup", type=int, default=10, help="untimed steps")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()

    launcher = Launcher(args.launcher, args.cpp_launcher)
    if args.launcher == "slurm" and max(args.ranks) > int(os.environ["SLURM_NTASKS"]):
        parser.error(f"--ranks exceeds the allocation's {os.environ['SLURM_NTASKS']} tasks")
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {(r["kind"], r["impl"], r["n"], r["ranks"]) for r in results}

    port = 29500
    for kind, n, p in cases(args):
        for impl in args.impls:
            if (kind, impl, n, p) in done:
                continue
            runs = []
            for _ in range(args.reps):
                port += 1  # a fresh rendezvous port per launch, clear of sockets in TIME_WAIT
                try:
                    runs.append(run_once(launcher, impl, p, n, args, port))
                except subprocess.CalledProcessError as error:
                    print(f"FAILED {kind} {impl} n={n} P={p}:\n{error.stderr[-600:]}", flush=True)
                    break
            if len(runs) < args.reps:
                continue
            best = min(runs, key=lambda r: r["ms_step"])
            results.append(
                {"kind": kind, "impl": impl, "n": n, "ranks": p, "runs": runs, "best": best}
            )
            print(kind, impl, n, p, [r["ms_step"] for r in runs], flush=True)
            args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
