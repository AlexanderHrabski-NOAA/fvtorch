"""Hardware ceiling: independent serial C++ copies, one per core, no communication.

Each copy of the serial driver should run as fast as one alone. The slowdown with more
copies is the share of a scaling loss that the node causes (memory bandwidth, clocks), not
the solver. Writes ``ceiling.json``. See ``perf/README.md``.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from launch import ROOT, Launcher, default_launcher

RATE = re.compile(r"([\d.]+) ms/step")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--launcher", choices=["local", "slurm"], default=default_launcher())
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--n", type=int, nargs="+", default=[256])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("ceiling.json"))
    args = parser.parse_args()

    launcher = Launcher(args.launcher)
    results = []
    for n in args.n:
        argv = ["--n", str(n), "--steps", str(args.steps), "--warmup", "10", "--t-end", "0.001"]
        for copies in args.copies:
            procs = [
                subprocess.Popen(
                    launcher.single(i, argv),
                    stdout=subprocess.PIPE,
                    text=True,
                    env=launcher.env(0),
                    cwd=ROOT,
                )
                for i in range(copies)
            ]
            times = [float(RATE.search(p.communicate()[0])[1]) for p in procs]
            results.append({"n": n, "copies": copies, "ms_step": times})
            print(n, copies, times, flush=True)
            args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
