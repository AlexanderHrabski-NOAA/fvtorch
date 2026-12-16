"""Run a 2D shallow-water dam break and time the time loop.

Serial:       uv run python run.py
Distributed:  uv run torchrun --nproc-per-node=4 run.py
"""

import argparse
import time

import torch
import torch.distributed as dist

from fvtorch.boundary import Boundaries, Reflective
from fvtorch.initial import DamBreak
from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.simulation import Simulation
from fvtorch.systems.shallow_water import ShallowWater
from fvtorch.time import SSPRK2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256, help="cells per direction")
    parser.add_argument("--t-end", type=float, default=0.1, help="end time of the run")
    parser.add_argument("--warmup", type=int, default=5, help="untimed steps before timing")
    parser.add_argument("--steps", type=int, default=50, help="timed steps")
    parser.add_argument("--device", default=None, help="cpu or cuda; default: GPU if present")
    parser.add_argument("--compile", action="store_true", help="torch.compile the RHS core")
    parser.add_argument("--float64", action="store_true", help="use double precision")
    args = parser.parse_args()

    dtype = torch.float64 if args.float64 else torch.float32
    runtime = Runtime.from_environment(device=args.device, dtype=dtype)

    def sync() -> None:
        # Kernel launches are asynchronous on a GPU; wait so the clock sees the compute.
        if runtime.device.type == "cuda":
            torch.cuda.synchronize(runtime.device)
        if dist.is_initialized():
            dist.barrier()

    n = args.n
    mesh = CartesianMesh.whole((n, n), (1.0 / n, 1.0 / n), (0.0, 0.0), (False, False))

    def make() -> Simulation:
        return Simulation.create(
            runtime,
            mesh,
            ShallowWater(2),
            MUSCL(),
            Rusanov(),
            Boundaries.uniform(Reflective(), mesh),
            SSPRK2(),
            DamBreak(d=0, position=0.5, eta=(2.0, 1.0)),
            compiled=args.compile,
        )

    simulation = make()

    # Timing: warm-up (it includes compilation), then fixed-count steps. step() never
    # synchronizes.
    sync()
    start = time.perf_counter()
    for _ in range(args.warmup):
        simulation.step()
    sync()
    warmup = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(args.steps):
        simulation.step()
    sync()
    elapsed = time.perf_counter() - start

    # A fresh run to the end time, for the physics result and the step count.
    simulation = make()
    steps = simulation.advance(args.t_end)
    sync()

    if runtime.rank == 0:
        rate = n * n * args.steps / elapsed / 1e6
        print(
            f"ranks={runtime.world_size} device={runtime.device} dtype={runtime.dtype} "
            f"grid={n}x{n} compile={args.compile}"
        )
        print(f"warm-up of {args.warmup} steps: {warmup:.2f} s (compilation included)")
        print(f"{elapsed / args.steps * 1e3:.2f} ms/step, {rate:.1f} Mcell-updates/s")
        print(f"advanced to t={simulation.t.item():.4f} in {steps} steps")
    runtime.close()


if __name__ == "__main__":
    main()
