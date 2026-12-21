"""Run a 2D circular shallow-water dam break and time the time loop.

Serial:       uv run python run.py
Distributed:  uv run torchrun --nproc-per-node=4 run.py
With output:  uv run python run.py --output out --output-interval 0.01
"""

import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist

from fvtorch.boundary import Boundaries, Reflective
from fvtorch.initial import RadialDamBreak
from fvtorch.mesh import CartesianMesh
from fvtorch.output import Checkpoints
from fvtorch.reconstruction import MUSCL
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.simulation import Simulation
from fvtorch.systems.shallow_water import ShallowWater
from fvtorch.time import SSPRK2


def _instrument(obj: object, name: str, label: str, totals: dict[str, float], runtime: Runtime):
    """Replace the method ``obj.name`` by one that adds its wall time to ``totals[label]``."""
    method = getattr(obj, name)

    def device_sync() -> None:
        if runtime.device.type == "cuda":
            torch.cuda.synchronize(runtime.device)

    def timed(*args, **kwargs):
        device_sync()
        start = time.perf_counter()
        result = method(*args, **kwargs)
        device_sync()
        totals[label] += time.perf_counter() - start
        return result

    # The components are frozen dataclasses; this script only, never the library, rebinds them.
    object.__setattr__(obj, name, timed)


def profile_regions(simulation: Simulation, runtime: Runtime, steps: int, sync) -> None:
    """Time the communication and the compiled core of each step, per rank.

    On a GPU the regions synchronize the device, so the step is slower than in the timed
    run; read the fractions, not the absolute step time. The halo exchange is split into
    posting the messages and waiting for them; the wait includes any skew between ranks.
    """
    rhs = simulation.rhs
    totals = {"halo post": 0.0, "halo wait": 0.0, "dt reduction": 0.0, "tendency": 0.0}
    _instrument(rhs.decomposition, "begin_halo_exchange", "halo post", totals, runtime)
    _instrument(rhs.decomposition, "finish_halo_exchange", "halo wait", totals, runtime)
    _instrument(rhs.decomposition, "max", "dt reduction", totals, runtime)
    _instrument(rhs, "_tendency", "tendency", totals, runtime)

    sync()
    start = time.perf_counter()
    for _ in range(steps):
        simulation.step()
    sync()
    total = time.perf_counter() - start
    totals["other"] = total - sum(totals.values())

    # Per-step milliseconds of each region, averaged over ranks and for the slowest rank.
    local = torch.tensor([total, *totals.values()], dtype=torch.float64, device=runtime.device)
    local *= 1e3 / steps
    mean, worst = local.clone(), local.clone()
    if dist.is_initialized():
        dist.all_reduce(mean)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        mean /= runtime.world_size
    if runtime.rank == 0:
        print(f"{'region':<14}{'mean ms':>10}{'max ms':>10}{'% of step':>11}")
        for label, m, w in zip(["step", *totals], mean.tolist(), worst.tolist(), strict=True):
            print(f"{label:<14}{m:>10.3f}{w:>10.3f}{100 * m / mean[0].item():>10.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256, help="cells per direction")
    parser.add_argument("--t-end", type=float, default=0.1, help="end time of the run")
    parser.add_argument("--warmup", type=int, default=5, help="untimed steps before timing")
    parser.add_argument("--steps", type=int, default=50, help="timed steps")
    parser.add_argument("--device", default=None, help="cpu or cuda; default: GPU if present")
    parser.add_argument("--compile", action="store_true", help="torch.compile the RHS core")
    parser.add_argument("--profile", action="store_true", help="break the step into regions")
    parser.add_argument("--float64", action="store_true", help="use double precision")
    parser.add_argument("--output", type=Path, default=None, help="snapshot directory; none: off")
    parser.add_argument(
        "--output-interval", type=float, default=None, help="time between snapshots; t_end/10"
    )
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

    def make(output: Checkpoints | None = None) -> Simulation:
        return Simulation.create(
            runtime,
            mesh,
            ShallowWater(2),
            MUSCL(),
            Rusanov(),
            Boundaries.uniform(Reflective(), mesh),
            SSPRK2(),
            RadialDamBreak(center=(0.5, 0.5), radius=0.2, eta_inside=2.0, eta_outside=1.0),
            compiled=args.compile,
            output=output,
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

    if args.profile:
        profile_regions(simulation, runtime, args.steps, sync)

    # A fresh run to the end time, for the physics result, the step count and the output.
    output = None
    if args.output is not None:
        output = Checkpoints(args.output, args.output_interval or args.t_end / 10)
    simulation = make(output)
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
