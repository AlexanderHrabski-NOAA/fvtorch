# Scaling study

Single-threaded ranks, one per core: strong and weak scaling of the torch (eager and
compiled) and C++ drivers, with the `--profile` regions of both, and a hardware ceiling
(`ceiling.py`) that separates what the node costs from what the solver costs.

- `study.py`: the sweep, to `results.json`. Resumes: finished cases are skipped.
- `ceiling.py`: independent serial copies, to `ceiling.json`.
- `report.py`: `report.md` and `scaling.png` from the two.
- `launch.py`, `pin.sh`: laptop (`mpiexec`/`torchrun`, pinned) or Slurm (`srun`) launch.
- `ursa.sbatch`: the study as one Ursa job.

## Ursa setup (CPU)

Ursa compute nodes have 192 cores (2 x 96 AMD Genoa, 2 hardware threads per core) and
the default partition is `u1-compute`. Compute nodes have no external network, so fetch
and build on a login node, or on `u1-service`, which also suits compilation.

Build in `/scratch3` or `/scratch4` under your project (not backed up; keep the work in git).

1. The spack env `fvtorch` (Kokkos Serial, OpenMPI, Catch2, `clang++`) as in `CLAUDE.md`.

2. The Python environment, on a login node:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv sync
   ```

   The locked torch is the CUDA wheel, a multi-GB download that the CPU runs do not use.
   If `$HOME` is small, set `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to scratch first.

3. The C++ driver, from an interactive job on the service partition:

   ```
   salloc -A <project> -p u1-service -t 60 -c 8
   source <spack>/share/spack/setup-env.sh && spack env activate fvtorch
   cd cpp && cmake --preset release && cmake --build --preset release -j 8 --target run
   ```

4. A small check, in a debug job (30 min limit). It exercises both drivers and the launch:

   ```
   salloc -A <project> -p u1-compute -q debug -N 1 --exclusive -t 30
   source <spack>/share/spack/setup-env.sh && spack env activate fvtorch
   .venv/bin/python perf/study.py --ranks 1 2 4 --strong-n 256 --reps 1 --steps 10 \
       --warmup 3 --out /tmp/check.json
   ```

5. The study, from the repository root:

   ```
   sbatch --export=NONE -A <project> perf/ursa.sbatch
   ```

   It asks for 2 nodes (384 ranks), 4 hours, `--exclusive` (nodes are shared by default,
   which would put other jobs' memory traffic in the timings). Change `RANKS`,
   `STRONG_N`, `WEAK_N`, `REPS` and `STEPS` by exporting them, and `SPACK_SETUP` if spack
   is not in `$HOME/spack`. After a time limit, resubmit: finished cases are kept.

6. The report, on a login node: `uv run python perf/report.py`.

## Reading the results

Run the ceiling first (the job does). Ranks fill a node before the next, so speedups up to
192 ranks are on-node and the step after is the first with the interconnect. Compare a
loss in strong scaling with the ceiling's slowdown at the same rank count before blaming
communication, as on the laptop (`report.md`).

## Not tested on Ursa

Written from the RDHPCS docs; the Slurm paths have not run.

- The C++ driver under `srun` needs an OpenMPI built with Slurm support (PMIx). If it
  fails to start, use `--cpp-launcher mpirun`.
- The torch ranks rendezvous over gloo at `MASTER_ADDR` (first node) and a port per
  launch. If the group hangs or picks the wrong interface, set `GLOO_SOCKET_IFNAME`.
- `--compile` needs a C++ compiler on the compute nodes (`g++`, or set `CXX`), and every
  rank compiles during warm-up, which is untimed.
- Serial baselines at the large strong grid are slow in eager torch (an estimated second per
  step at 2048, scaled from 1024 on the laptop). Lower `STRONG_N` or `STEPS` if the job runs long.
