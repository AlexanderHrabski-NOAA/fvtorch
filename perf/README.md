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

1. The spack env `fvtorch`, with Kokkos (Serial) and Catch2 built by the Intel compilers:

   ```
   source <spack>/share/spack/setup-env.sh
   module load intel-oneapi-compilers
   spack compiler find
   spack env create fvtorch
   spack env activate fvtorch
   spack add 'kokkos cxxstd=20 %oneapi' 'catch2 %oneapi'
   spack concretize -f && spack install
   ```

   Leave `openmpi` out. MPI is Ursa's HPC-X module, which is built for the InfiniBand
   network. `module spider hpcx-mpi` lists its versions and the compiler module each needs.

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
   module load intel-oneapi-compilers hpcx-mpi
   cd cpp
   cmake --preset release -DCMAKE_CXX_COMPILER=icpx -DMPIEXEC_EXECUTABLE="$(which mpiexec)"
   cmake --build --preset release -j 8 --target run
   ldd build/release/apps/run | grep libmpi   # should be the HPC-X library
   ```

   The overrides replace the preset's `clang++`, which Ursa lacks, and its `mpiexec` in the
   spack env. Delete `cpp/build/release` first if it was configured with another compiler
   or MPI.

4. A small check, in a debug job (30 min limit). It exercises both drivers and the launch:

   ```
   salloc -A <project> -p u1-compute -q debug -N 1 --ntasks-per-node=192 --exclusive -t 30
   source <spack>/share/spack/setup-env.sh && spack env activate fvtorch
   module load intel-oneapi-compilers hpcx-mpi
   export CXX=g++
   .venv/bin/python perf/study.py --ranks 1 2 4 --strong-n 256 --reps 1 --steps 10 \
       --warmup 3 --out /tmp/check.json
   ```

   `study.py` reads `SLURM_NTASKS`, which Slurm sets only if the allocation asks for tasks.
   `torch.compile` builds with `$CXX` and passes GCC flags, which `icpx` rejects.

5. The study, from the repository root:

   ```
   sbatch --export=NONE -A <project> perf/ursa.sbatch
   ```

   It asks for 2 nodes (384 ranks), 4 hours, `--exclusive` (nodes are shared by default,
   which would put other jobs' memory traffic in the timings). Change `RANKS`,
   `STRONG_N`, `WEAK_N`, `REPS` and `STEPS` by exporting them, `SPACK_SETUP` if spack is
   not in `$HOME/spack`, and `MODULES` (default `"intel-oneapi-compilers hpcx-mpi"`) for
   other module versions. Submit without `--export=NONE` when overriding, or the variables
   are dropped. After a time limit, resubmit: finished cases are kept.

6. The report, on a login node: `uv run python perf/report.py`.

## Reading the results

Run the ceiling first (the job does). Ranks fill a node before the next, so speedups up to
192 ranks are on-node and the step after is the first with the interconnect. Compare a
loss in strong scaling with the ceiling's slowdown at the same rank count before blaming
communication, as on the laptop (`report.md`).

## Not tested on Ursa

The check of step 4 runs, on one node. The batch job, `ceiling.py` and runs across nodes
have not.

- If the C++ driver fails to start under `srun`, set `SLURM_MPI_TYPE=pmix` or use
  `--cpp-launcher mpirun`.
- `ceiling.py` starts its serial C++ copies with `srun --mpi=none`. Check that HPC-X
  initializes that way.
- The torch ranks rendezvous over gloo at `MASTER_ADDR` (first node) and a port per
  launch. If the group hangs or picks the wrong interface, set `GLOO_SOCKET_IFNAME`.
- Every torch-compiled rank compiles during warm-up, which is untimed.
- Serial baselines at the large strong grid are slow in eager torch (an estimated second per
  step at 2048, scaled from 1024 on the laptop). Lower `STRONG_N` or `STEPS` if the job runs long.
