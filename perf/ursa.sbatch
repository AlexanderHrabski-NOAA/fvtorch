#!/bin/bash
# Scaling study on Ursa, CPU. Submit from the repository root, once the setup in
# perf/README.md is done:
#
#   sbatch --export=NONE -A <project> perf/ursa.sbatch
#
# Override the sweep with exported variables, e.g. RANKS="1 2 4" sbatch ...
#SBATCH --job-name=fvtorch-perf
#SBATCH --partition=u1-compute
#SBATCH --qos=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=192
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=perf/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Same environment as the build: Kokkos, OpenMPI and the compilers of the spack env.
source "${SPACK_SETUP:-$HOME/spack/share/spack/setup-env.sh}"
spack env activate fvtorch

RANKS=${RANKS:-"1 2 4 8 16 32 64 128 192 384"}
STRONG_N=${STRONG_N:-"512 2048"}
WEAK_N=${WEAK_N:-256}
REPS=${REPS:-3}
STEPS=${STEPS:-50}

# The ceiling first: it says how much scaling one node can give at all.
.venv/bin/python perf/ceiling.py --copies 1 2 4 8 16 32 64 128 192 --n "$WEAK_N"
.venv/bin/python perf/study.py --ranks $RANKS --strong-n $STRONG_N --weak-n "$WEAK_N" \
    --reps "$REPS" --steps "$STEPS" --warmup 10
