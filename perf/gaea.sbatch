#!/bin/bash
# Scaling study on Gaea C6, CPU. Submit from the repository root:
#
#   sbatch -A <project> perf/gaea.sbatch
#
# First, on a C6 login node, with the repository under /gpfs/f6:
#
#   module load PrgEnv-intel cmake
#   # Install Kokkos (Serial, Kokkos_ARCH_ZEN4, C++20), built with CC, into $DEPS.
#   cpp/configure.sh CC -DCMAKE_PREFIX_PATH=$DEPS -DBUILD_TESTING=OFF   # in ccmake: c, then g
#   make -C cpp/build -j 8
#   uv sync
#
# Override the sweep or TORCH_CXX with exported variables, e.g. RANKS="1 2 4" sbatch ...
#SBATCH --job-name=fvtorch-perf
#SBATCH --clusters=c6
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=192
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=perf/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

source "$MODULESHOME/init/bash"
module load PrgEnv-intel gcc-native
module list 2>&1

# torch.compile builds with $CXX and passes GCC flags: it needs a recent g++, not icpx.
export CXX=${TORCH_CXX:-g++-13}
command -v "$CXX" >/dev/null || { echo "$CXX not found; set TORCH_CXX" >&2; exit 1; }

# Keep gloo on the Slingshot network.
if [ -e /sys/class/net/hsn0 ]; then
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-hsn0}
fi

export SLURM_EXPORT_ENV=ALL

RANKS=${RANKS:-"1 2 4 8 16 32 64 128 192 384"}
STRONG_N=${STRONG_N:-"512 2048"}
WEAK_N=${WEAK_N:-256}
REPS=${REPS:-3}
STEPS=${STEPS:-50}

# Gaea has its own result files: study.py skips cases already in its output file.
# The ceiling first: it says how much scaling one node can give at all. The study runs
# even if the ceiling fails.
.venv/bin/python perf/ceiling.py --copies 1 2 4 8 16 32 64 128 192 --n "$WEAK_N" \
    --out perf/ceiling-gaea.json || echo "ceiling.py failed" >&2
.venv/bin/python perf/study.py --ranks $RANKS --strong-n $STRONG_N --weak-n "$WEAK_N" \
    --reps "$REPS" --steps "$STEPS" --warmup 10 --out perf/results-gaea.json
