"""Commands that launch the drivers on one machine or inside a Slurm allocation."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = os.environ.get("FVTORCH_PYTHON", str(ROOT / ".venv" / "bin" / "python"))
CPP = os.environ.get("FVTORCH_CPP", str(ROOT / "cpp" / "build" / "release" / "apps" / "run"))
RUN_PY = str(ROOT / "run.py")
PIN = str(ROOT / "perf" / "pin.sh")
# One task per physical core, bound by Slurm, never on a second hardware thread.
SRUN = ["srun", "-c", "1", "--cpu-bind=cores", "--hint=nomultithread"]


@dataclass(frozen=True)
class Launcher:
    """Builds the launch commands of the Python and C++ drivers.

    Parameters
    ----------
    kind : str
        ``"local"``: ``mpiexec`` and ``torchrun`` on one machine, ranks pinned by ``pin.sh``.
        ``"slurm"``: ``srun`` inside an allocation, ranks bound by Slurm.
    cpp_launcher : str
        With ``"slurm"``, how to start the C++ driver: ``"srun"`` or ``"mpirun"``.
    """

    kind: str
    cpp_launcher: str = "srun"

    def cpp(self, ranks: int, args: list[str]) -> list[str]:
        if self.kind == "local":
            return ["mpiexec", "-n", str(ranks), "--bind-to", "none", PIN, CPP, *args]
        if self.cpp_launcher == "mpirun":
            return ["mpirun", "-n", str(ranks), "--bind-to", "core", "--map-by", "core", CPP, *args]
        return [*SRUN, "-n", str(ranks), CPP, *args]

    def torch(self, ranks: int, args: list[str]) -> list[str]:
        if self.kind == "local":
            torchrun = str(Path(PYTHON).parent / "torchrun")
            return [
                torchrun,
                f"--nproc-per-node={ranks}",
                "--no-python",
                PIN,
                PYTHON,
                RUN_PY,
                *args,
            ]
        # No PMI: the runtime reads the SLURM variables, and PMI_RANK would take precedence.
        return [*SRUN, "--mpi=none", "-n", str(ranks), PYTHON, RUN_PY, *args]

    def single(self, index: int, args: list[str]) -> list[str]:
        """One independent serial C++ copy on its own core; copies may run concurrently."""
        if self.kind == "local":
            return ["taskset", "-c", str(2 * index), CPP, *args]
        return [*SRUN, "--exact", "--mpi=none", "-n", "1", CPP, *args]

    def env(self, port: int) -> dict[str, str]:
        """Environment of a launch: one thread per rank, and the rendezvous for torch."""
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        if self.kind == "slurm":
            nodes = subprocess.run(
                ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
            # Rank 0 lands on the first node of the allocation, as srun fills nodes in order.
            env |= {"MASTER_ADDR": nodes[0], "MASTER_PORT": str(port)}
        return env


def default_launcher() -> str:
    return "slurm" if "SLURM_JOB_ID" in os.environ else "local"
