"""Process context: which process this is and where its tensors live."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import torch
import torch.distributed as dist

# (rank, world size, local rank) variables per launcher, most specific first: torchrun
# inside srun and mpirun inside a SLURM allocation also set the SLURM variables.
_LAUNCHERS = (
    ("RANK", "WORLD_SIZE", "LOCAL_RANK"),  # torchrun
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK"),  # Open MPI
    ("PMI_RANK", "PMI_SIZE", "MPI_LOCALRANKID"),  # MPICH, Intel MPI
    ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"),  # srun
)


def launcher_ranks(environ: Mapping[str, str]) -> tuple[int, int, int]:
    """Rank, world size and local rank set by the launcher.

    Recognizes torchrun, Open MPI, MPICH / Intel MPI and SLURM ``srun``, in that order.

    Parameters
    ----------
    environ : Mapping[str, str]
        Environment variables, usually ``os.environ``.

    Returns
    -------
    tuple of int
        ``(rank, world_size, local_rank)``; ``(0, 1, 0)`` when no launcher is found.
    """
    for rank, size, local in _LAUNCHERS:
        if rank in environ:
            return int(environ[rank]), int(environ[size]), int(environ[local])
    return 0, 1, 0


@dataclass(frozen=True)
class Runtime:
    """Execution context of this process.

    Created once at startup and passed explicitly. It is the single source of the
    device and dtype of every tensor the solver creates.

    Parameters
    ----------
    rank : int
        Index of this process among all processes.
    world_size : int
        Number of processes.
    device : torch.device
        Where this process allocates tensors.
    dtype : torch.dtype
        Floating-point type of the solution.
    """

    rank: int
    world_size: int
    device: torch.device
    dtype: torch.dtype = torch.float32

    @classmethod
    def from_environment(
        cls, device: str | torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> Self:
        """Runtime read from the launcher environment.

        With several processes this also initializes the ``torch.distributed`` process
        group, using ``env://`` rendezvous. torchrun sets ``MASTER_ADDR`` and
        ``MASTER_PORT``; SLURM and MPI job scripts must export them. This is the only
        ``torch.distributed`` call outside ``Decomposition``, and it only sets up the group.

        Parameters
        ----------
        device : str or torch.device, optional
            Device to use. Defaults to the accelerator if one is present, else the CPU.
            A non-CPU device without an index gets this process's local rank as index.
        dtype : torch.dtype
            Floating-point type of the solution.
        """
        rank, world_size, local_rank = launcher_ranks(os.environ)
        device = _local_device(device, local_rank)
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(
                backend=dist.get_default_backend_for_device(device),
                rank=rank,
                world_size=world_size,
                device_id=None if device.type == "cpu" else device,
            )
        return cls(rank, world_size, device, dtype)

    def close(self) -> None:
        """Destroy the process group, if one was initialized."""
        if dist.is_initialized():
            dist.destroy_process_group()


def _local_device(device: str | torch.device | None, local_rank: int) -> torch.device:
    """The requested device, else the accelerator or CPU, indexed by local rank."""
    if device is None:
        has_accelerator = torch.accelerator.is_available()
        device = torch.accelerator.current_accelerator() if has_accelerator else "cpu"
    device = torch.device(device)
    if device.type == "cpu" or device.index is not None:
        return device
    return torch.device(device.type, local_rank)
