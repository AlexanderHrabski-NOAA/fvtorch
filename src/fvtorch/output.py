"""Output: snapshots of the simulation at fixed simulated-time intervals.

A snapshot is written collectively by every rank, each contributing its own block, and
read back in a single process as global numpy arrays.
"""

import abc
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch import Tensor

from fvtorch.mesh import Mesh


class Output(abc.ABC):
    """Destination of snapshots taken at the simulated times ``start + k * interval``.

    Frame ``k`` is the snapshot at `time` ``(k)``. The grid, written once, holds the
    fields that do not change in time. Writing is collective: every rank calls each
    write with its own block, between time steps.

    Attributes
    ----------
    interval : float
        Simulated time between frames.
    start : float
        Time of frame 0.
    """

    interval: float
    start: float

    def time(self, frame: int) -> float:
        """Simulated time of ``frame``."""
        return self.start + frame * self.interval

    @abc.abstractmethod
    def write_grid(self, mesh: Mesh, fields: Mapping[str, Tensor]) -> None:
        """Write the fields that do not change in time.

        Parameters
        ----------
        mesh : Mesh
            This rank's block.
        fields : dict of str to Tensor, each of shape (k, *spatial)
            Fields on the block's cells, such as coordinates and static fields.
        """

    @abc.abstractmethod
    def write_frame(self, frame: int, mesh: Mesh, fields: Mapping[str, Tensor]) -> None:
        """Write one snapshot.

        Parameters
        ----------
        frame : int
            Index of the snapshot.
        mesh : Mesh
            This rank's block.
        fields : dict of str to Tensor
            Fields on the block's cells, of shape ``(k, *spatial)``, or 0-dim tensors
            that are the same on every rank, such as the time.
        """


@dataclass(frozen=True)
class Checkpoints(Output):
    """Distributed-checkpoint snapshots, one directory per frame.

    The grid goes to ``directory/grid`` and frame ``k`` to ``directory/frame_<k>``, with
    ``k`` zero-padded to five digits. Each is a ``torch.distributed.checkpoint``
    directory in which every rank writes its own block as a shard of the global array,
    so a snapshot reads back on any number of processes; `read` loads one in a single
    process. Writes are synchronous and synchronize with the device.

    Parameters
    ----------
    directory : Path
        Where the snapshots go. It is created if missing.
    interval : float
        Simulated time between frames, positive.
    start : float
        Time of frame 0.
    """

    directory: Path
    interval: float
    start: float = 0.0

    def __post_init__(self) -> None:
        if self.interval <= 0:
            raise ValueError(f"the output interval must be positive, not {self.interval}")

    def write_grid(self, mesh: Mesh, fields: Mapping[str, Tensor]) -> None:
        """Write the fields that do not change in time to ``directory/grid``."""
        _save(Path(self.directory) / "grid", mesh, fields)

    def write_frame(self, frame: int, mesh: Mesh, fields: Mapping[str, Tensor]) -> None:
        """Write one snapshot to ``directory/frame_<frame>``."""
        _save(Path(self.directory) / f"frame_{frame:05d}", mesh, fields)


def read(path: str | Path) -> dict[str, np.ndarray]:
    """Load a snapshot written by `Checkpoints` as global arrays, in this process alone.

    Parameters
    ----------
    path : str or Path
        A snapshot directory, such as ``directory/frame_00000`` or ``directory/grid``.

    Returns
    -------
    dict of str to numpy.ndarray
        Each field over the whole domain, block fields of shape ``(k, *spatial)`` with
        x the last axis, in the dtype it was written in.
    """
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata().state_dict_metadata
    fields = {
        name: torch.empty(entry.size, dtype=entry.properties.dtype)
        for name, entry in metadata.items()
        if isinstance(entry, dcp.TensorStorageMetadata)
    }
    with _single_process_expected():
        dcp.load(fields, storage_reader=reader, no_dist=True)
    return {name: field.numpy() for name, field in fields.items()}


def frames(directory: str | Path) -> list[Path]:
    """The frame directories written by `Checkpoints` to ``directory``, in order."""
    return sorted(Path(directory).glob("frame_*"))


def _save(path: Path, mesh: Mesh, fields: Mapping[str, Tensor]) -> None:
    """Save ``fields`` collectively, block fields as shards of their global arrays."""
    state_dict = {name: _shard(field, mesh) for name, field in fields.items()}
    # Without a process group, as in a serial run, DCP saves from this process alone.
    with _single_process_expected():
        dcp.save(state_dict, checkpoint_id=path)


@contextmanager
def _single_process_expected() -> Iterator[None]:
    """Silence DCP's warning that it runs in a single process, which is intended here."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.distributed is disabled", UserWarning)
        yield


def _shard(field: Tensor, mesh: Mesh) -> Tensor:
    """``field`` itself if 0-dim, else a view of it tagged with its place in the global array."""
    if field.ndim == 0:
        return field
    if field.ndim != mesh.ndim + 1:
        raise ValueError(f"a block field has shape (k, *spatial), not {tuple(field.shape)}")
    global_shape, offset = mesh.placement(field.shape[0])
    # A fresh view carries the CheckpointableTensor attributes, leaving the caller's tensor
    # untouched; DCP then writes it as one shard at ``offset``.
    shard = field.view(field.shape)
    shard.global_shape = global_shape
    shard.global_offsets = (offset,)
    shard.local_offsets = ((0,) * field.ndim,)
    shard.local_sizes = (tuple(field.shape),)
    return shard
