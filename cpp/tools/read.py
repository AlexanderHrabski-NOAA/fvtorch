"""Read the MPI-IO snapshots written by the C++ mirror's ``Checkpoints``.

The functions match `fvtorch.output.read` and `fvtorch.output.frames`, so a script reads a
snapshot of either tree into the same dict of global numpy arrays. A snapshot directory
holds ``metadata.json``, which lists each field's raw C-order file, numpy dtype and global
shape.
"""

import json
from pathlib import Path

import numpy as np


def read(path: str | Path) -> dict[str, np.ndarray]:
    """Load a snapshot written by the C++ ``Checkpoints`` as global arrays.

    Parameters
    ----------
    path : str or Path
        A snapshot directory, such as ``directory/frame_00000`` or ``directory/grid``.

    Returns
    -------
    dict of str to numpy.ndarray
        Each field over the whole domain, block fields of shape ``(k, *spatial)`` with x
        the last axis, in the dtype it was written in; scalars are 0-dim.
    """
    path = Path(path)
    fields = json.loads((path / "metadata.json").read_text())["fields"]
    return {
        name: np.fromfile(path / entry["file"], dtype=entry["dtype"]).reshape(entry["shape"])
        for name, entry in fields.items()
    }


def frames(directory: str | Path) -> list[Path]:
    """The frame directories written by the C++ ``Checkpoints`` to ``directory``, in order."""
    return sorted(Path(directory).glob("frame_*"))
