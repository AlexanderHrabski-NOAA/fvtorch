"""Plot each conservative variable of the last frame in a `Checkpoints` directory.

Reads the snapshots of either tree: the Python solver's, or the C++ mirror's, which carry a
``metadata.json``.

Usage: ``uv run plot.py output [--save figure.png]``.
"""

import argparse
import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt

import fvtorch.output


def reader(directory: Path) -> ModuleType:
    """The module whose ``read`` and ``frames`` load the snapshots in ``directory``."""
    if not (directory / "grid" / "metadata.json").exists():
        return fvtorch.output
    path = Path(__file__).parent / "cpp" / "tools" / "read.py"
    spec = importlib.util.spec_from_file_location("fvkokkos_read", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="snapshot directory written by a run")
    parser.add_argument("--save", type=Path, default=None, help="write the figure here; else show")
    args = parser.parse_args()

    snapshots = reader(args.directory)
    last = snapshots.frames(args.directory)[-1]
    coords = snapshots.read(args.directory / "grid")["coords"]
    frame = snapshots.read(last)
    U, t = frame["U"], frame["t"]
    ndim = coords.shape[0]
    if ndim not in (1, 2):
        raise SystemExit(f"only 1D and 2D runs can be plotted, not {ndim}D")

    fig, axes = plt.subplots(1, len(U), figsize=(4 * len(U), 3.5), squeeze=False)
    for i, ax in enumerate(axes[0]):
        if ndim == 1:
            ax.plot(coords[0], U[i])
            ax.set_xlabel("x")
        else:
            # coords[0] is x and coords[1] is y, each shaped (ny, nx) like U[i].
            mesh = ax.pcolormesh(coords[0], coords[1], U[i], shading="nearest")
            fig.colorbar(mesh, ax=ax)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        ax.set_title(f"U[{i}]")
    fig.suptitle(f"{last.name}, t = {float(t):.4g}")
    fig.tight_layout()

    if args.save is None:
        plt.show()
    else:
        fig.savefig(args.save, dpi=150)


if __name__ == "__main__":
    main()
