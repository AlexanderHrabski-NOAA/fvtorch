"""Structured meshes: the global domain, this rank's block of it, and index helpers."""

import abc
import dataclasses
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor

from fvtorch.runtime import Runtime


class Mesh(abc.ABC):
    """Logically rectangular block of cells within a global domain.

    The state is ``U[nvar, *spatial]`` with x fastest, so direction ``d`` (x=0, y=1, ...)
    is tensor axis ``ndim - d``. This class is the only place that translates a direction
    to an axis, and it hands out slices so no other code writes one.

    The index helpers act on the local block, padded with ``ng`` ghost cells along ``d``
    only, since the scheme is unsplit and never needs corner ghosts. The geometry methods
    are left to subclasses, which are frozen dataclasses.

    Attributes
    ----------
    global_shape : tuple of int
        Cells per direction in the whole domain, in physics order (x first).
    start : tuple of int
        Global index of this block's first cell in each direction.
    shape : tuple of int
        Cells per direction in this block.
    periodic : tuple of bool
        Whether the domain wraps around in each direction. The decomposition reads it to
        connect neighbors.
    """

    global_shape: tuple[int, ...]
    start: tuple[int, ...]
    shape: tuple[int, ...]
    periodic: tuple[bool, ...]

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions."""
        return len(self.shape)

    def block(self, start: tuple[int, ...], shape: tuple[int, ...]) -> Self:
        """The same domain restricted to cells ``start`` to ``start + shape``."""
        return dataclasses.replace(self, start=start, shape=shape)

    def physical(self, d: int, side: int) -> bool:
        """Whether the low (``side=0``) or high (``side=1``) face along ``d`` is a
        physical boundary: not periodic and at the end of the domain."""
        if side == 0:
            at_end = self.start[d] == 0
        else:
            at_end = self.start[d] + self.shape[d] == self.global_shape[d]
        return at_end and not self.periodic[d]

    def axis(self, d: int) -> int:
        """Axis of ``U`` along direction ``d``."""
        # Axis 0 is the variables and x is the fastest, i.e. last, spatial axis.
        return self.ndim - d

    def placement(self, nvar: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Where this block's ``(nvar, *spatial)`` array sits in the global array.

        Parameters
        ----------
        nvar : int
            Length of the leading axis, which the block shares with the global array.

        Returns
        -------
        tuple of tuple of int
            ``(global_shape, offset)`` in tensor-axis order: the shape of the global
            ``(nvar, *spatial)`` array and the global index of this block's first element.
        """
        shape, offset = [nvar] * (self.ndim + 1), [0] * (self.ndim + 1)
        for d in range(self.ndim):
            shape[self.axis(d)] = self.global_shape[d]
            offset[self.axis(d)] = self.start[d]
        return tuple(shape), tuple(offset)

    def slab(self, d: int, start: int, stop: int) -> tuple[slice, ...]:
        """Index selecting ``start:stop`` along direction ``d`` and everything else."""
        index = [slice(None)] * (self.ndim + 1)
        index[self.axis(d)] = slice(start, stop)
        return tuple(index)

    def interior(self, d: int, ng: int) -> tuple[slice, ...]:
        """Index of the interior cells of an array padded by ``ng`` along ``d``."""
        return self.slab(d, ng, ng + self.shape[d])

    def ghost(self, d: int, side: int, ng: int) -> tuple[slice, ...]:
        """Index of the low (``side=0``) or high (``side=1``) ghost cells along ``d``."""
        n = self.shape[d]
        return self.slab(d, 0, ng) if side == 0 else self.slab(d, ng + n, 2 * ng + n)

    def edge(self, d: int, side: int, width: int) -> tuple[slice, ...]:
        """Index of the ``width`` cells of an unpadded block nearest its low (``side=0``)
        or high (``side=1``) face along ``d``."""
        n = self.shape[d]
        if not 1 <= width <= n:
            raise ValueError(f"an edge of {width} cells does not fit in {n} cells")
        return self.slab(d, 0, width) if side == 0 else self.slab(d, n - width, n)

    def face_stencil(self, d: int, ng: int, offset: int) -> tuple[slice, ...]:
        """Index of the cell ``offset`` places from each of the ``n + 1`` faces along ``d``.

        Offset ``-1`` is the cell to the left (lower along ``d``) of each face and ``0``
        the cell to the right, so ``-ng <= offset < ng`` in an array padded by ``ng``.
        """
        if not -ng <= offset < ng:
            raise ValueError(f"offset {offset} reaches past {ng} ghost cells")
        start = ng + offset
        return self.slab(d, start, start + self.shape[d] + 1)

    def left_cells(self, d: int, ng: int) -> tuple[slice, ...]:
        """Index of the cell to the left of each of the ``n + 1`` faces along ``d``."""
        return self.face_stencil(d, ng, -1)

    def right_cells(self, d: int, ng: int) -> tuple[slice, ...]:
        """Index of the cell to the right of each of the ``n + 1`` faces along ``d``."""
        return self.face_stencil(d, ng, 0)

    def lower_faces(self, d: int) -> tuple[slice, ...]:
        """Index of the lower face of each cell in a face array with ``n + 1`` faces."""
        return self.slab(d, 0, self.shape[d])

    def upper_faces(self, d: int) -> tuple[slice, ...]:
        """Index of the upper face of each cell in a face array with ``n + 1`` faces."""
        return self.slab(d, 1, self.shape[d] + 1)

    def vertex_to_cells(self, V: Tensor) -> Tensor:
        """Mean of each cell's ``2**ndim`` corner values.

        Parameters
        ----------
        V : Tensor, shape (nvar, *vertices)
            Values at the vertices, ``n + 1`` per direction.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """
        return self._average_across(V, range(self.ndim))

    def vertex_to_faces(self, V: Tensor, d: int) -> Tensor:
        """Mean of the corner values of each face normal to ``d``.

        Parameters
        ----------
        V : Tensor, shape (nvar, *vertices)
            Values at the vertices, ``n + 1`` per direction.
        d : int
            Direction normal to the faces.

        Returns
        -------
        Tensor
            ``n + 1`` faces along ``d`` and ``n`` cells along every other direction.
        """
        return self._average_across(V, (e for e in range(self.ndim) if e != d))

    def _average_across(self, V: Tensor, directions: Iterable[int]) -> Tensor:
        """Average neighboring vertices along each of ``directions``, ``n + 1`` to ``n``."""
        for e in directions:
            V = 0.5 * (V[self.lower_faces(e)] + V[self.upper_faces(e)])
        return V

    @abc.abstractmethod
    def coords(self, runtime: Runtime) -> tuple[Tensor, ...]:
        """Cell-center coordinates (x first), global, each of shape ``(*spatial)``."""

    @abc.abstractmethod
    def vertex_coords(self, runtime: Runtime) -> tuple[Tensor, ...]:
        """Vertex coordinates (x first), global, ``n + 1`` points per direction."""

    @abc.abstractmethod
    def cell_volume(self, runtime: Runtime) -> Tensor:
        """Cell volume, broadcastable against ``(*spatial)``."""

    @abc.abstractmethod
    def face_area(self, d: int, runtime: Runtime) -> Tensor:
        """Area of the faces normal to direction ``d``, broadcastable against the faces."""

    @abc.abstractmethod
    def length_scale(self, d: int, runtime: Runtime) -> Tensor:
        """Cell width along direction ``d``, broadcastable against ``(*spatial)``."""


@dataclass(frozen=True)
class CartesianMesh(Mesh):
    """Uniform Cartesian block.

    Parameters
    ----------
    global_shape : tuple of int
        Cells per direction in the whole domain, in physics order (x first).
    dx : tuple of float
        Cell width per direction.
    origin : tuple of float
        Coordinates of the domain's lower corner.
    periodic : tuple of bool
        Whether the domain wraps around in each direction.
    start : tuple of int
        Global index of this block's first cell in each direction.
    shape : tuple of int
        Cells per direction in this block.
    """

    global_shape: tuple[int, ...]
    dx: tuple[float, ...]
    origin: tuple[float, ...]
    periodic: tuple[bool, ...]
    start: tuple[int, ...]
    shape: tuple[int, ...]

    @classmethod
    def whole(
        cls,
        global_shape: tuple[int, ...],
        dx: tuple[float, ...],
        origin: tuple[float, ...],
        periodic: tuple[bool, ...],
    ) -> Self:
        """Mesh whose block is the entire domain."""
        return cls(global_shape, dx, origin, periodic, (0,) * len(global_shape), global_shape)

    def __post_init__(self) -> None:
        fields = (self.global_shape, self.dx, self.origin, self.periodic, self.start, self.shape)
        if len({len(f) for f in fields}) != 1:
            raise ValueError("every per-direction tuple needs one entry per direction")
        if any(n < 1 for n in self.shape):
            raise ValueError("every direction needs at least one cell")
        if any(
            s < 0 or s + n > g
            for s, n, g in zip(self.start, self.shape, self.global_shape, strict=True)
        ):
            raise ValueError("the block must lie inside the domain")

    def coords(self, runtime: Runtime) -> tuple[Tensor, ...]:
        """Cell-center coordinates (x first), each of shape ``(*spatial)``, dtype from
        ``runtime``."""
        return self._grid(runtime, offset=0.5, extra=0)

    def vertex_coords(self, runtime: Runtime) -> tuple[Tensor, ...]:
        """Vertex coordinates (x first), ``n + 1`` points per direction, dtype from
        ``runtime``."""
        return self._grid(runtime, offset=0.0, extra=1)

    def _grid(self, runtime: Runtime, offset: float, extra: int) -> tuple[Tensor, ...]:
        """Points ``offset`` cells past each index, ``n + extra`` per direction."""
        kwargs = {"dtype": runtime.dtype, "device": runtime.device}
        points = [
            o + (torch.arange(s, s + n + extra, **kwargs) + offset) * dx
            for s, n, dx, o in zip(self.start, self.shape, self.dx, self.origin, strict=True)
        ]
        # meshgrid's output axes follow its argument order; x must be the last axis.
        return tuple(reversed(torch.meshgrid(*reversed(points), indexing="ij")))

    def cell_volume(self, runtime: Runtime) -> Tensor:
        """Cell volume, a scalar tensor."""
        return _scalar(math.prod(self.dx), runtime)

    def face_area(self, d: int, runtime: Runtime) -> Tensor:
        """Area of the faces normal to ``d`` (1 in 1D), a scalar tensor."""
        return _scalar(math.prod(w for e, w in enumerate(self.dx) if e != d), runtime)

    def length_scale(self, d: int, runtime: Runtime) -> Tensor:
        """Cell width ``dx[d]``, a scalar tensor."""
        return _scalar(self.dx[d], runtime)


def _scalar(value: float, runtime: Runtime) -> Tensor:
    return torch.tensor(value, dtype=runtime.dtype, device=runtime.device)
