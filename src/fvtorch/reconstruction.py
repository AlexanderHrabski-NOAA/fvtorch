"""Reconstruction: cell values to the states on either side of each face."""

import abc
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from fvtorch.mesh import Mesh


def minmod(a: Tensor, b: Tensor) -> Tensor:
    """Minmod slope limiter.

    Returns the argument of smaller magnitude where ``a`` and ``b`` share a sign, and
    zero where they differ or either is zero. The result is piecewise linear in its
    arguments: it is not differentiable at extrema (``a b = 0``) or at ties
    (``|a| = |b|``), where autograd returns a subgradient.

    Parameters
    ----------
    a, b : Tensor, same shape
        One-sided differences on either side of a cell.

    Returns
    -------
    Tensor, shape of ``a``
        Limited difference across the cell.
    """
    return 0.5 * (torch.sign(a) + torch.sign(b)) * torch.minimum(a.abs(), b.abs())


class Reconstruction(abc.ABC):
    """Reconstruction of face states from cell values, one direction at a time.

    The input is a primitive state padded with ``ng`` ghost cells along direction
    ``d`` only. The output is the pair of states on either side of the ``n + 1`` faces
    normal to ``d``. "Left" is the side lower along ``d`` and "right" the side higher
    along ``d``, in every direction. Every variable is reconstructed the same way, so
    a reconstruction knows nothing about the system.
    """

    @property
    @abc.abstractmethod
    def ng(self) -> int:
        """Stencil width: ghost cells needed on each side of the block along ``d``."""

    @abc.abstractmethod
    def interface_states(self, W: Tensor, mesh: Mesh, d: int) -> tuple[Tensor, Tensor]:
        """States on the left and right of each face normal to ``d``.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state padded with ``ng`` ghost cells on each side along ``d``.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction, x=0, y=1, ...

        Returns
        -------
        W_left, W_right : Tensor
            ``n + 1`` faces along ``d`` and the block's cells along every other
            direction, the shape of the static fields on those faces.
        """


@dataclass(frozen=True)
class PiecewiseConstant(Reconstruction):
    """Piecewise-constant (first-order) reconstruction: each face state is the value
    of the adjacent cell."""

    @property
    def ng(self) -> int:
        """One ghost cell per side."""
        return 1

    def interface_states(self, W: Tensor, mesh: Mesh, d: int) -> tuple[Tensor, Tensor]:
        """The cell values to the left and right of each face normal to ``d``.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state padded with one ghost cell on each side along ``d``.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction, x=0, y=1, ...

        Returns
        -------
        W_left, W_right : Tensor
            ``n + 1`` faces along ``d`` and the block's cells along every other direction.
        """
        return W[mesh.left_cells(d, self.ng)], W[mesh.right_cells(d, self.ng)]


@dataclass(frozen=True)
class MUSCL(Reconstruction):
    """Piecewise-linear MUSCL reconstruction with a slope limiter.

    Each cell gets a linear profile whose slope is the limited pair of one-sided
    differences to its neighbors, evaluated at the cell's faces. It is second order
    where the solution is smooth, and the limiter keeps it free of new extrema. A
    constant state is reproduced exactly.

    Parameters
    ----------
    limiter : callable
        ``limiter(a, b)`` maps the backward and forward differences of a cell to its
        limited difference, elementwise.
    """

    limiter: Callable[[Tensor, Tensor], Tensor] = minmod

    @property
    def ng(self) -> int:
        """Two ghost cells per side: the cell next to a boundary face needs its
        outer neighbor for its slope."""
        return 2

    def interface_states(self, W: Tensor, mesh: Mesh, d: int) -> tuple[Tensor, Tensor]:
        """Limited linear extrapolation to each face normal to ``d`` from either side.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state padded with two ghost cells on each side along ``d``.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction, x=0, y=1, ...

        Returns
        -------
        W_left, W_right : Tensor
            ``n + 1`` faces along ``d`` and the block's cells along every other direction.
        """
        # The four cells around each face, from two on the left to two on the right.
        w_ll, w_l, w_r, w_rr = (W[mesh.face_stencil(d, self.ng, k)] for k in (-2, -1, 0, 1))
        W_left = w_l + 0.5 * self.limiter(w_l - w_ll, w_r - w_l)
        W_right = w_r - 0.5 * self.limiter(w_r - w_l, w_rr - w_r)
        return W_left, W_right
