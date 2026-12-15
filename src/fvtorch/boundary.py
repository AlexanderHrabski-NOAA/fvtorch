"""Boundary conditions: ghost cells on the physical faces of the domain."""

import abc
from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor

from fvtorch.mesh import Mesh
from fvtorch.systems import System


class BoundaryCondition(abc.ABC):
    """Ghost cells beyond one physical face, built from the block's interior.

    A condition acts on primitive variables and returns the ghost slab instead of
    writing into the state. It is stateless static configuration and receives the
    system on each call, as `fvtorch.riemann.RiemannSolver` does.
    """

    @abc.abstractmethod
    def ghost_cells(
        self, W: Tensor, system: System, mesh: Mesh, d: int, side: int, ng: int
    ) -> Tensor:
        """Ghost cells beyond the low (``side=0``) or high (``side=1``) face along ``d``.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells, without ghost cells.
        system : System
            The physics, which supplies the reflection signs.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction normal to the face, x=0, y=1, ...
        side : int
            0 for the low face, 1 for the high face.
        ng : int
            Number of ghost cells.

        Returns
        -------
        Tensor
            ``ng`` cells along ``d``, in increasing order along ``d``, and the block's
            cells along every other direction. Dtype and device of ``W``.
        """


@dataclass(frozen=True)
class Reflective(BoundaryCondition):
    """Reflective (solid wall) condition.

    The ghost cells mirror the interior across the face, with each variable scaled by
    the system's reflection sign, so the normal velocity changes sign. The other
    primitives are mirrored unchanged, so a lake at rest stays at rest.
    """

    def ghost_cells(
        self, W: Tensor, system: System, mesh: Mesh, d: int, side: int, ng: int
    ) -> Tensor:
        """Interior cells mirrored across the face, normal velocity reversed.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells, without ghost cells.
        system : System
            The physics, which supplies the reflection signs.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction normal to the face, x=0, y=1, ...
        side : int
            0 for the low face, 1 for the high face.
        ng : int
            Number of ghost cells. The block needs at least ``ng`` cells along ``d``.

        Returns
        -------
        Tensor
            ``ng`` cells along ``d`` and the block's cells along every other direction.
        """
        # Flipping the edge along d puts the cell k places inside the face k places outside.
        mirror = torch.flip(W[mesh.edge(d, side, ng)], dims=(mesh.axis(d),))
        signs = system.reflection_signs(d)
        return torch.cat([mirror[i : i + 1] * s for i, s in enumerate(signs)])


@dataclass(frozen=True)
class ZeroGradient(BoundaryCondition):
    """Zero-gradient (transmissive) condition: every ghost cell copies the cell next to
    the face."""

    def ghost_cells(
        self, W: Tensor, system: System, mesh: Mesh, d: int, side: int, ng: int
    ) -> Tensor:
        """The cell next to the face, repeated ``ng`` times along ``d``.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells, without ghost cells.
        system : System
            Unused.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction normal to the face, x=0, y=1, ...
        side : int
            0 for the low face, 1 for the high face.
        ng : int
            Number of ghost cells.

        Returns
        -------
        Tensor
            ``ng`` cells along ``d`` and the block's cells along every other direction.
        """
        return W[mesh.edge(d, side, 1)].repeat_interleave(ng, dim=mesh.axis(d))


@dataclass(frozen=True)
class Dirichlet(BoundaryCondition):
    """Dirichlet condition: every ghost cell holds a fixed primitive state.

    The ghost cells hold the state, not the face. The flux through the face follows
    from the Riemann solver between the ghost and interior states, so the face value
    is not imposed exactly.

    Parameters
    ----------
    values : tuple of float
        One value per primitive variable, e.g. ``(eta, u_x, ...)`` for shallow water.
    """

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("a Dirichlet condition needs one value per variable")

    def ghost_cells(
        self, W: Tensor, system: System, mesh: Mesh, d: int, side: int, ng: int
    ) -> Tensor:
        """Ghost cells filled with the prescribed state.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells, without ghost cells. Only
            its shape, dtype and device are used.
        system : System
            The physics; its ``nvar`` must match the number of values.
        mesh : Mesh
            The block, which supplies the axis.
        d : int
            Direction normal to the face, x=0, y=1, ...
        side : int
            0 for the low face, 1 for the high face.
        ng : int
            Number of ghost cells.

        Returns
        -------
        Tensor
            ``ng`` cells along ``d`` and the block's cells along every other direction.
        """
        if len(self.values) != system.nvar:
            raise ValueError(f"{len(self.values)} values for {system.nvar} variables")
        shape = list(W.shape)
        shape[mesh.axis(d)] = ng
        return torch.stack(
            [torch.full(shape[1:], v, dtype=W.dtype, device=W.device) for v in self.values]
        )


@dataclass(frozen=True)
class Boundaries:
    """The boundary condition on each face of the global domain.

    Every rank holds the same mapping. A rank applies a condition only on the faces of
    its block that are physical (`fvtorch.mesh.Mesh.physical`); its other faces get
    halos from the decomposition.

    Parameters
    ----------
    faces : tuple of pairs of BoundaryCondition or None
        ``faces[d][side]`` is the condition on the low (``side=0``) or high
        (``side=1``) face along ``d``, and None in a periodic direction.
    """

    faces: tuple[tuple[BoundaryCondition | None, BoundaryCondition | None], ...]

    @classmethod
    def uniform(cls, condition: BoundaryCondition, mesh: Mesh) -> Self:
        """The same condition on every face of ``mesh`` that is not periodic."""
        return cls(tuple((None, None) if p else (condition, condition) for p in mesh.periodic))

    def check(self, mesh: Mesh) -> None:
        """Raise ``ValueError`` unless every non-periodic face of ``mesh``, and only
        those, has a condition."""
        if len(self.faces) != mesh.ndim:
            raise ValueError(f"conditions for {len(self.faces)} directions, mesh has {mesh.ndim}")
        for d, (pair, periodic) in enumerate(zip(self.faces, mesh.periodic, strict=True)):
            if periodic and pair != (None, None):
                raise ValueError(f"direction {d} is periodic and takes no boundary condition")
            if not periodic and None in pair:
                raise ValueError(f"direction {d} needs a boundary condition on both faces")

    def ghost_cells(
        self, W: Tensor, system: System, mesh: Mesh, d: int, side: int, ng: int
    ) -> Tensor:
        """Ghost cells from the condition on face ``(d, side)``.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells, without ghost cells.
        system : System
            The physics, passed on to the condition.
        mesh : Mesh
            The block, which supplies the slices.
        d : int
            Direction normal to the face, x=0, y=1, ...
        side : int
            0 for the low face, 1 for the high face.
        ng : int
            Number of ghost cells.

        Returns
        -------
        Tensor
            ``ng`` cells along ``d`` and the block's cells along every other direction.
        """
        condition = self.faces[d][side]
        if condition is None:
            raise ValueError(f"face {side} along direction {d} has no boundary condition")
        return condition.ghost_cells(W, system, mesh, d, side, ng)
