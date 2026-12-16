"""Initial conditions: the conservative state the simulation starts from."""

import abc
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from fvtorch.mesh import Mesh
from fvtorch.runtime import Runtime
from fvtorch.systems import System


class InitialCondition(abc.ABC):
    """Initial state on the block's interior cells, stated in primitive variables.

    A subclass gives the primitive state; calling the condition converts it to
    conservative form with the system and the static fields at the cell centers, the
    same fields the right-hand side uses. A state that the system keeps steady, such as
    a lake at rest, therefore starts exactly steady. A condition is stateless static
    configuration and receives the system on each call.
    """

    @abc.abstractmethod
    def primitive(self, mesh: Mesh, static: Mapping[str, Tensor], runtime: Runtime) -> Tensor:
        """Primitive state on the cells of ``mesh``.

        Parameters
        ----------
        mesh : Mesh
            The block the state covers.
        static : Mapping[str, Tensor], each of shape (1, *spatial)
            Static fields at the cell centers.
        runtime : Runtime
            Source of the state's device and dtype.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """

    def __call__(
        self, system: System, mesh: Mesh, static: Mapping[str, Tensor], runtime: Runtime
    ) -> Tensor:
        """Conservative initial state on the cells of ``mesh``.

        Parameters
        ----------
        system : System
            The physics, which converts the primitive state.
        mesh : Mesh
            The block the state covers.
        static : Mapping[str, Tensor], each of shape (1, *spatial)
            Static fields at the cell centers, e.g. ``FiniteVolume.static.cells``.
        runtime : Runtime
            Source of the state's device and dtype.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """
        W = self.primitive(mesh, static, runtime)
        if W.shape[0] != system.nvar:
            raise ValueError(f"{W.shape[0]} variables for a system of {system.nvar}")
        return system.to_conservative(W, static)


@dataclass(frozen=True)
class LakeAtRest(InitialCondition):
    """Shallow water at rest: flat surface elevation and zero velocity.

    The depth is ``eta - b`` with the bottom at the cell centers, so the well-balanced
    scheme keeps the state exactly at rest. The water must be wet: ``eta > b``.

    Parameters
    ----------
    eta : float
        Surface elevation.
    """

    eta: float

    def primitive(self, mesh: Mesh, static: Mapping[str, Tensor], runtime: Runtime) -> Tensor:
        """``(eta, 0, ...)`` on every cell.

        Parameters
        ----------
        mesh : Mesh
            The block the state covers.
        static : Mapping[str, Tensor]
            Unused.
        runtime : Runtime
            Source of the state's device and dtype.

        Returns
        -------
        Tensor, shape (ndim + 1, *spatial)
        """
        x = mesh.coords(runtime)[0]
        return _still_water(torch.full_like(x, self.eta), mesh.ndim)


@dataclass(frozen=True)
class DamBreak(InitialCondition):
    """Planar shallow-water dam break: still water with a surface step across a plane.

    The dam is the plane ``x_d = position`` in global coordinates. Each cell takes the
    surface elevation of the side its center lies on; a center on the dam takes the high
    side. The water must be wet on both sides: ``eta > b``. The step is sharp, so the
    state is differentiable in the bottom but not in ``position``.

    Parameters
    ----------
    d : int
        Direction normal to the dam, x=0, y=1, ...
    position : float
        Coordinate of the dam along ``d``.
    eta : tuple of float
        Surface elevation on the low (``eta[0]``, ``x_d < position``) and high
        (``eta[1]``) side along ``d``.
    """

    d: int
    position: float
    eta: tuple[float, float]

    def __post_init__(self) -> None:
        if self.d < 0:
            raise ValueError("the direction must be non-negative")

    def primitive(self, mesh: Mesh, static: Mapping[str, Tensor], runtime: Runtime) -> Tensor:
        """``(eta[side], 0, ...)`` on each side of the dam.

        Parameters
        ----------
        mesh : Mesh
            The block the state covers. It needs direction ``d``.
        static : Mapping[str, Tensor]
            Unused.
        runtime : Runtime
            Source of the state's device and dtype.

        Returns
        -------
        Tensor, shape (ndim + 1, *spatial)
        """
        if self.d >= mesh.ndim:
            raise ValueError(f"direction {self.d} is not in a {mesh.ndim}-dimensional mesh")
        x = mesh.coords(runtime)[self.d]
        low, high = self.eta
        eta = torch.where(x < self.position, torch.full_like(x, low), torch.full_like(x, high))
        return _still_water(eta, mesh.ndim)


@dataclass(frozen=True)
class RadialDamBreak(InitialCondition):
    """Radial shallow-water dam break: still water raised inside a ball.

    The dam is the circle (2D), sphere (3D) or pair of points (1D) of ``radius`` around
    ``center``, in global coordinates. Each cell takes the surface elevation of the side
    its center lies on; a center on the dam is outside. The water must be wet: ``eta > b``.
    The step is sharp, so the state is differentiable in the bottom but not in
    ``center`` or ``radius``.

    Parameters
    ----------
    center : tuple of float
        Center of the dam, x first.
    radius : float
        Radius of the dam.
    eta_inside : float
        Surface elevation inside the dam.
    eta_outside : float
        Surface elevation outside the dam.
    """

    center: tuple[float, ...]
    radius: float
    eta_inside: float
    eta_outside: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("the radius must be positive")

    def primitive(self, mesh: Mesh, static: Mapping[str, Tensor], runtime: Runtime) -> Tensor:
        """``(eta_inside, 0, ...)`` inside the dam, ``(eta_outside, 0, ...)`` outside.

        Parameters
        ----------
        mesh : Mesh
            The block the state covers. It must have one dimension per coordinate of
            ``center``.
        static : Mapping[str, Tensor]
            Unused.
        runtime : Runtime
            Source of the state's device and dtype.

        Returns
        -------
        Tensor, shape (ndim + 1, *spatial)
        """
        if len(self.center) != mesh.ndim:
            raise ValueError(f"center has {len(self.center)} coordinates, mesh {mesh.ndim}")
        coords = mesh.coords(runtime)
        r2 = sum((x - c) ** 2 for x, c in zip(coords, self.center, strict=True))
        inside, outside = (
            torch.full_like(r2, self.eta_inside),
            torch.full_like(r2, self.eta_outside),
        )
        return _still_water(torch.where(r2 < self.radius**2, inside, outside), mesh.ndim)


def _still_water(eta: Tensor, ndim: int) -> Tensor:
    """Primitive shallow-water state ``(eta, 0, ...)`` with ``ndim`` zero velocities."""
    return torch.cat([eta[None], eta.new_zeros((ndim, *eta.shape))])
