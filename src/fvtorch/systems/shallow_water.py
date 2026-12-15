"""Shallow-water equations over a bottom topography."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from fvtorch.mesh import Mesh
from fvtorch.runtime import Runtime
from fvtorch.systems import StaticFields, System


def flat_bottom(*x: Tensor) -> Tensor:
    """Bottom elevation zero everywhere.

    Parameters
    ----------
    *x : Tensor
        Coordinates, x first, all of the same shape.

    Returns
    -------
    Tensor
        Zeros of the shape, dtype and device of ``x[0]``.
    """
    return torch.zeros_like(x[0])


@dataclass(frozen=True)
class ShallowWater(System):
    """Shallow-water equations with well-balanced surface reconstruction over a
    continuous bottom.

    The equations are ``dh/dt + div(h u) = 0`` and
    ``d(h u)/dt + div(h u u + g h^2 / 2 I) = -g h grad(b)``. Here ``h`` is the water
    depth, ``u`` the velocity, ``g`` the gravitational acceleration and ``b`` the
    bottom elevation.

    The conservative variables are ``(h, h u_x, h u_y, ...)``. The primitive variables
    are ``(eta, u_x, u_y, ...)``, where ``eta = h + b`` is the surface elevation.
    Index ``1 + d`` is the momentum or velocity along direction ``d``.

    The scheme keeps a lake at rest (``eta`` constant, ``u = 0``) exactly at rest:

    - The bottom is sampled at the cell vertices. Faces and cells take the mean of
      their vertices, so ``b`` has one value per face, shared by both sides.
    - At rest ``eta`` is flat, so its reconstructed face values agree on both sides.
    - The source balances the pressure flux difference, see `source`.

    The water is assumed wet everywhere: ``h > 0`` in every cell and in every
    reconstructed face state. A dry state gives infinite or NaN values and gradients.

    Parameters
    ----------
    ndim : int
        Number of spatial dimensions.
    g : float
        Gravitational acceleration.
    bottom : callable
        Bottom elevation ``b(*x)`` at global coordinates ``x`` (x first). It returns a
        tensor of the coordinates' shape and must be differentiable if gradients with
        respect to the bottom are wanted.
    """

    ndim: int
    g: float = 9.81
    bottom: Callable[..., Tensor] = flat_bottom

    def __post_init__(self) -> None:
        if self.ndim < 1:
            raise ValueError("the system needs at least one spatial dimension")
        if self.g <= 0:
            raise ValueError("gravitational acceleration must be positive")

    @property
    def nvar(self) -> int:
        """Depth plus one momentum per direction: ``ndim + 1``."""
        return self.ndim + 1

    def static_fields(self, mesh: Mesh, runtime: Runtime) -> StaticFields:
        """Bottom elevation ``"b"`` on the cells and faces of ``mesh``.

        Parameters
        ----------
        mesh : Mesh
            The block the fields cover. It must have the system's ``ndim``.
        runtime : Runtime
            Source of the fields' device and dtype.

        Returns
        -------
        StaticFields
            ``"b"`` of shape ``(1, *spatial)`` on cells, and on faces with ``n + 1``
            faces along the normal direction.
        """
        if mesh.ndim != self.ndim:
            raise ValueError(f"mesh has {mesh.ndim} dimensions, the system {self.ndim}")
        vertices = self.bottom(*mesh.vertex_coords(runtime))[None]
        cells = {"b": mesh.vertex_to_cells(vertices)}
        faces = tuple({"b": mesh.vertex_to_faces(vertices, d)} for d in range(self.ndim))
        return StaticFields(cells, faces)

    def to_primitive(self, U: Tensor, static: Mapping[str, Tensor]) -> Tensor:
        """Surface elevation and velocity from depth and momentum.

        Parameters
        ----------
        U : Tensor, shape (nvar, *shape)
            Conservative state ``(h, h u_x, ...)``.
        static : Mapping[str, Tensor], each of shape (1, *shape)
            Holds the bottom elevation ``"b"`` at the same points as ``U``.

        Returns
        -------
        Tensor, shape (nvar, *shape)
            Primitive state ``(eta, u_x, ...)``.
        """
        h = U[:1]
        return torch.cat([h + static["b"], U[1:] / h])

    def to_conservative(self, W: Tensor, static: Mapping[str, Tensor]) -> Tensor:
        """Depth and momentum from surface elevation and velocity.

        Parameters
        ----------
        W : Tensor, shape (nvar, *shape)
            Primitive state ``(eta, u_x, ...)``.
        static : Mapping[str, Tensor], each of shape (1, *shape)
            Holds the bottom elevation ``"b"`` at the same points as ``W``.

        Returns
        -------
        Tensor, shape (nvar, *shape)
            Conservative state ``(h, h u_x, ...)``.
        """
        h = W[:1] - static["b"]
        return torch.cat([h, h * W[1:]])

    def flux(self, U: Tensor, d: int) -> Tensor:
        """Shallow-water flux along ``d``: ``(h u_d, h u u_d + g h^2 / 2 e_d)``.

        Parameters
        ----------
        U : Tensor, shape (nvar, *shape)
            Conservative state.
        d : int
            Direction, x=0, y=1, ...

        Returns
        -------
        Tensor, shape (nvar, *shape)
        """
        h = U[0]
        momentum = U[1:] * (U[1 + d] / h)
        pressure = 0.5 * self.g * h * h
        rows = [momentum[k] + pressure if k == d else momentum[k] for k in range(self.ndim)]
        return torch.stack([U[1 + d], *rows])

    def max_wave_speed(self, U: Tensor, d: int) -> Tensor:
        """Flow speed plus gravity-wave celerity along ``d``: ``|u_d| + sqrt(g h)``.

        Parameters
        ----------
        U : Tensor, shape (nvar, *shape)
            Conservative state.
        d : int
            Direction, x=0, y=1, ...

        Returns
        -------
        Tensor, shape (*shape)
        """
        h = U[0]
        return (U[1 + d] / h).abs() + torch.sqrt(self.g * h)

    def reflection_signs(self, d: int) -> tuple[float, ...]:
        """``-1.0`` for the velocity normal to ``d``, ``1.0`` for ``eta`` and the rest."""
        return tuple(-1.0 if i == 1 + d else 1.0 for i in range(self.nvar))

    def source(
        self,
        d: int,
        U_lower: Tensor,
        U_upper: Tensor,
        static_lower: Mapping[str, Tensor],
        static_upper: Mapping[str, Tensor],
        dx: Tensor,
    ) -> Tensor:
        """Well-balanced bottom-slope source along ``d``.

        The momentum along ``d`` gets ``-g (h_lower + h_upper) / 2 (b_upper - b_lower) / dx``.
        The depths are those just inside the cell's faces. At rest this cancels the
        pressure flux difference ``g (h_upper^2 - h_lower^2) / 2 / dx`` exactly, because
        ``h_upper - h_lower = -(b_upper - b_lower)`` when ``eta`` is flat.

        Parameters
        ----------
        d : int
            Direction, x=0, y=1, ...
        U_lower, U_upper : Tensor, shape (nvar, *spatial)
            Conservative states just inside each cell's lower and upper faces.
        static_lower, static_upper : Mapping[str, Tensor], each of shape (1, *spatial)
            Hold the bottom elevation ``"b"`` at those faces.
        dx : Tensor
            Cell width along ``d``, broadcastable against ``(*spatial)``.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
            Zero except in the momentum along ``d``.
        """
        depth = 0.5 * (U_lower[:1] + U_upper[:1])
        slope = (static_upper["b"] - static_lower["b"]) / dx
        zeros = torch.zeros_like(U_lower)
        return torch.cat([zeros[: 1 + d], -self.g * depth * slope, zeros[2 + d :]])
