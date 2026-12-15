"""Physical systems: the conservation laws the solver integrates."""

import abc
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from fvtorch.mesh import Mesh
from fvtorch.runtime import Runtime


@dataclass(frozen=True)
class StaticFields:
    """Fields that the system needs and that do not change in time, such as bathymetry.

    Each field is known on the block's own cells and faces only. A field has a leading
    axis of length 1, so it broadcasts against a state ``U[nvar, *shape]``.

    Parameters
    ----------
    cells : dict of str to Tensor, each of shape (1, *spatial)
        Fields at the cell centers.
    faces : tuple of dict of str to Tensor
        ``faces[d]`` holds the fields at the faces normal to direction ``d``, which
        number ``n + 1`` along ``d``.
    """

    cells: dict[str, Tensor]
    faces: tuple[dict[str, Tensor], ...]


class System(abc.ABC):
    """Hyperbolic conservation law ``dU/dt + sum_d dF_d(U)/dx_d = S``.

    A system defines the conservative and primitive variables, the physical flux and
    its fastest wave speed in each direction, and an optional source term. It is
    stateless static configuration. Its tensor methods are pure functions of a state
    ``U`` of shape ``(nvar, *shape)``, where ``*shape`` is any trailing shape, so the
    same call works on cells and on faces. They index only the variable axis.

    Attributes
    ----------
    ndim : int
        Number of spatial dimensions.
    """

    ndim: int

    @property
    @abc.abstractmethod
    def nvar(self) -> int:
        """Number of variables, the length of the state's first axis."""

    @abc.abstractmethod
    def to_primitive(self, U: Tensor, static: Mapping[str, Tensor]) -> Tensor:
        """Primitive variables from conservative ones.

        Parameters
        ----------
        U : Tensor, shape (nvar, *shape)
            Conservative state.
        static : Mapping[str, Tensor], each of shape (1, *shape)
            Static fields at the same points as ``U``.

        Returns
        -------
        Tensor, shape (nvar, *shape)
        """

    @abc.abstractmethod
    def to_conservative(self, W: Tensor, static: Mapping[str, Tensor]) -> Tensor:
        """Conservative variables from primitive ones.

        Parameters
        ----------
        W : Tensor, shape (nvar, *shape)
            Primitive state.
        static : Mapping[str, Tensor], each of shape (1, *shape)
            Static fields at the same points as ``W``.

        Returns
        -------
        Tensor, shape (nvar, *shape)
        """

    @abc.abstractmethod
    def flux(self, U: Tensor, d: int) -> Tensor:
        """Physical flux along direction ``d``.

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

    @abc.abstractmethod
    def max_wave_speed(self, U: Tensor, d: int) -> Tensor:
        """Largest absolute eigenvalue of the flux Jacobian along ``d``.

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

    @abc.abstractmethod
    def reflection_signs(self, d: int) -> tuple[float, ...]:
        """Factor per primitive variable that mirrors a state across a wall normal to
        ``d``: ``-1.0`` for the normal velocity, ``1.0`` otherwise."""

    def static_fields(self, mesh: Mesh, runtime: Runtime) -> StaticFields:
        """Static fields on the cells and faces of ``mesh``; none by default.

        Parameters
        ----------
        mesh : Mesh
            The block the fields cover.
        runtime : Runtime
            Source of the fields' device and dtype.

        Returns
        -------
        StaticFields
        """
        return StaticFields({}, tuple({} for _ in range(self.ndim)))

    def source(
        self,
        d: int,
        U_lower: Tensor,
        U_upper: Tensor,
        static_lower: Mapping[str, Tensor],
        static_upper: Mapping[str, Tensor],
        dx: Tensor,
    ) -> Tensor:
        """Cell-averaged source contributed by direction ``d``; zero by default.

        The source is built from the reconstructed states just inside each cell's
        lower and upper faces along ``d``, so it can balance the flux difference.

        Parameters
        ----------
        d : int
            Direction, x=0, y=1, ...
        U_lower, U_upper : Tensor, shape (nvar, *spatial)
            Conservative states just inside each cell's lower and upper faces.
        static_lower, static_upper : Mapping[str, Tensor], each of shape (1, *spatial)
            Static fields at those faces.
        dx : Tensor
            Cell width along ``d``, broadcastable against ``(*spatial)``.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """
        return torch.zeros_like(U_lower)
