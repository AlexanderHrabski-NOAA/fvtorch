"""Right-hand sides: the semi-discrete time derivative ``dU/dt`` and its stable time step."""

import abc
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Self

import torch
from torch import Tensor

from fvtorch.boundary import Boundaries
from fvtorch.decomposition import Decomposition, Halos
from fvtorch.mesh import Mesh
from fvtorch.reconstruction import Reconstruction
from fvtorch.riemann import RiemannSolver
from fvtorch.runtime import Runtime
from fvtorch.systems import StaticFields, System


class RHS(abc.ABC):
    """Semi-discrete right-hand side ``dU/dt = L(U)`` of a conservation law.

    The integrator calls it once per stage with the state on the block's interior cells
    and nothing else. It is stateless with respect to ``U``.
    """

    @abc.abstractmethod
    def __call__(self, U: Tensor) -> Tensor:
        """Time derivative of the state.

        Parameters
        ----------
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """

    @abc.abstractmethod
    def max_dt(self, U: Tensor) -> Tensor:
        """Largest stable time step for the state, the same on every rank.

        Parameters
        ----------
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.

        Returns
        -------
        Tensor
            0-dim, on the device of ``U``.
        """


@dataclass(frozen=True, eq=False)
class FiniteVolume(RHS):
    """Unsplit dimension-by-dimension finite-volume semi-discretization.

    Each direction contributes the flux difference across every cell and the system's
    source along that direction; the contributions are summed. Per direction, the
    primitive state is padded with ghost cells along that direction only, reconstructed
    to face states, converted back to conservative form with the static fields on the
    faces, and passed to the Riemann solver.

    A call has two parts. The eager part converts to primitives and exchanges halos,
    the only communication. `tendency` then builds the result from tensors alone, with
    every static field and cell width as an explicit argument, so it can be compiled
    with ``torch.compile(fullgraph=True)``.

    The state is assumed wet, as the system requires. Equality is identity, since the
    fields hold tensors.

    Parameters
    ----------
    system : System
        The physics.
    reconstruction : Reconstruction
        Cell values to face states; its ``ng`` sets the halo and ghost width.
    riemann : RiemannSolver
        Face states to numerical fluxes.
    boundaries : Boundaries
        Ghost cells on the physical faces of the block.
    decomposition : Decomposition
        This rank's block, halo exchange and the global reduction for `max_dt`.
    static : StaticFields
        The system's static fields on the block, owned by this object.
    dx : tuple of Tensor
        Cell width per direction, each broadcastable against ``(*spatial)``.
    cfl : float
        Courant number of `max_dt`.
    compiled : bool
        Whether `__call__` runs `tendency` through ``torch.compile``. The first call
        compiles; later calls with the same shapes reuse the result.
    """

    system: System
    reconstruction: Reconstruction
    riemann: RiemannSolver
    boundaries: Boundaries
    decomposition: Decomposition
    static: StaticFields
    dx: tuple[Tensor, ...]
    cfl: float
    compiled: bool = False
    _tendency: Callable[..., Tensor] = field(init=False, repr=False)

    @classmethod
    def create(
        cls,
        system: System,
        reconstruction: Reconstruction,
        riemann: RiemannSolver,
        boundaries: Boundaries,
        decomposition: Decomposition,
        runtime: Runtime,
        cfl: float = 0.4,
        compiled: bool = False,
    ) -> Self:
        """Right-hand side on the block of ``decomposition``, with its static fields.

        Parameters
        ----------
        system, reconstruction, riemann, boundaries, decomposition
            The components, as in the class parameters.
        runtime : Runtime
            Source of the device and dtype of the static fields and cell widths.
        cfl : float
            Courant number of `max_dt`. The default is below the limit 1/2 of MUSCL
            with forward Euler, which SSP Runge-Kutta methods inherit.
        compiled : bool
            Whether to compile `tendency`, as in the class parameters.
        """
        mesh = decomposition.mesh
        boundaries.check(mesh)
        static = system.static_fields(mesh, runtime)
        dx = tuple(mesh.length_scale(d, runtime) for d in range(mesh.ndim))
        return cls(
            system, reconstruction, riemann, boundaries, decomposition, static, dx, cfl, compiled
        )

    def __post_init__(self) -> None:
        if self.cfl <= 0:
            raise ValueError("the Courant number must be positive")
        core = torch.compile(self.tendency, fullgraph=True) if self.compiled else self.tendency
        object.__setattr__(self, "_tendency", core)

    @property
    def mesh(self) -> Mesh:
        """This rank's block."""
        return self.decomposition.mesh

    def __call__(self, U: Tensor) -> Tensor:
        """Time derivative of the state: primitives, halo exchange, then `tendency`.

        Parameters
        ----------
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """
        W = self.system.to_primitive(U, self.static.cells)
        halos = self.decomposition.halos(W, self.reconstruction.ng)
        return self._tendency(W, halos, self.static, self.dx)

    def tendency(
        self, W: Tensor, halos: Halos, static: StaticFields, dx: tuple[Tensor, ...]
    ) -> Tensor:
        """Time derivative from the primitive state and its halos, without communication.

        Ghost cells on physical faces come from the boundary conditions, all others
        from ``halos``. The source along each direction uses the same face states and
        cell width as the flux difference, so a system's well-balanced source cancels
        it exactly.

        Parameters
        ----------
        W : Tensor, shape (nvar, *spatial)
            Primitive state on the block's interior cells.
        halos : Halos
            Halos of ``W`` from `fvtorch.decomposition.Decomposition.halos`, ``ng`` cells
            wide, None on physical faces.
        static : StaticFields
            Static fields on the block's cells and faces.
        dx : tuple of Tensor
            Cell width per direction, each broadcastable against ``(*spatial)``.

        Returns
        -------
        Tensor, shape (nvar, *spatial)
        """
        system, mesh, ng = self.system, self.mesh, self.reconstruction.ng
        dUdt = torch.zeros_like(W)
        for d in range(mesh.ndim):
            low, high = (
                self.boundaries.ghost_cells(W, system, mesh, d, side, ng)
                if mesh.physical(d, side)
                else halos[d][side]
                for side in (0, 1)
            )
            padded = torch.cat([low, W, high], dim=mesh.axis(d))
            W_left, W_right = self.reconstruction.interface_states(padded, mesh, d)
            U_left = system.to_conservative(W_left, static.faces[d])
            U_right = system.to_conservative(W_right, static.faces[d])
            F = self.riemann.flux(system, U_left, U_right, d)
            lower, upper = mesh.lower_faces(d), mesh.upper_faces(d)
            # Inside a cell: the right state of its lower face, the left of its upper face.
            S = system.source(
                d,
                U_right[lower],
                U_left[upper],
                _select(static.faces[d], lower),
                _select(static.faces[d], upper),
                dx[d],
            )
            dUdt = dUdt + S - (F[upper] - F[lower]) / dx[d]
        return dUdt

    def max_dt(self, U: Tensor) -> Tensor:
        """Unsplit CFL time step ``cfl / max(sum_d a_d / dx_d)`` over all ranks.

        ``a_d`` is the system's fastest wave speed along ``d`` in each cell. The result
        stays on the device. It is differentiable except where the maximum ties, where
        autograd returns a subgradient.

        Parameters
        ----------
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.

        Returns
        -------
        Tensor
            0-dim, on the device of ``U``.
        """
        rate = sum(self.system.max_wave_speed(U, d) / self.dx[d] for d in range(self.mesh.ndim))
        return self.cfl / self.decomposition.max(rate)


def _select(fields: Mapping[str, Tensor], index: tuple[slice, ...]) -> dict[str, Tensor]:
    return {name: field[index] for name, field in fields.items()}
