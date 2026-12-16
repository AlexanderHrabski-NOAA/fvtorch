"""Simulation: assembly of the components and the time loop.

`Simulation` is the one stateful object of the solver. It owns the current state and
time and replaces them with new tensors on every step; every other component is
stateless static configuration.
"""

from typing import Self

import torch
from torch import Tensor

from fvtorch.boundary import Boundaries
from fvtorch.decomposition import CartesianDecomposition, Decomposition, SerialDecomposition
from fvtorch.initial import InitialCondition
from fvtorch.mesh import Mesh
from fvtorch.reconstruction import Reconstruction
from fvtorch.rhs import RHS, FiniteVolume
from fvtorch.riemann import RiemannSolver
from fvtorch.runtime import Runtime
from fvtorch.systems import System
from fvtorch.time import TimeIntegrator


class Simulation:
    """Owner of the state of one rank's block, advanced in time by an integrator.

    The state and time are read-only properties. Steps replace them with new tensors and
    never write into them, so a tensor read from `U` or `t` stays valid. Under several
    ranks every rank runs the same sequence of steps, since the time step is reduced over
    all ranks and ``t`` is therefore identical everywhere.

    Parameters
    ----------
    rhs : RHS
        Time derivative of the state on this rank's block.
    integrator : TimeIntegrator
        One-step method that advances the state.
    U : Tensor, shape (nvar, *spatial)
        Initial conservative state on the block's interior cells.
    t : Tensor
        0-dim initial time, with the dtype and device of ``U``.
    """

    __slots__ = ("_U", "_t", "integrator", "rhs")

    def __init__(self, rhs: RHS, integrator: TimeIntegrator, U: Tensor, t: Tensor) -> None:
        if t.ndim != 0:
            raise ValueError(f"the time must be a 0-dim tensor, not of shape {tuple(t.shape)}")
        if (t.dtype, t.device) != (U.dtype, U.device):
            raise ValueError(f"time on {t.device} as {t.dtype}, state on {U.device} as {U.dtype}")
        self.rhs = rhs
        self.integrator = integrator
        self._U = U
        self._t = t

    @classmethod
    def create(
        cls,
        runtime: Runtime,
        domain: Mesh,
        system: System,
        reconstruction: Reconstruction,
        riemann: RiemannSolver,
        boundaries: Boundaries,
        integrator: TimeIntegrator,
        initial: InitialCondition,
        cfl: float = 0.4,
        t0: float = 0.0,
        compiled: bool = False,
    ) -> Self:
        """Finite-volume simulation of ``domain`` over the ranks of ``runtime``.

        A single rank covers the whole domain with `SerialDecomposition`; several ranks
        split it with `CartesianDecomposition`. The initial state is evaluated on this
        rank's block with the static fields the right-hand side uses.

        Parameters
        ----------
        runtime : Runtime
            This process, and the device and dtype of every tensor.
        domain : Mesh
            The whole domain.
        system, reconstruction, riemann, boundaries
            The components of `fvtorch.rhs.FiniteVolume`.
        integrator : TimeIntegrator
            One-step method that advances the state.
        initial : InitialCondition
            State at ``t0``.
        cfl : float
            Courant number of the right-hand side's ``max_dt``.
        t0 : float
            Initial time.
        compiled : bool
            Whether the right-hand side compiles its communication-free core.
        """
        decomposition: Decomposition
        if runtime.world_size == 1:
            decomposition = SerialDecomposition(domain)
        else:
            decomposition = CartesianDecomposition.create(runtime, domain)
        rhs = FiniteVolume.create(
            system, reconstruction, riemann, boundaries, decomposition, runtime, cfl, compiled
        )
        U = initial(system, decomposition.mesh, rhs.static.cells, runtime)
        t = torch.tensor(t0, dtype=runtime.dtype, device=runtime.device)
        return cls(rhs, integrator, U, t)

    @property
    def U(self) -> Tensor:
        """Current conservative state, shape ``(nvar, *spatial)``."""
        return self._U

    @property
    def t(self) -> Tensor:
        """Current time, a 0-dim tensor on the device of the state."""
        return self._t

    def time_step(self) -> Tensor:
        """Largest stable step: the integrator's SSP coefficient times the RHS's ``max_dt``.

        Returns
        -------
        Tensor
            0-dim, on the device of the state, the same on every rank.
        """
        return self.integrator.ssp_coefficient * self.rhs.max_dt(self._U)

    def step(self, dt: Tensor | None = None) -> None:
        """Advance the state and time by one step, without host synchronization.

        Parameters
        ----------
        dt : Tensor, optional
            0-dim step size on the device of the state. Defaults to `time_step`.
        """
        if dt is None:
            dt = self.time_step()
        self._U, self._t = self.integrator.step(self.rhs, self._U, self._t, dt)

    def advance(self, t_end: float) -> int:
        """Step until the time reaches ``t_end``, ending on it exactly.

        Each step takes `time_step`, shortened to land on ``t_end``. Testing the time
        against ``t_end`` synchronizes with the host once per step. Every rank holds the
        same time, so all ranks stop after the same step. Nothing happens if the time
        is already at or past ``t_end``.

        Parameters
        ----------
        t_end : float
            Time to stop at.

        Returns
        -------
        int
            Number of steps taken.
        """
        steps = 0
        # The loop test is the only host synchronization of the time loop.
        while self._t < t_end:
            self.step(torch.minimum(self.time_step(), t_end - self._t))
            steps += 1
        return steps
