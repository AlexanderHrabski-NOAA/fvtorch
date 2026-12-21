"""Simulation: assembly of the components and the time loop.

`Simulation` is the one stateful object of the solver. It owns the current state, time
and output frame count, and replaces the state and time with new tensors on every step;
every other component is stateless static configuration.
"""

import math
from typing import Self

import torch
from torch import Tensor

from fvtorch.boundary import Boundaries
from fvtorch.decomposition import CartesianDecomposition, Decomposition, SerialDecomposition
from fvtorch.initial import InitialCondition
from fvtorch.mesh import Mesh
from fvtorch.output import Output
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

    With an output, `advance` writes a frame at each of the output's times it reaches,
    starting with the first at or after the initial time. Finding that frame
    synchronizes with the host once, here.

    Parameters
    ----------
    rhs : RHS
        Time derivative of the state on this rank's block.
    integrator : TimeIntegrator
        One-step method that advances the state.
    mesh : Mesh
        This rank's block, which places its frames in the global arrays.
    U : Tensor, shape (nvar, *spatial)
        Initial conservative state on the block's interior cells.
    t : Tensor
        0-dim initial time, with the dtype and device of ``U``.
    output : Output, optional
        Where frames go. None writes nothing.
    """

    __slots__ = ("_U", "_frame", "_t", "integrator", "mesh", "output", "rhs")

    def __init__(
        self,
        rhs: RHS,
        integrator: TimeIntegrator,
        mesh: Mesh,
        U: Tensor,
        t: Tensor,
        output: Output | None = None,
    ) -> None:
        if t.ndim != 0:
            raise ValueError(f"the time must be a 0-dim tensor, not of shape {tuple(t.shape)}")
        if (t.dtype, t.device) != (U.dtype, U.device):
            raise ValueError(f"time on {t.device} as {t.dtype}, state on {U.device} as {U.dtype}")
        self.rhs = rhs
        self.integrator = integrator
        self.mesh = mesh
        self.output = output
        self._U = U
        self._t = t
        self._frame = 0 if output is None else _first_frame(output, t)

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
        output: Output | None = None,
    ) -> Self:
        """Finite-volume simulation of ``domain`` over the ranks of ``runtime``.

        A single rank covers the whole domain with `SerialDecomposition`; several ranks
        split it with `CartesianDecomposition`. The initial state is evaluated on this
        rank's block with the static fields the right-hand side uses.

        With an output, this writes its grid: the cell-center coordinates ``"coords"``,
        of shape ``(ndim, *spatial)`` with x first, and the static fields on the cells.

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
        output : Output, optional
            Where the grid and frames go. None writes nothing.
        """
        decomposition: Decomposition
        if runtime.world_size == 1:
            decomposition = SerialDecomposition(domain)
        else:
            decomposition = CartesianDecomposition.create(runtime, domain)
        rhs = FiniteVolume.create(
            system, reconstruction, riemann, boundaries, decomposition, runtime, cfl, compiled
        )
        mesh = decomposition.mesh
        U = initial(system, mesh, rhs.static.cells, runtime)
        t = torch.tensor(t0, dtype=runtime.dtype, device=runtime.device)
        if output is not None:
            coords = torch.stack(mesh.coords(runtime))
            output.write_grid(mesh, {"coords": coords, **rhs.static.cells})
        return cls(rhs, integrator, mesh, U, t, output)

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

        Each step takes `time_step`, shortened to land on ``t_end`` and on every output
        time up to it, where the frame is written; a frame due at ``t_end`` is written
        too. Testing the time against its target synchronizes with the host once per
        step. Every rank holds the same time, so all ranks stop after the same step and
        write the same frames. Nothing happens if the time is already at or past
        ``t_end``.

        Parameters
        ----------
        t_end : float
            Time to stop at.

        Returns
        -------
        int
            Number of steps taken.
        """
        output, steps = self.output, 0
        while True:
            # Frame times are host floats, so choosing the target needs no synchronization.
            # Rounding to the time's dtype counts a frame at t_end (e.g. 3 * 0.1 = 0.3) as due.
            due = output is not None and self._round(output.time(self._frame)) <= self._round(t_end)
            target = output.time(self._frame) if due else t_end
            # The loop test is the only host synchronization of the time loop.
            while self._t < target:
                self.step(torch.minimum(self.time_step(), target - self._t))
                steps += 1
            if not due:
                return steps
            output.write_frame(self._frame, self.mesh, {"U": self._U, "t": self._t})
            self._frame += 1

    def _round(self, time: float) -> float:
        """``time`` rounded to the dtype of the time, on the host."""
        # A CPU tensor, so reading it back does not synchronize with the device.
        return torch.tensor(time, dtype=self._t.dtype).item()


def _first_frame(output: Output, t: Tensor) -> int:
    """Index of the first frame whose time, rounded to the dtype of ``t``, is at or after it."""
    frame = max(0, math.floor((t.item() - output.start) / output.interval))
    # Comparing against the tensor rounds the frame time to its dtype, as `advance` does.
    while output.time(frame) < t:
        frame += 1
    return frame
