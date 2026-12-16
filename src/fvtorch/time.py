"""Time integrators: advance the state of a semi-discrete system by one step."""

import abc
from dataclasses import dataclass

from torch import Tensor

from fvtorch.rhs import RHS


class TimeIntegrator(abc.ABC):
    """Explicit one-step method for ``dU/dt = rhs(U)``.

    An integrator is stateless static configuration. It receives the right-hand side
    on each call and evaluates it once per stage. It is the only code that advances
    time; the caller carries the state and the time between steps. The right-hand side
    is autonomous, so stage times are never formed.
    """

    @property
    @abc.abstractmethod
    def ssp_coefficient(self) -> float:
        """Largest stable step as a multiple of the forward-Euler step of the RHS."""

    @abc.abstractmethod
    def step(self, rhs: RHS, U: Tensor, t: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
        """State and time after one step of size ``dt``.

        Parameters
        ----------
        rhs : RHS
            Time derivative of the state.
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.
        t : Tensor
            0-dim, current time, on the device of ``U``.
        dt : Tensor
            0-dim, step size, on the device of ``U``.

        Returns
        -------
        U_new : Tensor, shape (nvar, *spatial)
        t_new : Tensor
            0-dim, ``t + dt``.
        """


@dataclass(frozen=True)
class SSPRK2(TimeIntegrator):
    """Two-stage second-order strong-stability-preserving Runge-Kutta (Heun) method.

    Written in Shu-Osher form: each stage is a forward-Euler step and the result is a
    convex combination of them. Any property forward Euler keeps under the RHS's
    ``max_dt``, such as positive depth, is therefore kept under the same step; the SSP
    coefficient is 1.
    """

    @property
    def ssp_coefficient(self) -> float:
        """One: the forward-Euler step."""
        return 1.0

    def step(self, rhs: RHS, U: Tensor, t: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
        """State and time after one SSPRK2 step of size ``dt``.

        Parameters
        ----------
        rhs : RHS
            Time derivative of the state.
        U : Tensor, shape (nvar, *spatial)
            Conservative state on the block's interior cells.
        t : Tensor
            0-dim, current time, on the device of ``U``.
        dt : Tensor
            0-dim, step size, on the device of ``U``.

        Returns
        -------
        U_new : Tensor, shape (nvar, *spatial)
        t_new : Tensor
            0-dim, ``t + dt``.
        """
        U1 = U + dt * rhs(U)
        U_new = 0.5 * U + 0.5 * (U1 + dt * rhs(U1))
        return U_new, t + dt
