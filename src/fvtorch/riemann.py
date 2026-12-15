"""Riemann solvers: the numerical flux across each face from the states on its sides."""

import abc
from dataclasses import dataclass

import torch
from torch import Tensor

from fvtorch.systems import System


class RiemannSolver(abc.ABC):
    """Numerical flux across faces from the conservative states on either side.

    "Left" is the side lower along direction ``d`` and "right" the side higher along
    ``d``, as in `fvtorch.reconstruction.Reconstruction`. A solver is stateless static
    configuration and receives the system on each call.
    """

    @abc.abstractmethod
    def flux(self, system: System, U_left: Tensor, U_right: Tensor, d: int) -> Tensor:
        """Numerical flux along ``d`` through each face.

        Parameters
        ----------
        system : System
            The physics, which supplies the physical flux and wave speeds.
        U_left, U_right : Tensor, shape (nvar, *faces)
            Conservative states on the left and right of each face.
        d : int
            Direction normal to the faces, x=0, y=1, ...

        Returns
        -------
        Tensor, shape (nvar, *faces)
        """


@dataclass(frozen=True)
class Rusanov(RiemannSolver):
    """Rusanov (local Lax-Friedrichs) flux.

    The flux is the mean of the physical fluxes on both sides minus a dissipation
    ``a (U_right - U_left) / 2``, where ``a`` is the larger of the two sides' fastest
    wave speeds. Equal states give the physical flux with no dissipation, so a lake at
    rest, whose face states agree on both sides, stays at rest. The maximum is not
    differentiable where the two speeds tie, where autograd returns a subgradient.
    """

    def flux(self, system: System, U_left: Tensor, U_right: Tensor, d: int) -> Tensor:
        """Rusanov flux along ``d`` through each face.

        Parameters
        ----------
        system : System
            The physics, which supplies the physical flux and wave speeds.
        U_left, U_right : Tensor, shape (nvar, *faces)
            Conservative states on the left and right of each face.
        d : int
            Direction normal to the faces, x=0, y=1, ...

        Returns
        -------
        Tensor, shape (nvar, *faces)
        """
        speed = torch.maximum(system.max_wave_speed(U_left, d), system.max_wave_speed(U_right, d))
        mean = 0.5 * (system.flux(U_left, d) + system.flux(U_right, d))
        # The speed has no variable axis; add one so it scales every variable's jump.
        return mean - 0.5 * speed[None] * (U_right - U_left)
