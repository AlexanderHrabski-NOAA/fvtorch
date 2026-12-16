import torch
from torch.testing import assert_close

from fvtorch.boundary import Boundaries, Reflective
from fvtorch.decomposition import SerialDecomposition
from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL
from fvtorch.rhs import RHS, FiniteVolume
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.systems.shallow_water import ShallowWater
from fvtorch.time import SSPRK2

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))
RUNTIME_64 = Runtime(rank=0, world_size=1, device=torch.device("cpu"), dtype=torch.float64)


class _Square(RHS):
    def __call__(self, U):
        return U**2

    def max_dt(self, U):
        raise NotImplementedError


class _Decay(RHS):
    def __call__(self, U):
        return -U

    def max_dt(self, U):
        raise NotImplementedError


class _Recording(RHS):
    def __init__(self):
        self.inputs = []

    def __call__(self, U):
        self.inputs.append(U)
        return torch.zeros_like(U)

    def max_dt(self, U):
        raise NotImplementedError


def _fv(mesh, system, runtime=RUNTIME):
    boundaries = Boundaries.uniform(Reflective(), mesh)
    decomposition = SerialDecomposition(mesh)
    return FiniteVolume.create(system, MUSCL(), Rusanov(), boundaries, decomposition, runtime)


def test_ssprk2_step_matches_the_hand_computed_heun_update():
    U, t, dt = torch.tensor([1.0]), torch.tensor(0.0), torch.tensor(0.5)
    # Stage one: 1 + 0.5 * 1 = 1.5. Result: 0.5 * 1 + 0.5 * (1.5 + 0.5 * 2.25).
    U_new, _ = SSPRK2().step(_Square(), U, t, dt)
    assert_close(U_new, torch.tensor([1.8125]))


def test_ssprk2_is_second_order_on_linear_decay():
    U, t, dt = torch.tensor([1.0]), torch.tensor(0.0), torch.tensor(0.5)
    U_new, _ = SSPRK2().step(_Decay(), U, t, dt)
    assert_close(U_new, torch.tensor([0.625]))  # 1 - dt + dt**2 / 2


def test_ssprk2_calls_the_rhs_once_per_stage():
    rhs = _Recording()
    SSPRK2().step(rhs, torch.ones(2, 3), torch.tensor(0.0), torch.tensor(0.1))
    assert len(rhs.inputs) == 2


def test_a_step_advances_time_by_dt():
    U, t, dt = torch.ones(1, 3), torch.tensor(1.0), torch.tensor(0.25)
    _, t_new = SSPRK2().step(_Decay(), U, t, dt)
    assert_close(t_new, torch.tensor(1.25))


def test_a_step_keeps_the_state_dtype():
    U = torch.ones(2, 3, dtype=torch.float64)
    t, dt = torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)
    U_new, t_new = SSPRK2().step(_Square(), U, t, dt)
    assert (U_new.dtype, t_new.dtype) == (torch.float64, torch.float64)


def test_a_step_is_differentiable_in_the_state_and_the_time_step():
    U = torch.tensor([1.0], requires_grad=True)
    dt = torch.tensor(0.5, requires_grad=True)
    U_new, _ = SSPRK2().step(_Square(), U, torch.tensor(0.0), dt)
    U_new.sum().backward()
    assert_close((U.grad, dt.grad), (torch.tensor([3.0]), torch.tensor(2.375)))


def test_a_finite_volume_step_on_a_periodic_domain_conserves_every_variable():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, True))
    rhs = _fv(mesh, ShallowWater(2))
    noise = torch.rand(3, 4, 5, generator=torch.Generator().manual_seed(0)) - 0.5
    U = torch.cat([1.0 + noise[:1], noise[1:]])  # depth in [0.5, 1.5]
    U_new, _ = SSPRK2().step(rhs, U, torch.tensor(0.0), rhs.max_dt(U))
    assert_close(U_new.sum(dim=(1, 2)), U.sum(dim=(1, 2)))


def test_a_finite_volume_step_keeps_a_lake_at_rest():
    mesh = CartesianMesh.whole((6, 5), (1.0, 1.0), (0.0, 0.0), (False, False))
    system = ShallowWater(2, bottom=lambda x, y: 0.5 * torch.exp(-((x - 3) ** 2) - (y - 2) ** 2))
    rhs = _fv(mesh, system, runtime=RUNTIME_64)
    b = rhs.static.cells["b"]
    U = torch.cat([2.0 - b, torch.zeros(2, 5, 6, dtype=torch.float64)])  # eta = 2, u = 0
    U_new, _ = SSPRK2().step(rhs, U, torch.tensor(0.0, dtype=torch.float64), rhs.max_dt(U))
    assert_close(U_new, U)
