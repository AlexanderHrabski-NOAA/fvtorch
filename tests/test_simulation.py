import pytest
import torch
import torch.multiprocessing as mp
from torch.testing import assert_close

from conftest import join_process_group
from fvtorch.boundary import Boundaries, Reflective
from fvtorch.decomposition import SerialDecomposition
from fvtorch.initial import DamBreak, LakeAtRest
from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL
from fvtorch.rhs import FiniteVolume
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.simulation import Simulation
from fvtorch.systems.shallow_water import ShallowWater
from fvtorch.time import SSPRK2

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))
RUNTIME_64 = Runtime(rank=0, world_size=1, device=torch.device("cpu"), dtype=torch.float64)


def _create(mesh, system, initial, runtime=RUNTIME, cfl=0.4):
    boundaries = Boundaries.uniform(Reflective(), mesh)
    return Simulation.create(
        runtime, mesh, system, MUSCL(), Rusanov(), boundaries, SSPRK2(), initial, cfl
    )


def _fv(mesh, system, cfl=0.4):
    boundaries = Boundaries.uniform(Reflective(), mesh)
    decomposition = SerialDecomposition(mesh)
    return FiniteVolume.create(system, MUSCL(), Rusanov(), boundaries, decomposition, RUNTIME, cfl)


def test_create_starts_from_the_initial_condition_at_time_zero():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    simulation = _create(mesh, ShallowWater(1, bottom=lambda x: x), LakeAtRest(3.0))
    # The bottom is 0.5 and 1.5 at the cell centers.
    assert_close(
        (simulation.U, simulation.t), (torch.tensor([[2.5, 1.5], [0.0, 0.0]]), torch.tensor(0.0))
    )


def test_a_step_advances_time_by_the_ssp_scaled_cfl_step():
    mesh = CartesianMesh.whole((2,), (0.5,), (0.0,), (False,))
    rhs = _fv(mesh, ShallowWater(1, g=1.0), cfl=0.5)
    U = torch.tensor([[1.0, 1.0], [1.0, 0.0]])  # wave speeds 2 and 1
    simulation = Simulation(rhs, SSPRK2(), U, torch.tensor(1.0))
    simulation.step()
    assert_close(simulation.t, torch.tensor(1.125))


def test_advance_stops_exactly_at_the_end_time():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (True,))
    simulation = _create(mesh, ShallowWater(1, g=1.0), LakeAtRest(1.0), cfl=0.5)
    simulation.advance(1.25)
    assert_close(simulation.t, torch.tensor(1.25))


def test_advance_returns_the_number_of_steps_taken():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (True,))
    # Celerity 1 at rest, so every full step is 0.5: steps of 0.5, 0.5 and 0.25.
    simulation = _create(mesh, ShallowWater(1, g=1.0), LakeAtRest(1.0), cfl=0.5)
    assert simulation.advance(1.25) == 3


def test_advance_past_the_end_time_takes_no_step():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (True,))
    simulation = _create(mesh, ShallowWater(1, g=1.0), LakeAtRest(1.0), cfl=0.5)
    simulation.advance(1.25)
    assert simulation.advance(1.0) == 0


def test_a_lake_at_rest_stays_at_rest_through_a_run():
    mesh = CartesianMesh.whole((6, 5), (1.0, 1.0), (0.0, 0.0), (False, False))
    system = ShallowWater(2, bottom=lambda x, y: 0.5 * torch.exp(-((x - 3) ** 2) - (y - 2) ** 2))
    simulation = _create(mesh, system, LakeAtRest(2.0), runtime=RUNTIME_64)
    U0 = simulation.U
    simulation.advance(0.5)
    assert_close(simulation.U, U0)


def test_a_periodic_dam_break_conserves_every_variable():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, True))
    simulation = _create(mesh, ShallowWater(2), DamBreak(0, 1.25, (2.0, 1.0)))
    totals = simulation.U.sum(dim=(1, 2))
    simulation.advance(0.5)
    assert_close(simulation.U.sum(dim=(1, 2)), totals)


def test_the_state_and_time_keep_the_runtime_dtype():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
    simulation = _create(mesh, ShallowWater(1), DamBreak(0, 1.5, (2.0, 1.0)), runtime=RUNTIME_64)
    simulation.step()
    assert (simulation.U.dtype, simulation.t.dtype) == (torch.float64, torch.float64)


def test_gradient_flows_through_several_steps():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, False))
    noise = torch.rand(3, 4, 5, generator=torch.Generator().manual_seed(0)) - 0.5
    U0 = torch.cat([1.0 + noise[:1], noise[1:]]).requires_grad_()  # depth in [0.5, 1.5]
    simulation = Simulation(_fv(mesh, ShallowWater(2)), SSPRK2(), U0, torch.tensor(0.0))
    simulation.advance(0.3)
    (simulation.U * torch.linspace(-1.0, 1.0, 5)).sum().backward()
    assert torch.isfinite(U0.grad).all()
    assert U0.grad.abs().sum() > 0


def test_a_time_that_is_not_a_scalar_is_rejected():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError, match="0-dim"):
        Simulation(_fv(mesh, ShallowWater(1)), SSPRK2(), torch.ones(2, 3), torch.zeros(1))


def test_a_time_of_another_dtype_than_the_state_is_rejected():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
    t = torch.tensor(0.0, dtype=torch.float64)
    with pytest.raises(ValueError, match="float64"):
        Simulation(_fv(mesh, ShallowWater(1)), SSPRK2(), torch.ones(2, 3), t)


def _compare_with_serial(rank, port):
    runtime = join_process_group(rank, port, world_size=2)
    domain = CartesianMesh.whole((8,), (1.0,), (0.0,), (False,))
    system, initial = ShallowWater(1), DamBreak(0, 3.0, (2.0, 1.0))
    serial = _create(domain, system, initial, runtime=RUNTIME)
    split = _create(domain, system, initial, runtime=runtime)
    steps = (serial.advance(0.5), split.advance(0.5))
    assert steps[0] == steps[1]
    assert_close(split.U, serial.U[:, 4 * rank : 4 * rank + 4])  # two blocks of four cells
    runtime.close()


def test_two_ranks_reproduce_the_serial_run(free_port):
    mp.spawn(_compare_with_serial, args=(free_port,), nprocs=2)
