import pytest
import torch
import torch.multiprocessing as mp
from torch.testing import assert_close

from conftest import join_process_group
from fvtorch.boundary import Boundaries, Reflective
from fvtorch.decomposition import CartesianDecomposition, SerialDecomposition
from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL, PiecewiseConstant
from fvtorch.rhs import FiniteVolume
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.systems.shallow_water import ShallowWater

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))
RUNTIME_64 = Runtime(rank=0, world_size=1, device=torch.device("cpu"), dtype=torch.float64)
SECOND_ORDER = MUSCL()


def _fv(mesh, system, reconstruction=SECOND_ORDER, cfl=0.4, runtime=RUNTIME):
    boundaries = Boundaries.uniform(Reflective(), mesh)
    decomposition = SerialDecomposition(mesh)
    return FiniteVolume.create(
        system, reconstruction, Rusanov(), boundaries, decomposition, runtime, cfl
    )


def _random_wet_state(nvar, *shape):
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(nvar, *shape, generator=generator) - 0.5
    return torch.cat([1.0 + U[:1], U[1:]])  # depth in [0.5, 1.5]


def test_piecewise_constant_tendency_matches_hand_computed_rusanov_fluxes():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (True,))
    fv = _fv(mesh, ShallowWater(1, g=1.0), PiecewiseConstant())
    U = torch.tensor([[1.0, 4.0, 1.0], [0.0, 0.0, 0.0]])
    # Face fluxes from left to right: (0, 0.5), (-3, 4.25), (3, 4.25), (0, 0.5).
    assert_close(fv(U), torch.tensor([[3.0, -6.0, 3.0], [-3.75, 0.0, 3.75]]))


def test_slope_source_uses_the_depths_inside_each_cell():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    fv = _fv(mesh, ShallowWater(1, g=1.0, bottom=lambda x: -x), PiecewiseConstant())
    U = torch.tensor([[3.5, 1.5], [0.0, 0.0]])  # eta = (3, 0) over b = (-0.5, -1.5)
    # Face depths: 3 | 4, 1 | 2. Fluxes (0, 4.5), (3, 4.25), (0, 2); sources 3.5, 1.5.
    assert_close(fv(U), torch.tensor([[-3.0, 3.0], [3.75, 3.75]]))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_uniform_state_has_zero_tendency(ndim):
    shape = (3, 4, 5)[:ndim]
    mesh = CartesianMesh.whole(shape, (1.0,) * ndim, (0.0,) * ndim, (True,) * ndim)
    cells = tuple(reversed(shape))
    U = torch.cat([torch.full((1, *cells), 2.0), torch.full((ndim, *cells), 0.5)])
    assert_close(_fv(mesh, ShallowWater(ndim))(U), torch.zeros(ndim + 1, *cells))


def test_lake_at_rest_over_a_bump_stays_at_rest():
    mesh = CartesianMesh.whole((6, 5), (1.0, 1.0), (0.0, 0.0), (False, False))
    system = ShallowWater(2, bottom=lambda x, y: 0.5 * torch.exp(-((x - 3) ** 2) - (y - 2) ** 2))
    fv = _fv(mesh, system, runtime=RUNTIME_64)
    b = fv.static.cells["b"]
    U = torch.cat([2.0 - b, torch.zeros(2, 5, 6, dtype=torch.float64)])  # eta = 2, u = 0
    assert_close(fv(U), torch.zeros(3, 5, 6, dtype=torch.float64))


def test_periodic_tendency_conserves_every_variable():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, True))
    U = _random_wet_state(3, 4, 5)
    assert_close(_fv(mesh, ShallowWater(2))(U).sum(dim=(1, 2)), torch.zeros(3))


def test_reflective_walls_conserve_mass():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (False, False))
    U = _random_wet_state(3, 4, 5)
    assert_close(_fv(mesh, ShallowWater(2))(U)[0].sum(), torch.tensor(0.0))


def test_a_y_profile_gives_the_transposed_x_tendency():
    mesh = CartesianMesh.whole((4, 4), (1.0, 1.0), (0.0, 0.0), (False, False))
    fv = _fv(mesh, ShallowWater(2))
    rows = torch.ones(4, 1)
    h, hu = torch.tensor([1.0, 2.0, 3.0, 1.5]), torch.tensor([0.5, -1.0, 0.2, 0.0])
    U_x = torch.stack([rows * h, rows * hu, torch.zeros(4, 4)])  # varies along x only
    # Swapping x and y transposes the spatial axes and swaps the two momenta.
    U_y = U_x.transpose(1, 2)[[0, 2, 1]]
    assert_close(fv(U_y), fv(U_x).transpose(1, 2)[[0, 2, 1]])


def test_max_dt_in_1d_is_cfl_over_wave_speed_per_width():
    mesh = CartesianMesh.whole((2,), (0.5,), (0.0,), (False,))
    fv = _fv(mesh, ShallowWater(1, g=1.0), cfl=0.5)
    U = torch.tensor([[1.0, 1.0], [1.0, 0.0]])  # wave speeds 2 and 1
    assert_close(fv.max_dt(U), torch.tensor(0.125))


def test_max_dt_sums_the_rates_of_every_direction():
    mesh = CartesianMesh.whole((2, 2), (0.5, 1.0), (0.0, 0.0), (False, False))
    fv = _fv(mesh, ShallowWater(2, g=1.0), cfl=0.6)
    U = torch.cat([torch.ones(1, 2, 2), torch.zeros(2, 2, 2)])  # celerity 1, at rest
    assert_close(fv.max_dt(U), torch.tensor(0.2))


def test_tendency_keeps_the_runtime_dtype():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
    fv = _fv(mesh, ShallowWater(1), runtime=RUNTIME_64)
    U = torch.tensor([[1.0, 2.0, 1.5], [0.1, 0.0, -0.2]], dtype=torch.float64)
    assert fv(U).dtype == torch.float64


def test_gradient_flows_through_the_tendency():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, False))
    U = _random_wet_state(3, 4, 5).requires_grad_()
    (_fv(mesh, ShallowWater(2))(U) * torch.linspace(-1.0, 1.0, 5)).sum().backward()
    assert torch.isfinite(U.grad).all()
    assert U.grad.abs().sum() > 0


def test_the_core_compiles_without_graph_breaks():
    # Periodic along x and walled along y, so both halos and boundary ghosts are traced.
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, False))
    fv = _fv(mesh, ShallowWater(2))
    W = fv.system.to_primitive(_random_wet_state(3, 4, 5), fv.static.cells)
    halos = fv.decomposition.halos(W, fv.reconstruction.ng)
    compiled = torch.compile(fv.tendency, fullgraph=True)
    assert_close(compiled(W, halos, fv.static, fv.dx), fv.tendency(W, halos, fv.static, fv.dx))


def test_a_compiled_right_hand_side_matches_the_eager_one():
    mesh = CartesianMesh.whole((5, 4), (0.5, 1.0), (0.0, 0.0), (True, False))
    U = _random_wet_state(3, 4, 5)
    boundaries = Boundaries.uniform(Reflective(), mesh)
    args = (ShallowWater(2), SECOND_ORDER, Rusanov(), boundaries, SerialDecomposition(mesh))
    eager = FiniteVolume.create(*args, RUNTIME)
    compiled = FiniteVolume.create(*args, RUNTIME, compiled=True)
    assert_close(compiled(U), eager(U))


def _compare_with_serial(rank, port):
    runtime = join_process_group(rank, port, world_size=2)
    domain = CartesianMesh.whole((8,), (1.0,), (0.0,), (True,))
    system, boundaries = ShallowWater(1), Boundaries.uniform(Reflective(), domain)
    U = torch.tensor(
        [[1.0, 2.0, 1.5, 3.0, 1.0, 2.5, 2.0, 1.0], [0.1, -0.3, 0.0, 0.4, 0.2, -0.1, 0.0, 0.3]]
    )
    serial = FiniteVolume.create(
        system, MUSCL(), Rusanov(), boundaries, SerialDecomposition(domain), runtime
    )
    decomposition = CartesianDecomposition.create(runtime, domain)
    split = FiniteVolume.create(system, MUSCL(), Rusanov(), boundaries, decomposition, runtime)
    block = U[:, 4 * rank : 4 * rank + 4]  # two blocks of four cells
    assert_close(split(block), serial(U)[:, 4 * rank : 4 * rank + 4])
    assert_close(split.max_dt(block), serial.max_dt(U))
    runtime.close()


def test_two_ranks_give_the_serial_tendency_and_time_step(free_port):
    mp.spawn(_compare_with_serial, args=(free_port,), nprocs=2)
