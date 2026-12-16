import pytest
import torch
from torch.testing import assert_close

from fvtorch.boundary import Boundaries, Reflective
from fvtorch.decomposition import SerialDecomposition
from fvtorch.initial import DamBreak, LakeAtRest, RadialDamBreak
from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL
from fvtorch.rhs import FiniteVolume
from fvtorch.riemann import Rusanov
from fvtorch.runtime import Runtime
from fvtorch.systems.shallow_water import ShallowWater

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))
RUNTIME_64 = Runtime(rank=0, world_size=1, device=torch.device("cpu"), dtype=torch.float64)


def test_lake_at_rest_depth_is_surface_minus_the_cell_bottom():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    static = {"b": torch.tensor([[0.5, 1.5]])}
    U = LakeAtRest(3.0)(ShallowWater(1), mesh, static, RUNTIME)
    assert_close(U, torch.tensor([[2.5, 1.5], [0.0, 0.0]]))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_lake_at_rest_has_zero_momentum_in_every_direction(ndim):
    shape = (3, 4, 5)[:ndim]
    mesh = CartesianMesh.whole(shape, (1.0,) * ndim, (0.0,) * ndim, (False,) * ndim)
    cells = tuple(reversed(shape))
    U = LakeAtRest(1.0)(ShallowWater(ndim), mesh, {"b": torch.zeros(1, *cells)}, RUNTIME)
    assert_close(U[1:], torch.zeros(ndim, *cells))


def test_dam_break_splits_the_surface_at_the_dam():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    static = {"b": torch.zeros(1, 4)}
    U = DamBreak(0, 2.0, (2.0, 1.0))(ShallowWater(1), mesh, static, RUNTIME)
    assert_close(U, torch.tensor([[2.0, 2.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))


def test_a_dam_normal_to_y_changes_the_surface_between_rows():
    mesh = CartesianMesh.whole((2, 3), (1.0, 1.0), (0.0, 0.0), (False, False))
    static = {"b": torch.zeros(1, 3, 2)}
    U = DamBreak(1, 1.0, (2.0, 1.0))(ShallowWater(2), mesh, static, RUNTIME)
    assert_close(U[0], torch.tensor([[2.0, 2.0], [1.0, 1.0], [1.0, 1.0]]))  # rows are y


def test_dam_break_on_a_block_uses_global_coordinates():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,)).block((2,), (2,))
    static = {"b": torch.zeros(1, 2)}
    U = DamBreak(0, 2.0, (2.0, 1.0))(ShallowWater(1), mesh, static, RUNTIME)
    assert_close(U[0], torch.tensor([1.0, 1.0]))


def test_radial_dam_break_raises_the_water_inside_the_radius():
    mesh = CartesianMesh.whole((3, 3), (1.0, 1.0), (0.0, 0.0), (False, False))
    static = {"b": torch.zeros(1, 3, 3)}
    U = RadialDamBreak((1.5, 1.5), 0.6, 2.0, 1.0)(ShallowWater(2), mesh, static, RUNTIME)
    expected = torch.tensor([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 1.0]])
    assert_close(U[0], expected)


def test_the_initial_state_keeps_the_runtime_dtype():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    static = {"b": torch.zeros(1, 4, dtype=torch.float64)}
    U = DamBreak(0, 2.0, (2.0, 1.0))(ShallowWater(1), mesh, static, RUNTIME_64)
    assert U.dtype == torch.float64


def test_gradient_flows_from_the_depth_to_the_bottom():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    b = torch.tensor([[0.5, 1.5]], requires_grad=True)
    LakeAtRest(3.0)(ShallowWater(1), mesh, {"b": b}, RUNTIME)[0].sum().backward()
    assert_close(b.grad, torch.tensor([[-1.0, -1.0]]))


def test_a_lake_at_rest_over_a_bump_has_zero_tendency():
    mesh = CartesianMesh.whole((6, 5), (1.0, 1.0), (0.0, 0.0), (False, False))
    system = ShallowWater(2, bottom=lambda x, y: 0.5 * torch.exp(-((x - 3) ** 2) - (y - 2) ** 2))
    boundaries, decomposition = Boundaries.uniform(Reflective(), mesh), SerialDecomposition(mesh)
    fv = FiniteVolume.create(system, MUSCL(), Rusanov(), boundaries, decomposition, RUNTIME_64)
    U = LakeAtRest(2.0)(system, mesh, fv.static.cells, RUNTIME_64)
    assert_close(fv(U), torch.zeros(3, 5, 6, dtype=torch.float64))


def test_a_dam_along_a_missing_direction_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        DamBreak(1, 2.0, (2.0, 1.0))(ShallowWater(1), mesh, {"b": torch.zeros(1, 4)}, RUNTIME)


def test_a_center_of_another_dimension_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    dam = RadialDamBreak((2.0, 2.0), 1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        dam(ShallowWater(1), mesh, {"b": torch.zeros(1, 4)}, RUNTIME)


def test_a_system_of_another_dimension_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        LakeAtRest(1.0)(ShallowWater(2), mesh, {"b": torch.zeros(1, 4)}, RUNTIME)
