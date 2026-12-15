import pytest
import torch
from torch.testing import assert_close

from fvtorch.boundary import Boundaries, Dirichlet, Reflective, ZeroGradient
from fvtorch.mesh import CartesianMesh
from fvtorch.systems.shallow_water import ShallowWater

# Three cells of 1D shallow water in primitive form: eta, then u.
MESH = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
SYSTEM = ShallowWater(1)
W = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_reflective_low_ghosts_mirror_the_interior_and_flip_the_normal_velocity():
    ghosts = Reflective().ghost_cells(W, SYSTEM, MESH, 0, side=0, ng=2)
    assert_close(ghosts, torch.tensor([[2.0, 1.0], [-5.0, -4.0]]))


def test_reflective_high_ghosts_mirror_the_interior_outward():
    ghosts = Reflective().ghost_cells(W, SYSTEM, MESH, 0, side=1, ng=2)
    assert_close(ghosts, torch.tensor([[3.0, 2.0], [-6.0, -5.0]]))


def test_reflective_along_y_flips_only_the_y_velocity():
    mesh = CartesianMesh.whole((2, 2), (1.0, 1.0), (0.0, 0.0), (False, False))
    W_2d = torch.arange(1.0, 13.0).reshape(3, 2, 2)  # (eta, u, v) on (ny, nx)
    ghosts = Reflective().ghost_cells(W_2d, ShallowWater(2), mesh, 1, side=0, ng=1)
    assert_close(ghosts, torch.tensor([[[1.0, 2.0]], [[5.0, 6.0]], [[-9.0, -10.0]]]))


def test_zero_gradient_ghosts_repeat_the_edge_cell():
    ghosts = ZeroGradient().ghost_cells(W, SYSTEM, MESH, 0, side=1, ng=2)
    assert_close(ghosts, torch.tensor([[3.0, 3.0], [6.0, 6.0]]))


def test_dirichlet_ghosts_hold_the_prescribed_state():
    ghosts = Dirichlet((1.5, 0.5)).ghost_cells(W, SYSTEM, MESH, 0, side=0, ng=2)
    assert_close(ghosts, torch.tensor([[1.5, 1.5], [0.5, 0.5]]))


def test_dirichlet_with_the_wrong_number_of_values_is_rejected():
    with pytest.raises(ValueError):
        Dirichlet((1.5, 0.5, 0.0)).ghost_cells(W, SYSTEM, MESH, 0, side=0, ng=2)


@pytest.mark.parametrize(("ndim", "expected"), [(1, (2, 2)), (2, (3, 4, 2)), (3, (4, 5, 4, 2))])
def test_ghost_slab_has_ng_cells_along_d_and_the_block_elsewhere(ndim, expected):
    shape = (3, 4, 5)[:ndim]
    mesh = CartesianMesh.whole(shape, (1.0,) * ndim, (0.0,) * ndim, (False,) * ndim)
    W_nd = torch.ones(ndim + 1, *reversed(shape))
    ghosts = Reflective().ghost_cells(W_nd, ShallowWater(ndim), mesh, 0, side=1, ng=2)
    assert ghosts.shape == expected


def test_ghost_slab_keeps_the_dtype_of_the_state():
    W_64 = W.to(torch.float64)
    ghosts = Dirichlet((1.5, 0.5)).ghost_cells(W_64, SYSTEM, MESH, 0, side=0, ng=2)
    assert ghosts.dtype == torch.float64


def test_gradient_flows_through_reflective_ghosts():
    W_grad = W.clone().requires_grad_()
    Reflective().ghost_cells(W_grad, SYSTEM, MESH, 0, side=0, ng=2).sum().backward()
    assert_close(W_grad.grad, torch.tensor([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]))


def test_boundaries_dispatch_each_face_to_its_own_condition():
    boundaries = Boundaries(((Reflective(), ZeroGradient()),))
    low = boundaries.ghost_cells(W, SYSTEM, MESH, 0, side=0, ng=2)
    high = boundaries.ghost_cells(W, SYSTEM, MESH, 0, side=1, ng=2)
    assert_close(low, torch.tensor([[2.0, 1.0], [-5.0, -4.0]]))
    assert_close(high, torch.tensor([[3.0, 3.0], [6.0, 6.0]]))


def test_boundaries_reject_a_condition_on_a_periodic_direction():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (True,))
    with pytest.raises(ValueError):
        Boundaries(((Reflective(), Reflective()),)).check(mesh)


def test_boundaries_reject_a_missing_condition_on_a_wall_direction():
    with pytest.raises(ValueError):
        Boundaries(((Reflective(), None),)).check(MESH)


def test_uniform_boundaries_leave_periodic_directions_empty():
    mesh = CartesianMesh.whole((2, 2), (1.0, 1.0), (0.0, 0.0), (True, False))
    boundaries = Boundaries.uniform(Reflective(), mesh)
    assert boundaries.faces == ((None, None), (Reflective(), Reflective()))
