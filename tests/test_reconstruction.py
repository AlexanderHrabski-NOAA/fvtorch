import torch
from torch.testing import assert_close

from fvtorch.mesh import CartesianMesh
from fvtorch.reconstruction import MUSCL, PiecewiseConstant, minmod


def test_minmod_takes_the_smaller_difference_when_signs_agree():
    a, b = torch.tensor([1.0, -3.0]), torch.tensor([2.0, -1.0])
    assert_close(minmod(a, b), torch.tensor([1.0, -1.0]))


def test_minmod_is_zero_where_the_differences_change_sign():
    a, b = torch.tensor([1.0, -2.0, 0.0]), torch.tensor([-2.0, 3.0, 4.0])
    assert_close(minmod(a, b), torch.tensor([0.0, 0.0, 0.0]))


def test_piecewise_constant_face_states_are_the_adjacent_cell_values():
    mesh = CartesianMesh.whole((3,), (1.0,), (0.0,), (False,))
    W = torch.arange(5.0).reshape(1, 5)  # 3 cells with 1 ghost per side
    W_left, W_right = PiecewiseConstant().interface_states(W, mesh, 0)
    assert_close(W_left, torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
    assert_close(W_right, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))


def test_muscl_reproduces_a_linear_profile_exactly():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    W = torch.arange(6.0).reshape(1, 6)  # 2 cells with 2 ghosts per side
    W_left, W_right = MUSCL().interface_states(W, mesh, 0)
    assert_close(W_left, torch.tensor([[1.5, 2.5, 3.5]]))
    assert_close(W_right, torch.tensor([[1.5, 2.5, 3.5]]))


def test_muscl_flattens_the_slope_at_an_extremum():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    W = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    W_left, W_right = MUSCL().interface_states(W, mesh, 0)
    assert_close(W_left, torch.tensor([[0.0, 1.0, 0.0]]))
    assert_close(W_right, torch.tensor([[1.0, 0.0, 0.0]]))


def test_muscl_limits_the_slope_to_the_gentler_side():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    W = torch.tensor([[0.0, 1.0, 3.0, 6.0, 10.0, 15.0]])
    W_left, W_right = MUSCL().interface_states(W, mesh, 0)
    assert_close(W_left, torch.tensor([[1.5, 4.0, 7.5]]))
    assert_close(W_right, torch.tensor([[2.0, 4.5, 8.0]]))


def test_muscl_reconstructs_along_y_without_mixing_in_x():
    mesh = CartesianMesh.whole((2, 2), (1.0, 1.0), (0.0, 0.0), (False, False))
    # W = 10 y + x on (nvar, ny + 2 ghosts per side, nx).
    W = (10.0 * torch.arange(6.0)[:, None] + torch.arange(2.0))[None]
    W_left, _ = MUSCL().interface_states(W, mesh, 1)
    assert_close(W_left, torch.tensor([[[15.0, 16.0], [25.0, 26.0], [35.0, 36.0]]]))


def test_gradient_flows_through_the_muscl_face_states():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    W = torch.tensor([[0.0, 1.0, 3.0, 6.0, 10.0, 15.0]], requires_grad=True)
    W_left, _ = MUSCL().interface_states(W, mesh, 0)
    W_left.sum().backward()
    assert_close(W.grad, torch.tensor([[-0.5, 1.0, 1.0, 1.5, 0.0, 0.0]]))
