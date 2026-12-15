import pytest
import torch
from torch.testing import assert_close

from fvtorch.riemann import Rusanov
from fvtorch.systems.shallow_water import ShallowWater


def test_equal_states_give_the_physical_flux():
    U = torch.tensor([[2.0], [6.0]])  # h = 2, u = 3
    F = Rusanov().flux(ShallowWater(1, g=10.0), U, U, 0)
    assert_close(F, torch.tensor([[6.0], [38.0]]))


def test_rusanov_flux_averages_and_adds_dissipation_at_the_faster_speed():
    # Still water; wave speeds sqrt(g h) are 4 on the left and 2 on the right.
    U_left, U_right = torch.tensor([[1.6], [0.0]]), torch.tensor([[0.4], [0.0]])
    F = Rusanov().flux(ShallowWater(1, g=10.0), U_left, U_right, 0)
    assert_close(F, torch.tensor([[2.4], [6.8]]))


def test_dissipation_uses_the_right_speed_when_it_is_faster():
    U_left, U_right = torch.tensor([[0.4], [0.0]]), torch.tensor([[1.6], [0.0]])
    F = Rusanov().flux(ShallowWater(1, g=10.0), U_left, U_right, 0)
    assert_close(F, torch.tensor([[-2.4], [6.8]]))


def test_y_flux_uses_the_y_velocity_for_the_wave_speed():
    # u = 1, v = 0 on both sides: the y speed is sqrt(g h), the x speed one more.
    U_left = torch.tensor([[1.6], [1.6], [0.0]])
    U_right = torch.tensor([[0.4], [0.4], [0.0]])
    F = Rusanov().flux(ShallowWater(2, g=10.0), U_left, U_right, 1)
    assert_close(F, torch.tensor([[2.4], [2.4], [6.8]]))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_flux_has_the_shape_of_the_face_states(ndim):
    shape = (ndim + 1, 3, 2, 2)[: ndim + 1]
    U = torch.cat([torch.ones(1, *shape[1:]), torch.zeros(ndim, *shape[1:])])
    F = Rusanov().flux(ShallowWater(ndim), U, U, 0)
    assert F.shape == shape


def test_gradient_flows_through_the_rusanov_flux():
    U_left = torch.tensor([[1.6], [0.0]], requires_grad=True)
    U_right = torch.tensor([[0.4], [0.0]], requires_grad=True)
    Rusanov().flux(ShallowWater(1, g=10.0), U_left, U_right, 0)[0].sum().backward()
    assert_close(U_left.grad, torch.tensor([[2.75], [0.5]]))
    assert_close(U_right.grad, torch.tensor([[-2.0], [0.5]]))
