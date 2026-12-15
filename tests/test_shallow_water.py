import pytest
import torch
from torch.testing import assert_close

from fvtorch.mesh import CartesianMesh
from fvtorch.runtime import Runtime
from fvtorch.systems.shallow_water import ShallowWater

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_nvar_is_one_more_than_ndim(ndim):
    assert ShallowWater(ndim).nvar == ndim + 1


def test_primitive_holds_surface_elevation_and_velocity():
    system = ShallowWater(1, g=10.0)
    U = torch.tensor([[2.0], [3.0]])  # h, hu
    W = system.to_primitive(U, {"b": torch.tensor([[0.5]])})
    assert_close(W, torch.tensor([[2.5], [1.5]]))


def test_conservative_depth_is_surface_minus_bottom():
    system = ShallowWater(1, g=10.0)
    W = torch.tensor([[2.5], [1.5]])  # eta, u
    U = system.to_conservative(W, {"b": torch.tensor([[0.5]])})
    assert_close(U, torch.tensor([[2.0], [3.0]]))


def test_x_flux_carries_momentum_and_pressure():
    system = ShallowWater(1, g=10.0)
    U = torch.tensor([[2.0], [6.0]])  # h = 2, u = 3
    assert_close(system.flux(U, 0), torch.tensor([[6.0], [38.0]]))


def test_y_flux_puts_pressure_only_in_the_y_momentum():
    system = ShallowWater(2, g=10.0)
    U = torch.tensor([[2.0], [2.0], [6.0]])  # h = 2, u = 1, v = 3
    assert_close(system.flux(U, 1), torch.tensor([[6.0], [6.0], [38.0]]))


def test_max_wave_speed_adds_celerity_to_flow_speed():
    system = ShallowWater(1, g=10.0)
    U = torch.tensor([[0.4], [-1.2]])  # h = 0.4, u = -3
    assert_close(system.max_wave_speed(U, 0), torch.tensor([5.0]))


def test_reflection_flips_only_the_normal_velocity():
    assert ShallowWater(2).reflection_signs(1) == (1.0, 1.0, -1.0)


def test_bottom_is_sampled_at_vertices_and_averaged_to_cells_and_faces():
    system = ShallowWater(1, g=10.0, bottom=lambda x: x)
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    static = system.static_fields(mesh, RUNTIME)
    assert_close(static.cells["b"], torch.tensor([[0.5, 1.5]]))
    assert_close(static.faces[0]["b"], torch.tensor([[0.0, 1.0, 2.0]]))


def test_the_default_bottom_is_flat():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    static = ShallowWater(1).static_fields(mesh, RUNTIME)
    assert_close(static.faces[0]["b"], torch.zeros(1, 3))


def test_slope_source_pushes_water_downhill():
    system = ShallowWater(1, g=10.0)
    # Lake at rest, eta = 3, over a bottom rising from 0 to 1 across one cell.
    U_lower, U_upper = torch.tensor([[3.0], [0.0]]), torch.tensor([[2.0], [0.0]])
    b_lower, b_upper = {"b": torch.tensor([[0.0]])}, {"b": torch.tensor([[1.0]])}
    S = system.source(0, U_lower, U_upper, b_lower, b_upper, torch.tensor(1.0))
    assert_close(S, torch.tensor([[0.0], [-25.0]]))


def test_source_cancels_the_pressure_flux_of_a_lake_at_rest():
    system = ShallowWater(1, g=10.0)
    U_lower, U_upper = torch.tensor([[3.0], [0.0]]), torch.tensor([[2.0], [0.0]])
    b_lower, b_upper = {"b": torch.tensor([[0.0]])}, {"b": torch.tensor([[1.0]])}
    S = system.source(0, U_lower, U_upper, b_lower, b_upper, torch.tensor(1.0))
    divergence = system.flux(U_upper, 0) - system.flux(U_lower, 0)
    assert_close(S - divergence, torch.zeros(2, 1))


def test_flux_keeps_the_input_dtype():
    U = torch.tensor([[2.0], [6.0]], dtype=torch.float64)
    assert ShallowWater(1).flux(U, 0).dtype == torch.float64


def test_gradient_flows_through_the_momentum_flux():
    system = ShallowWater(1, g=10.0)
    U = torch.tensor([[2.0], [6.0]], requires_grad=True)  # F = hu^2 / h + 5 h^2
    system.flux(U, 0)[1].sum().backward()
    assert_close(U.grad, torch.tensor([[11.0], [6.0]]))


def test_a_mesh_of_another_dimension_is_rejected():
    mesh = CartesianMesh.whole((2,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        ShallowWater(2).static_fields(mesh, RUNTIME)
