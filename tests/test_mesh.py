import pytest
import torch
from torch.testing import assert_close

from fvtorch.mesh import CartesianMesh
from fvtorch.runtime import Runtime

RUNTIME = Runtime(rank=0, world_size=1, device=torch.device("cpu"))


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_x_is_the_last_tensor_axis(ndim):
    mesh = CartesianMesh.whole((4,) * ndim, (1.0,) * ndim, (0.0,) * ndim, (False,) * ndim)
    assert mesh.axis(0) == ndim


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_last_direction_is_the_first_spatial_axis(ndim):
    mesh = CartesianMesh.whole((4,) * ndim, (1.0,) * ndim, (0.0,) * ndim, (False,) * ndim)
    assert mesh.axis(ndim - 1) == 1


def test_cell_centers_are_half_a_cell_from_the_faces():
    mesh = CartesianMesh.whole((3,), (0.5,), (1.0,), (False,))
    (x,) = mesh.coords(RUNTIME)
    assert_close(x, torch.tensor([1.25, 1.75, 2.25]))


def test_coords_come_in_physics_order_with_x_varying_fastest():
    mesh = CartesianMesh.whole((3, 2), (1.0, 10.0), (0.0, 0.0), (False, False))
    x, y = mesh.coords(RUNTIME)
    assert_close(x, torch.tensor([[0.5, 1.5, 2.5], [0.5, 1.5, 2.5]]))
    assert_close(y, torch.tensor([[5.0, 5.0, 5.0], [15.0, 15.0, 15.0]]))


def test_vertices_lie_on_the_cell_faces():
    mesh = CartesianMesh.whole((3,), (0.5,), (1.0,), (False,))
    (x,) = mesh.vertex_coords(RUNTIME)
    assert_close(x, torch.tensor([1.0, 1.5, 2.0, 2.5]))


def test_block_vertices_are_global():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,)).block(start=(2,), shape=(2,))
    (x,) = mesh.vertex_coords(RUNTIME)
    assert_close(x, torch.tensor([2.0, 3.0, 4.0]))


def test_vertex_to_cells_averages_the_corners_of_each_cell():
    mesh = CartesianMesh.whole((2, 1), (1.0, 1.0), (0.0, 0.0), (False, False))
    vertices = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]])  # (1, ny + 1, nx + 1)
    assert_close(mesh.vertex_to_cells(vertices), torch.tensor([[[2.0, 3.0]]]))


def test_vertex_to_faces_averages_only_across_the_face():
    mesh = CartesianMesh.whole((2, 1), (1.0, 1.0), (0.0, 0.0), (False, False))
    vertices = torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]])  # (1, ny + 1, nx + 1)
    assert_close(mesh.vertex_to_faces(vertices, 0), torch.tensor([[[1.5, 2.5, 3.5]]]))


def test_block_coords_are_global():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,)).block(start=(2,), shape=(2,))
    (x,) = mesh.coords(RUNTIME)
    assert_close(x, torch.tensor([2.5, 3.5]))


def test_geometry_uses_the_runtime_dtype():
    runtime = Runtime(rank=0, world_size=1, device=torch.device("cpu"), dtype=torch.float64)
    mesh = CartesianMesh.whole((2, 2), (1.0, 1.0), (0.0, 0.0), (False, False))
    assert mesh.coords(runtime)[0].dtype == torch.float64
    assert mesh.cell_volume(runtime).dtype == torch.float64


def test_cell_volume_is_the_product_of_the_spacings():
    mesh = CartesianMesh.whole((2, 2), (2.0, 3.0), (0.0, 0.0), (False, False))
    assert_close(mesh.cell_volume(RUNTIME), torch.tensor(6.0))


def test_face_area_is_the_product_of_the_other_spacings():
    mesh = CartesianMesh.whole((2, 2), (2.0, 3.0), (0.0, 0.0), (False, False))
    assert_close(mesh.face_area(0, RUNTIME), torch.tensor(3.0))
    assert_close(mesh.face_area(1, RUNTIME), torch.tensor(2.0))


def test_face_area_is_one_in_1d():
    mesh = CartesianMesh.whole((4,), (0.25,), (0.0,), (False,))
    assert_close(mesh.face_area(0, RUNTIME), torch.tensor(1.0))


def test_only_the_ends_a_block_touches_are_physical():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,)).block(start=(0,), shape=(2,))
    assert mesh.physical(0, side=0)
    assert not mesh.physical(0, side=1)


def test_a_periodic_direction_is_never_physical():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (True,))
    assert not mesh.physical(0, side=0)
    assert not mesh.physical(0, side=1)


def test_a_block_past_the_end_of_the_domain_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        mesh.block(start=(3,), shape=(2,))


def test_interior_slab_drops_the_ghost_cells():
    mesh = CartesianMesh.whole((4, 3), (1.0, 1.0), (0.0, 0.0), (False, False))
    padded = torch.arange(8.0).repeat(1, 3, 1)  # (nvar, ny, nx + 2 ghosts per side)
    assert_close(padded[mesh.interior(0, ng=2)][0, 0], torch.tensor([2.0, 3.0, 4.0, 5.0]))


def test_ghost_slabs_are_the_cells_outside_the_interior():
    mesh = CartesianMesh.whole((4, 3), (1.0, 1.0), (0.0, 0.0), (False, False))
    padded = torch.arange(8.0).repeat(1, 3, 1)
    assert_close(padded[mesh.ghost(0, side=0, ng=2)][0, 0], torch.tensor([0.0, 1.0]))
    assert_close(padded[mesh.ghost(0, side=1, ng=2)][0, 0], torch.tensor([6.0, 7.0]))


def test_slabs_along_y_cut_the_second_spatial_axis():
    mesh = CartesianMesh.whole((4, 3), (1.0, 1.0), (0.0, 0.0), (False, False))
    padded = torch.zeros(1, 3 + 4, 4)  # (nvar, ny + 2 ghosts per side, nx)
    assert padded[mesh.interior(1, ng=2)].shape == (1, 3, 4)
    assert padded[mesh.ghost(1, side=1, ng=2)].shape == (1, 2, 4)


def test_edge_slabs_are_the_block_cells_nearest_each_face():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    block = torch.arange(4.0).reshape(1, 4)  # unpadded
    assert_close(block[mesh.edge(0, side=0, width=2)], torch.tensor([[0.0, 1.0]]))
    assert_close(block[mesh.edge(0, side=1, width=2)], torch.tensor([[2.0, 3.0]]))


def test_an_edge_wider_than_the_block_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        mesh.edge(0, side=0, width=5)


def test_left_and_right_cells_straddle_each_face():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    padded = torch.arange(8.0).reshape(1, 8)  # 4 cells with 2 ghosts per side
    assert_close(padded[mesh.left_cells(0, ng=2)], torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]))
    assert_close(padded[mesh.right_cells(0, ng=2)], torch.tensor([[2.0, 3.0, 4.0, 5.0, 6.0]]))


def test_face_stencil_counts_cells_outward_from_each_face():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    padded = torch.arange(8.0).reshape(1, 8)  # 4 cells with 2 ghosts per side
    assert_close(padded[mesh.face_stencil(0, 2, -2)], torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]]))
    assert_close(padded[mesh.face_stencil(0, 2, 1)], torch.tensor([[3.0, 4.0, 5.0, 6.0, 7.0]]))


def test_a_face_stencil_offset_beyond_the_ghosts_is_rejected():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    with pytest.raises(ValueError):
        mesh.face_stencil(0, 2, 2)


def test_lower_and_upper_faces_bracket_each_cell():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    faces = torch.arange(5.0).reshape(1, 5)  # n + 1 faces
    assert_close(faces[mesh.lower_faces(0)], torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
    assert_close(faces[mesh.upper_faces(0)], torch.tensor([[1.0, 2.0, 3.0, 4.0]]))


def test_gradient_flows_through_a_slab():
    mesh = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    padded = torch.zeros(1, 8, requires_grad=True)
    padded[mesh.interior(0, ng=2)].sum().backward()
    assert_close(padded.grad, torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]))


def test_placement_puts_x_last_after_the_variables():
    mesh = CartesianMesh((4, 3), (1.0, 1.0), (0.0, 0.0), (False, False), (2, 1), (2, 2))
    assert mesh.placement(3) == ((3, 3, 4), (0, 1, 2))
