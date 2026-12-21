import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from torch.testing import assert_close

from conftest import join_process_group
from fvtorch.decomposition import CartesianDecomposition
from fvtorch.mesh import CartesianMesh
from fvtorch.output import Checkpoints, frames, read


def test_a_serial_frame_reads_back_unchanged(tmp_path):
    mesh = CartesianMesh.whole((3,), (0.5,), (0.0,), (False,))
    U = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    Checkpoints(tmp_path, interval=1.0).write_frame(0, mesh, {"U": U, "t": torch.tensor(0.5)})
    assert_close(read(tmp_path / "frame_00000"), {"U": U.numpy(), "t": np.array(0.5, np.float32)})


def test_frames_are_listed_in_order(tmp_path):
    mesh = CartesianMesh.whole((3,), (0.5,), (0.0,), (False,))
    output = Checkpoints(tmp_path, interval=1.0)
    output.write_frame(10, mesh, {"t": torch.tensor(1.0)})
    output.write_frame(2, mesh, {"t": torch.tensor(0.0)})
    assert frames(tmp_path) == [tmp_path / "frame_00002", tmp_path / "frame_00010"]


def test_a_field_requiring_grad_can_be_written(tmp_path):
    mesh = CartesianMesh.whole((3,), (0.5,), (0.0,), (False,))
    U = torch.ones(1, 3, requires_grad=True)
    Checkpoints(tmp_path, interval=1.0).write_frame(0, mesh, {"U": 2 * U})
    assert_close(read(tmp_path / "frame_00000")["U"], np.full((1, 3), 2.0, np.float32))


def test_writing_leaves_the_field_untagged(tmp_path):
    mesh = CartesianMesh.whole((3,), (0.5,), (0.0,), (False,))
    U = torch.ones(1, 3)
    Checkpoints(tmp_path, interval=1.0).write_frame(0, mesh, {"U": U})
    assert not hasattr(U, "global_shape")


def test_a_field_without_the_leading_axis_is_rejected(tmp_path):
    mesh = CartesianMesh.whole((3,), (0.5,), (0.0,), (False,))
    with pytest.raises(ValueError, match="k, \\*spatial"):
        Checkpoints(tmp_path, interval=1.0).write_frame(0, mesh, {"h": torch.ones(3)})


def test_frame_times_are_spaced_by_the_interval_from_the_start():
    assert Checkpoints("out", interval=0.25, start=1.0).time(3) == 1.75


def test_a_nonpositive_interval_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        Checkpoints("out", interval=0.0)


def _write_uneven_1d(rank, port, path):
    runtime = join_process_group(rank, port, world_size=2)
    domain = CartesianMesh.whole((5,), (1.0,), (0.0,), (False,))
    mesh = CartesianDecomposition.create(runtime, domain).mesh
    # Rank 0 owns cells 0-2, rank 1 cells 3-4; each cell holds its global index.
    U = torch.arange(5.0)[None, mesh.start[0] : mesh.start[0] + mesh.shape[0]]
    Checkpoints(path, interval=1.0).write_frame(0, mesh, {"U": U, "t": torch.tensor(2.0)})
    runtime.close()


def test_two_uneven_blocks_read_back_as_one_array(free_port, tmp_path):
    mp.spawn(_write_uneven_1d, args=(free_port, tmp_path), nprocs=2)
    expected = {
        "U": np.array([[0.0, 1.0, 2.0, 3.0, 4.0]], np.float32),
        "t": np.array(2.0, np.float32),
    }
    assert_close(read(tmp_path / "frame_00000"), expected)


def _write_2d(rank, port, path):
    runtime = join_process_group(rank, port, world_size=4)
    domain = CartesianMesh.whole((4, 2), (1.0, 1.0), (0.0, 0.0), (False, False))
    mesh = CartesianDecomposition.create(runtime, domain, dims=(2, 2)).mesh
    (x0, y0), (nx, ny) = mesh.start, mesh.shape
    # Cell (x, y) holds 4 y + x, so the global array is arange(8) with x fastest.
    U = torch.arange(8.0).reshape(1, 2, 4)[:, y0 : y0 + ny, x0 : x0 + nx]
    Checkpoints(path, interval=1.0).write_grid(mesh, {"U": U})
    runtime.close()


def test_four_blocks_in_2d_read_back_with_x_fastest(free_port, tmp_path):
    mp.spawn(_write_2d, args=(free_port, tmp_path), nprocs=4)
    expected = np.array([[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]], np.float32)
    assert_close(read(tmp_path / "grid")["U"], expected)
