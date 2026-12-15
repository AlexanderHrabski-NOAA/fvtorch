import os

import pytest
import torch
import torch.multiprocessing as mp
from torch.testing import assert_close

from fvtorch.decomposition import (
    CartesianDecomposition,
    SerialDecomposition,
    process_grid,
    split,
)
from fvtorch.mesh import CartesianMesh
from fvtorch.runtime import Runtime

CPU = torch.device("cpu")
LINE_5 = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])  # one variable on five cells


def test_serial_periodic_low_halo_is_the_high_edge_of_the_block():
    mesh = CartesianMesh.whole((5,), (1.0,), (0.0,), (True,))
    ((low, high),) = SerialDecomposition(mesh).halos(LINE_5, ng=2)
    assert_close(low, torch.tensor([[4.0, 5.0]]))
    assert_close(high, torch.tensor([[1.0, 2.0]]))


def test_serial_halos_are_none_on_physical_faces():
    mesh = CartesianMesh.whole((5,), (1.0,), (0.0,), (False,))
    assert SerialDecomposition(mesh).halos(LINE_5, ng=2) == ((None, None),)


def test_serial_halos_along_y_are_rows():
    mesh = CartesianMesh.whole((2, 3), (1.0, 1.0), (0.0, 0.0), (False, True))
    W = torch.arange(6.0).reshape(1, 3, 2)  # rows y = 0, 1, 2 hold [0, 1], [2, 3], [4, 5]
    x_halos, (low, high) = SerialDecomposition(mesh).halos(W, ng=1)
    assert x_halos == (None, None)
    assert_close(low, torch.tensor([[[4.0, 5.0]]]))
    assert_close(high, torch.tensor([[[0.0, 1.0]]]))


def test_gradient_flows_through_a_periodic_halo():
    mesh = CartesianMesh.whole((5,), (1.0,), (0.0,), (True,))
    W = LINE_5.clone().requires_grad_()
    ((low, _),) = SerialDecomposition(mesh).halos(W, ng=2)
    low.sum().backward()
    assert_close(W.grad, torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0]]))


def test_split_gives_the_remainder_to_the_first_blocks():
    assert (split(10, 3, 0), split(10, 3, 1), split(10, 3, 2)) == ((0, 4), (4, 3), (7, 3))


def test_process_grid_cuts_across_the_longest_direction():
    assert process_grid(2, (8, 2)) == (2, 1)


def test_process_grid_splits_a_square_domain_both_ways():
    assert process_grid(4, (4, 4)) == (2, 2)


def test_process_grid_rejects_more_ranks_than_cells():
    with pytest.raises(ValueError):
        process_grid(3, (2,))


def test_cartesian_ranks_are_laid_out_x_fastest():
    domain = CartesianMesh.whole((4, 6), (1.0, 1.0), (0.0, 0.0), (False, False))
    decomposition = CartesianDecomposition.create(Runtime(1, 4, CPU), domain, dims=(2, 2))
    assert decomposition.mesh.start == (2, 0)
    assert decomposition.mesh.shape == (2, 3)


def test_cartesian_neighbor_is_none_exactly_on_physical_faces():
    domain = CartesianMesh.whole((4, 6), (1.0, 1.0), (0.0, 0.0), (False, False))
    decomposition = CartesianDecomposition.create(Runtime(1, 4, CPU), domain, dims=(2, 2))
    neighbor, physical = decomposition.neighbor, decomposition.mesh.physical
    assert (neighbor(0, 0), neighbor(0, 1), neighbor(1, 0), neighbor(1, 1)) == (0, None, None, 3)
    assert (physical(0, 0), physical(0, 1), physical(1, 0), physical(1, 1)) == (
        False,
        True,
        True,
        False,
    )


def test_cartesian_periodic_neighbor_wraps_to_the_far_rank():
    domain = CartesianMesh.whole((6,), (1.0,), (0.0,), (True,))
    decomposition = CartesianDecomposition.create(Runtime(0, 3, CPU), domain)
    assert (decomposition.neighbor(0, 0), decomposition.neighbor(0, 1)) == (2, 1)


def test_cartesian_with_one_rank_gives_the_serial_halos():
    domain = CartesianMesh.whole((2, 3), (1.0, 1.0), (0.0, 0.0), (True, False))
    W = torch.arange(6.0).reshape(1, 3, 2)
    cartesian = CartesianDecomposition.create(Runtime(0, 1, CPU), domain).halos(W, ng=1)
    assert_close(cartesian, SerialDecomposition(domain).halos(W, ng=1))


def _join(rank, port, world_size):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    return Runtime.from_environment(device="cpu")


def _exchange_periodic_1d(rank, port):
    runtime = _join(rank, port, world_size=2)
    domain = CartesianMesh.whole((8,), (1.0,), (0.0,), (True,))
    W = {0: torch.tensor([[1.0, 2.0, 3.0, 4.0]]), 1: torch.tensor([[5.0, 6.0, 7.0, 8.0]])}
    halos = CartesianDecomposition.create(runtime, domain).halos(W[rank], ng=2)
    expected = {
        0: ((torch.tensor([[7.0, 8.0]]), torch.tensor([[5.0, 6.0]])),),
        1: ((torch.tensor([[3.0, 4.0]]), torch.tensor([[1.0, 2.0]])),),
    }
    assert_close(halos, expected[rank])
    runtime.close()


def test_two_ranks_exchange_periodic_halos_in_1d(free_port):
    mp.spawn(_exchange_periodic_1d, args=(free_port,), nprocs=2)


def _exchange_2d(rank, port):
    runtime = _join(rank, port, world_size=4)
    domain = CartesianMesh.whole((4, 4), (1.0, 1.0), (0.0, 0.0), (False, False))
    decomposition = CartesianDecomposition.create(runtime, domain, dims=(2, 2))
    (x0, y0), (nx, ny) = decomposition.mesh.start, decomposition.mesh.shape
    # Cell (x, y) holds 4 y + x; rank 0 owns the corner x, y < 2, rank 1 the x >= 2 side.
    W = torch.arange(16.0).reshape(1, 4, 4)[:, y0 : y0 + ny, x0 : x0 + nx]
    halos = decomposition.halos(W, ng=1)
    expected = {
        0: ((None, torch.tensor([[[2.0], [6.0]]])), (None, torch.tensor([[[8.0, 9.0]]]))),
        1: ((torch.tensor([[[1.0], [5.0]]]), None), (None, torch.tensor([[[10.0, 11.0]]]))),
        2: ((None, torch.tensor([[[10.0], [14.0]]])), (torch.tensor([[[4.0, 5.0]]]), None)),
        3: ((torch.tensor([[[9.0], [13.0]]]), None), (torch.tensor([[[6.0, 7.0]]]), None)),
    }
    assert_close(halos, expected[rank])
    runtime.close()


def test_four_ranks_exchange_halos_in_2d(free_port):
    mp.spawn(_exchange_2d, args=(free_port,), nprocs=4)


def _backpropagate_low_halo(rank, port):
    runtime = _join(rank, port, world_size=2)
    domain = CartesianMesh.whole((8,), (1.0,), (0.0,), (True,))
    W = torch.ones(1, 4, requires_grad=True)
    ((low, _),) = CartesianDecomposition.create(runtime, domain).halos(W, ng=2)
    low.sum().backward()
    assert_close(W.grad, torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    runtime.close()


def test_gradient_flows_back_across_ranks(free_port):
    mp.spawn(_backpropagate_low_halo, args=(free_port,), nprocs=2)


def _reduce(rank, port):
    runtime = _join(rank, port, world_size=2)
    domain = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    decomposition = CartesianDecomposition.create(runtime, domain)
    x = {0: torch.tensor([1.0, 5.0]), 1: torch.tensor([3.0, 2.0])}[rank]
    assert_close(decomposition.max(x), torch.tensor(5.0))
    assert_close(decomposition.sum(x), torch.tensor(11.0))
    runtime.close()


def test_max_and_sum_reduce_across_ranks(free_port):
    mp.spawn(_reduce, args=(free_port,), nprocs=2)


def _backpropagate_max(rank, port):
    runtime = _join(rank, port, world_size=2)
    domain = CartesianMesh.whole((4,), (1.0,), (0.0,), (False,))
    decomposition = CartesianDecomposition.create(runtime, domain)
    x = {0: torch.tensor([1.0, 5.0]), 1: torch.tensor([3.0, 2.0])}[rank].requires_grad_()
    decomposition.max(x).backward()
    # Both ranks seed the replicated maximum, so the objective is twice the maximum.
    expected = {0: torch.tensor([0.0, 2.0]), 1: torch.tensor([0.0, 0.0])}
    assert_close(x.grad, expected[rank])
    runtime.close()


def test_gradient_of_the_global_max_reaches_only_the_element_holding_it(free_port):
    mp.spawn(_backpropagate_max, args=(free_port,), nprocs=2)
