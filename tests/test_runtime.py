import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from fvtorch.runtime import Runtime, launcher_ranks


def test_no_launcher_means_a_single_process():
    assert launcher_ranks({}) == (0, 1, 0)


def test_torchrun_variables_give_rank_size_and_local_rank():
    environ = {"RANK": "5", "WORLD_SIZE": "8", "LOCAL_RANK": "1"}
    assert launcher_ranks(environ) == (5, 8, 1)


def test_open_mpi_variables_give_rank_size_and_local_rank():
    environ = {
        "OMPI_COMM_WORLD_RANK": "5",
        "OMPI_COMM_WORLD_SIZE": "8",
        "OMPI_COMM_WORLD_LOCAL_RANK": "1",
    }
    assert launcher_ranks(environ) == (5, 8, 1)


def test_slurm_variables_give_rank_size_and_local_rank():
    environ = {"SLURM_PROCID": "5", "SLURM_NTASKS": "8", "SLURM_LOCALID": "1"}
    assert launcher_ranks(environ) == (5, 8, 1)


def test_torchrun_inside_srun_uses_the_torchrun_ranks():
    environ = {
        "RANK": "5",
        "WORLD_SIZE": "8",
        "LOCAL_RANK": "1",
        "SLURM_PROCID": "0",
        "SLURM_NTASKS": "2",
        "SLURM_LOCALID": "0",
    }
    assert launcher_ranks(environ) == (5, 8, 1)


def test_from_environment_reads_a_single_process_run(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert Runtime.from_environment(device="cpu") == Runtime(0, 1, torch.device("cpu"))


def test_a_device_without_an_index_gets_the_local_rank(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert Runtime.from_environment(device="cuda").device == torch.device("cuda", 1)


def _join_process_group(rank, port):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    runtime = Runtime.from_environment(device="cpu")
    assert dist.get_world_size() == 2
    runtime.close()


def test_two_processes_join_one_process_group():
    with socket.socket() as sock:  # ask the OS for a free port
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_join_process_group, args=(port,), nprocs=2)
