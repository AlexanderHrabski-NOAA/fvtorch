import os
import socket

import pytest

from fvtorch.runtime import Runtime


def join_process_group(rank, port, world_size):
    # Runs in a spawned process, whose environment is its own.
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    return Runtime.from_environment(device="cpu")


@pytest.fixture
def free_port():
    with socket.socket() as sock:  # ask the OS for a free port
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
