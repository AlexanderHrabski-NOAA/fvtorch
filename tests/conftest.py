import socket

import pytest


@pytest.fixture
def free_port():
    with socket.socket() as sock:  # ask the OS for a free port
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
