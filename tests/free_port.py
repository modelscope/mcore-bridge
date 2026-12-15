# Copyright (c) ModelScope Contributors. All rights reserved.
"""A free TCP port for torch.distributed's env:// rendezvous.

mcore-bridge sits below twinkle (twinkle's ``megatron`` extra depends on mcore_bridge), so its
tests must not import ``twinkle.utils.network.find_free_port``.
"""
import socket


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]
