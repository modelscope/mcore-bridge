# Copyright (c) ModelScope Contributors. All rights reserved.
"""A Megatron-FSDP ``DTensor`` shard must be gathered to a plain local tensor before export
layout math; ordinary tensors pass through unchanged."""
import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

pytest.importorskip('megatron')

from mcore_bridge.bridge.gpt_bridge import GPTBridge  # noqa: E402


@pytest.fixture
def cpu_mesh(tmp_path):
    dist.init_process_group('gloo', init_method='file://' + os.fspath(tmp_path / 'init'), rank=0, world_size=1)
    try:
        yield init_device_mesh('cpu', (1, ))
    finally:
        dist.destroy_process_group()


def test_get_weight_gathers_a_dtensor_shard(cpu_mesh):
    local = torch.arange(12, dtype=torch.float32).view(6, 2)
    shard = DTensor.from_local(local, cpu_mesh, [Shard(0)])
    assert isinstance(shard, DTensor)

    gathered = GPTBridge._whole(shard)
    assert not isinstance(gathered, DTensor) and torch.equal(gathered, local)
    assert GPTBridge._whole(local) is local
