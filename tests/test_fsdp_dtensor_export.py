# Copyright (c) ModelScope Contributors. All rights reserved.
"""``GPTBridge._get_weight`` gathers a Megatron-FSDP ``DTensor`` shard before its layout math.

Under Megatron-FSDP the parameters are ``DTensor``s whose ``shape`` is the GLOBAL one while the
storage is the rank's shard. The LoRA HF export reshapes ``lora_B`` by head (N1 / P16): dispatched
onto the local shard it raised ``shape '[8,772,8]' is invalid for input of size 98816`` at the first
save, on every rank, with or without context parallelism.

PLAN (case | input | expected | failure it kills):
dtensor | a ``Shard(0)`` DTensor over a one-rank CPU mesh | a plain tensor equal to the local one |
the shard reaching the reshape / split layout math
plain   | an ordinary tensor | the very same object | needless copies on every non-FSDP export
"""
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
