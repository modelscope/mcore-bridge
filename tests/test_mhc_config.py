# Copyright (c) ModelScope Contributors. All rights reserved.
"""Hyper-connections must reach megatron 0.20's own mHC interface, not just the bridge's flag."""
from megatron.core.transformer.transformer_config import TransformerConfig

from mcore_bridge.config.parser import hf_to_mcore_config


def test_parser_mirrors_hyper_connections_onto_the_mhc_interface():
    from test_glm5_next import _tiny_glm_config

    values = hf_to_mcore_config(_tiny_glm_config())
    assert values['enable_hyper_connections'] is True
    if 'enable_mhc_connections' in TransformerConfig.__dataclass_fields__:
        # Without the mirror the 0.20 hybrid stack builds no hyper-connections at all and the
        # numerics silently differ from the checkpoint's.
        assert values['enable_mhc_connections'] is True
        assert values['mhc_num_residual_streams'] == values['num_residual_streams']
    else:
        assert 'enable_mhc_connections' not in values
        assert 'mhc_num_residual_streams' not in values
