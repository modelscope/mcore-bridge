# Copyright (c) ModelScope Contributors. All rights reserved.
from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model


class Qwen3EmbBridge(GPTBridge):
    # The standalone Qwen3-Embedding checkpoint stores embeddings as 'embed_tokens.weight' (no
    # 'model.' prefix); _convert_pre_process reads this raw key before _convert_hf_state_dict adds
    # the 'model.' prefix to the rest, so the default 'model.embed_tokens.weight' misses it.
    hf_embed_key = 'embed_tokens.weight'

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        res = super()._convert_hf_state_dict(hf_state_dict, to_mcore)
        if to_mcore:
            res = self._add_prefix(res, 'model.')
        else:
            res = self._remove_prefix(res, 'model.')
        return res


register_model(ModelMeta(
    ModelType.qwen3_emb,
    [],
    bridge_cls=Qwen3EmbBridge,
))
