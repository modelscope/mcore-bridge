# Copyright (c) ModelScope Contributors. All rights reserved.
from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model


class Qwen3EmbBridge(GPTBridge):
    # The standalone Qwen3-Embedding checkpoint stores bare keys ('embed_tokens.weight',
    # 'layers.*'); _convert_hf_state_dict adds the 'model.' prefix. _convert calls
    # _convert_hf_state_dict BEFORE _convert_pre_process reads hf_embed_key, so the embed key is
    # already 'model.embed_tokens.weight' (the GPTBridge default) at readout — keep the default.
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
