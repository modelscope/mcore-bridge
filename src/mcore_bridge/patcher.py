# Copyright (c) ModelScope Contributors. All rights reserved.

import importlib
import importlib.util
import inspect
import peft
import sys
import torch
from dataclasses import replace
from megatron.core import mpu
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import TEGroupedLinear, TELinear
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe.router import TopKRouter
from packaging import version
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from torch import nn
from transformers.utils import is_torch_npu_available
from typing import List, Optional, Tuple

from mcore_bridge.utils import get_logger, is_flash_attn_3_available

logger = get_logger()

# transformer_engine is Megatron-only; importing this package for its pure utils must not need it.
# megatron-core substitutes mock/None TE classes when it is absent, so probe the package itself.
_HAVE_TE = importlib.util.find_spec('transformer_engine') is not None


def build_glm_mrope_axis_map(mrope_section: List[int]) -> List[int]:
    """Select one T/H/W axis per rotary frequency pair using GLM's lane order.

    Each lane starts at ``lane % 3`` and advances past exhausted sections. Mirrors
    vLLM's common ``rotary_embedding/mrope.py::build_glm_mrope_axis_map``.
    """
    if (len(mrope_section) != 3 or any(section < 0 for section in mrope_section) or sum(mrope_section) == 0):
        raise ValueError('GLM MRoPE requires three nonnegative T/H/W sections with a positive sum.')
    remaining = list(mrope_section)
    axes = []
    for lane in range(sum(mrope_section)):
        axis = lane % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def _patch_flash_attn():
    # flash_attention_3
    if is_flash_attn_3_available():
        import flash_attn_interface
        sys.modules['flash_attn_3.flash_attn_interface'] = flash_attn_interface


def _patch_fla():
    """Alias the fla 0.5.x module paths megatron-core still imports onto the installed fla.

    fla 0.6 moved ``causal_conv1d`` out of ``fla.modules.convolution`` and ``l2norm`` out of
    ``fla.modules.l2norm`` while keeping the kernel signatures. megatron-core's gated_delta_net
    imports those two old paths and sets ``HAVE_FLA=False`` when they fail, which aborts every GDN
    model at construction. Only the paths upstream is known to import are aliased, each to the
    kernel fla_compat resolved; nothing is invented for paths no consumer uses. No-op when fla is
    absent, already exposes the old paths (0.5.x), or the kernel itself could not be resolved.
    """
    try:
        import fla.modules
    except ImportError:
        return
    import types

    from mcore_bridge.utils import fla_compat

    for mod_name, attr in (('fla.modules.convolution', 'causal_conv1d'), ('fla.modules.l2norm', 'l2norm')):
        fn = getattr(fla_compat, attr)
        if fn is None or mod_name in sys.modules:
            continue
        try:
            importlib.import_module(mod_name)
            continue  # real module present (fla 0.5.x): leave it untouched
        except ImportError:
            pass
        shim = types.ModuleType(mod_name)
        setattr(shim, attr, fn)
        sys.modules[mod_name] = shim
        setattr(fla.modules, mod_name.rsplit('.', 1)[-1], shim)


def _patch_transformer_engine():
    if not _HAVE_TE:
        logger.warning('transformer_engine is absent; skipping the transformer_engine patches.')
        return
    import transformer_engine
    try:
        from transformer_engine.pytorch.attention import apply_rotary_pos_emb
    except ImportError:
        try:
            transformer_engine.pytorch.attention.apply_rotary_pos_emb = (
                transformer_engine.pytorch.attention.rope.apply_rotary_pos_emb)
        except (ImportError, AttributeError):
            logger.warning('Failed to patch apply_rotary_pos_emb.')
    try:
        from transformer_engine.pytorch.attention import _SplitAlongDim
    except ImportError:
        try:
            transformer_engine.pytorch.attention._SplitAlongDim = (transformer_engine.pytorch.utils.SplitAlongDim)
        except (ImportError, AttributeError):
            logger.warning('Failed to patch _SplitAlongDim.')


def _patch_peft_BaseTuner():
    _origin_get_tied_target_modules = BaseTuner._get_tied_target_modules

    def _get_tied_target_modules(self, model: nn.Module) -> List[str]:
        try:
            return _origin_get_tied_target_modules(self, model)
        except AttributeError:
            tied_target_modules = []
            if model.share_embeddings_and_output_weights:
                for target_module in self.targeted_module_names:
                    if target_module.split('.')[-1] in ['output_layer', 'embedding']:
                        tied_target_modules.append(target_module)
            return tied_target_modules

    BaseTuner._get_tied_target_modules = _get_tied_target_modules


def _patch_TEGroupedLinear():
    if not _HAVE_TE:
        return

    def sharded_state_dict(
            self,
            prefix: str = '',
            sharded_offsets: Tuple[Tuple[int, int, int]] = (),
            metadata: Optional[dict] = None,
    ):
        return self._sharded_state_dict_grouped(None, prefix, sharded_offsets, metadata)

    TEGroupedLinear.sharded_state_dict = sharded_state_dict


def _patch_peft_ModulesToSaveWrapper():
    if version.parse(peft.__version__) >= version.parse('0.16'):
        from peft.utils import other as peft_module
    else:
        from peft.tuners import tuners_utils as peft_module

    from mcore_bridge.tuners.utils import tuners_sharded_state_dict

    OriginModulesToSaveWrapper = peft_module.ModulesToSaveWrapper

    class ModulesToSaveWrapper(OriginModulesToSaveWrapper):

        def sharded_state_dict(
                self,
                prefix: str = '',
                sharded_offsets: Tuple[Tuple[int, int, int]] = (),
                metadata: Optional[dict] = None,
        ) -> ShardedStateDict:
            sharded_state_dict = tuners_sharded_state_dict(self, prefix, sharded_offsets, metadata)
            if prefix in {'output_layer.', 'language_model.output_layer.'}:
                for k in list(sharded_state_dict.keys()):
                    if '_extra_state' in k:
                        # Old GPT checkpoints only stored the output layer weight key. So we remove the
                        # _extra_state key but check that it doesn't contain any data anyway
                        output_extra_state = sharded_state_dict.pop(k, None)
                        assert not (output_extra_state and output_extra_state.data
                                    ), f'Expected output layer extra state to be empty, got: {output_extra_state}'
                # fix error
                peft_weight_key = f'{prefix}modules_to_save.default.weight'
                if peft_weight_key in sharded_state_dict:
                    # The trained copy needs its own key: the same ShardedTensor under two dict
                    # keys is counted twice by validate_sharding_integrity and fails the save.
                    sharded_state_dict[f'{prefix}weight'] = replace(
                        sharded_state_dict[peft_weight_key], key=f'{prefix}weight')
            return sharded_state_dict

    peft_module.ModulesToSaveWrapper = ModulesToSaveWrapper
    peft_module.OriginModulesToSaveWrapper = OriginModulesToSaveWrapper


def _patch_TELinear():
    if not _HAVE_TE:
        return

    def __repr__(self):
        if is_torch_npu_available():
            # MindSpeed 0.15.x renames some TE debug fields to input_size/output_size;
            # keep this compat on the NPU path only.
            in_features = getattr(self, 'in_features', getattr(self, 'input_size', None))
            out_features = getattr(self, 'out_features', getattr(self, 'output_size', None))
            use_bias = getattr(self, 'use_bias', getattr(self, 'bias', None) is not None)
            tp_size = getattr(self, 'tp_size', None)
            if tp_size is None:
                parallel_mode = getattr(self, 'parallel_mode', None)
                tp_size = 1 if parallel_mode == 'duplicated' else 'unknown'
        else:
            in_features = self.in_features
            out_features = self.out_features
            use_bias = self.use_bias
            tp_size = self.tp_size
        return (f'{type(self).__name__}(in_features={in_features}, '
                f'out_features={out_features}, bias={use_bias}, TP={tp_size})')

    TELinear.__repr__ = __repr__


def _patch_mrope():
    # Code borrowed from huggingface/transformers
    def apply_interleaved_mrope(freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    # Code borrowed from NVIDIA/Megatron-LM
    # Match the 0.21 signature; position_ids arrive already CP-sharded, so both flags are ignored.
    def forward(self,
                position_ids,
                mrope_section: List[int],
                packed_seq: bool = False,
                cp_group=None,
                *,
                mrope_interleaved: bool = False,
                glm_mrope: bool = False) -> torch.Tensor:
        seq = position_ids.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype)

        if self.seq_len_interpolation_factor is not None:
            seq *= 1 / self.seq_len_interpolation_factor

        # shape (3, bs, seq_length, dim)
        freqs = seq[..., None].float() * self.inv_freq
        if glm_mrope:
            if freqs.shape[0] != 3:
                raise ValueError(f'GLM MRoPE expects three-axis position_ids, got shape '
                                 f'{tuple(position_ids.shape)}.')
            axes = build_glm_mrope_axis_map(mrope_section)
            if len(axes) != freqs.shape[-1]:
                raise ValueError(f'GLM MRoPE axis map length {len(axes)} must equal the rotary '
                                 f'frequency count {freqs.shape[-1]}.')
            axis_index = torch.tensor(axes, dtype=torch.long, device=freqs.device)
            index = axis_index.view(1, 1, 1, -1).expand(1, *freqs.shape[1:])
            selected = freqs.gather(0, index).squeeze(0)
            # First half lanes are duplicated so `_apply_rotary_pos_emb_bshd` sees [f, f].
            emb = torch.cat((selected, selected), dim=-1)
        elif mrope_interleaved:
            freqs = apply_interleaved_mrope(freqs, mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
        else:
            # first part even vector components, second part odd vector components,
            #  2 * dim in dimension size
            if self.rotary_interleaved:
                emb = torch.cat([m[i % 3] for i, m in enumerate(freqs.split(mrope_section, dim=-1))], dim=-1)
                emb = emb.repeat_interleave(2, dim=-1)
            else:
                emb = torch.cat((freqs, freqs), dim=-1)  # shape (3, bs, seq_length, 2 * dim)
                # generate freqs with mrope_section
                # shape (bs, seq_length, 2 * dim)
                mrope_section = mrope_section * 2
                emb = torch.cat([m[i % 3] for i, m in enumerate(emb.split(mrope_section, dim=-1))], dim=-1)

        # shape (seq_length, bs, 1, 2 * dim)
        emb = emb[..., None, :].transpose(0, 1).contiguous()
        return emb

    MultimodalRotaryEmbedding.forward = forward
    _origin_apply_rotary_pos_emb_thd = rope_utils._apply_rotary_pos_emb_thd

    def _apply_rotary_pos_emb_thd(t: torch.Tensor, cu_seqlens: torch.Tensor, freqs: torch.Tensor, *args,
                                  **kwargs) -> torch.Tensor:
        cp_group = kwargs.pop('cp_group', None)
        if cp_group is None:
            cp_group = mpu.get_context_parallel_group()
        # The fast path requires freqs already expanded per token: compare against t's token
        # count so callers that shorten the sequence (CSA compressor) fall back to the thd kernel.
        use_batched_rope = freqs.dim() >= 1 and freqs.shape[0] == t.shape[0]
        if not use_batched_rope:
            logger.warning_once('Using non-batched RoPE, which may affect performance.')
            return _origin_apply_rotary_pos_emb_thd(t, cu_seqlens, freqs, *args, cp_group=cp_group, **kwargs)

        kwargs.pop('max_seqlen', None)  # compat megatron-lm dev branch
        return rope_utils._apply_rotary_pos_emb_bshd(t.unsqueeze(1), freqs, *args, **kwargs).squeeze(1)

    rope_utils._apply_rotary_pos_emb_thd = _apply_rotary_pos_emb_thd

    origin_apply_rotary_pos_emb = rope_utils.apply_rotary_pos_emb
    has_mla_rotary_interleaved = 'mla_rotary_interleaved' in inspect.signature(origin_apply_rotary_pos_emb).parameters

    def apply_rotary_pos_emb(
        t: torch.Tensor,
        freqs: torch.Tensor,
        config: TransformerConfig,
        cu_seqlens: Optional[torch.Tensor] = None,
        mscale: float = 1.0,
        cp_group: torch.distributed.ProcessGroup = None,
        mla_rotary_interleaved: Optional[bool] = None,
        **kwargs,
    ):
        if has_mla_rotary_interleaved or mla_rotary_interleaved is not None:
            kwargs['mla_rotary_interleaved'] = mla_rotary_interleaved
        return origin_apply_rotary_pos_emb(
            t, freqs, config, cu_seqlens=cu_seqlens, mscale=mscale, cp_group=cp_group, **kwargs)

    rope_utils.apply_rotary_pos_emb = apply_rotary_pos_emb


def _patch_moe_expert_bias_padding_mask():
    """Align the padding mask with `routing_map` in `TopKRouter._apply_expert_bias`: restore the
    trailing dim so the 1-D mask broadcasts over experts instead of raising a size mismatch.

    Only reachable with `moe_router_enable_expert_bias` and a non-None `padding_mask`
    (non-packed batches).
    """
    origin_apply_expert_bias = TopKRouter._apply_expert_bias

    def _apply_expert_bias(self, routing_map, padding_mask=None):
        if padding_mask is not None and padding_mask.dim() == routing_map.dim() - 1:
            padding_mask = padding_mask.unsqueeze(-1)
        return origin_apply_expert_bias(self, routing_map, padding_mask=padding_mask)

    TopKRouter._apply_expert_bias = _apply_expert_bias


def _absorbed_projection_weight(projection) -> torch.Tensor:
    """Effective weight of an absorbed K/V up projection, adapter-aware."""
    accessor = getattr(projection, 'get_weight_for_absorption', None)
    if accessor is not None:
        return accessor()
    if isinstance(projection, BaseTunerLayer):
        # An adapter without the accessor would silently keep the frozen base.
        raise TypeError(f'{type(projection).__name__} must define get_weight_for_absorption() to serve as an '
                        'absorbed MLA projection')
    return projection.weight


def _guard_absorbed_mla_without_hook(cls):
    """Reject adapter-wrapped KV-up projections when the revision exposes no ``_get_kv_up_weights``.

    Without that hook there is nowhere to substitute the effective weight, so the combination must fail
    on first use instead of silently training the frozen base. Plain models are unaffected.
    """
    if getattr(cls, '_mcore_lora_guard', False):
        return
    origin_forward = cls.forward

    def forward(self, *args, **kwargs):
        # Old revisions predate `_uses_combined_kv_up_projection` and split the projection in two.
        for name in ('linear_kv_up_proj', 'linear_k_up_proj', 'linear_v_up_proj'):
            if isinstance(getattr(self, name, None), BaseTunerLayer):
                raise NotImplementedError(
                    'this Megatron revision has no `_get_kv_up_weights`; LoRA on an absorbed MLA projection '
                    f'({name}) cannot be applied -- remove it from target_modules or upgrade megatron-core')
        return origin_forward(self, *args, **kwargs)

    cls.forward = forward
    cls._mcore_lora_guard = True


def _patch_absorbed_mla_lora():
    """Route MLA matrix absorption through the adapter-aware weight.

    ``AbsorbedMLASelfAttention`` reshapes ``.weight`` instead of calling ``forward()``; with a LoRA
    wrapper that is the frozen base. ``_get_kv_up_weights`` feeds both the K absorption and
    ``_get_v_up_weight()``, so the patch mirrors its two layouts (combined / split) and only takes
    over when a projection actually carries an accessor.
    """
    try:
        from megatron.core.transformer.experimental_attention_variant.absorbed_mla import AbsorbedMLASelfAttention
    except ImportError:  # Megatron without absorbed MLA: nothing to route.
        return
    if getattr(AbsorbedMLASelfAttention, '_mcore_lora_patched', False):
        return
    origin = getattr(AbsorbedMLASelfAttention, '_get_kv_up_weights', None)
    if origin is None:
        # Never break the package import on a revision without this hook; reject the combination at use.
        _guard_absorbed_mla_without_hook(AbsorbedMLASelfAttention)
        return

    def _get_kv_up_weights(self):
        # Versions before the split layout carry no flag and only `linear_kv_up_proj`.
        combined = getattr(self, '_uses_combined_kv_up_projection', True)
        projections = ((self.linear_kv_up_proj, ) if combined else (self.linear_k_up_proj, self.linear_v_up_proj))
        if not any(hasattr(projection, 'get_weight_for_absorption') for projection in projections):
            # Plain projections keep the upstream path; a bare adapter must fail instead of keeping
            # the frozen base.
            if any(isinstance(projection, BaseTunerLayer) for projection in projections):
                raise TypeError('an adapter-wrapped absorbed MLA projection must define '
                                'get_weight_for_absorption()')
            return origin(self)
        heads, config = self.num_attention_heads_per_partition, self.config
        rank = config.kv_lora_rank
        if combined:
            up = _absorbed_projection_weight(self.linear_kv_up_proj)
            # Same orientation checks as the upstream getter; `.view` alone would accept a transposed
            # layout with the same element count.
            assert up.size(0) == heads * (config.qk_head_dim + config.v_head_dim)
            assert up.size(1) == rank
            up = up.view(heads, config.qk_head_dim + config.v_head_dim, rank)
            return up[:, :config.qk_head_dim, :], up[:, config.qk_head_dim:, :]
        k_up = _absorbed_projection_weight(self.linear_k_up_proj)
        v_up = _absorbed_projection_weight(self.linear_v_up_proj)
        assert k_up.size(0) == heads * config.qk_head_dim and k_up.size(1) == rank
        assert v_up.size(0) == heads * config.v_head_dim and v_up.size(1) == rank
        return (k_up.view(heads, config.qk_head_dim, rank), v_up.view(heads, config.v_head_dim, rank))

    AbsorbedMLASelfAttention._get_kv_up_weights = _get_kv_up_weights
    AbsorbedMLASelfAttention._mcore_lora_patched = True


def _patch_mamba_mixer_lora():
    """Make MambaMixer.sharded_state_dict LoRA-aware for ``in_proj``.

    Upstream hard-reads ``{prefix}in_proj.weight``; a LoRA wrapper publishes
    ``in_proj.base_layer.weight`` instead, so the save raises KeyError. Mirrors the GDN
    ``base_layer`` fallback in patches/megatron_glm53_dev.patch. ``out_proj`` already goes
    through the generic ``sharded_state_dict_default`` path and needs no fallback.
    """
    try:
        from megatron.core.ssm.mamba_mixer import MambaMixer, _split_tensor_factory
    except ImportError:  # Megatron without the SSM mixer: nothing to patch.
        return
    if getattr(MambaMixer, '_mcore_lora_patched', False):
        return
    origin = MambaMixer.sharded_state_dict

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        in_proj = self.in_proj
        if not isinstance(in_proj, BaseTunerLayer):
            return origin(self, prefix, sharded_offsets, metadata)
        # Expose the frozen base under the plain key so upstream's hard read and conv1d split
        # succeed, then re-key in_proj under base_layer and merge the adapter tensors.
        self.in_proj = in_proj.base_layer
        try:
            sd = origin(self, prefix, sharded_offsets, metadata)
        finally:
            self.in_proj = in_proj
        sd.pop(f'{prefix}in_proj.weight', None)
        wrapper_sd = in_proj.sharded_state_dict(f'{prefix}in_proj.', sharded_offsets, metadata)
        base_key = f'{prefix}in_proj.base_layer.weight'
        if base_key in wrapper_sd:
            wrapper_sd[base_key] = _split_tensor_factory(
                wrapper_sd[base_key],
                [
                    self.d_inner_local_tp,
                    self.d_inner_local_tp,
                    self.ngroups_local_tp * self.d_state,
                    self.ngroups_local_tp * self.d_state,
                    self.nheads_local_tp,
                ],
                ['z', 'x', 'B', 'C', 'dt'],
                0,
            )
        sd.update(wrapper_sd)
        return sd

    MambaMixer.sharded_state_dict = sharded_state_dict
    MambaMixer._mcore_lora_patched = True


def apply_patch():
    _patch_flash_attn()
    _patch_fla()
    _patch_transformer_engine()
    # patch peft
    try:
        _patch_peft_BaseTuner()
        _patch_peft_ModulesToSaveWrapper()
    except Exception:
        logger.warning('Failed to patch peft.')
    # patch module
    _patch_TEGroupedLinear()
    _patch_TELinear()
    _patch_mrope()
    _patch_moe_expert_bias_padding_mask()
    _patch_absorbed_mla_lora()
    _patch_mamba_mixer_lora()
    if _HAVE_TE:
        # tuners/lora.py imports transformer_engine at module scope, so it cannot load without TE.
        from mcore_bridge import tuners  # apply patch
