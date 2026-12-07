# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from contextlib import contextmanager
from functools import partial
from megatron.core.extensions.transformer_engine import TEFusedMLP
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (gather_from_sequence_parallel_region,
                                                    scatter_to_sequence_parallel_region)
from megatron.core.transformer.enums import CudaGraphScope
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer as McoreTransformerLayer
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules, get_transformer_layer_offset
from megatron.core.utils import get_pg_rank, make_viewless_tensor
from typing import Optional

from mcore_bridge.utils import get_logger, split_cp_inputs

logger = get_logger()


def _mlp_needs_custom_build(mlp_spec):
    """Whether the MLP spec is a mcore-bridge-specific class that upstream's TransformerLayer
    __init__ cannot build. Upstream constructs the MLP by exact-type matching MLP/MoELayer/
    TEGroupedMLP/... and passing pg_collection/is_mtp_layer, whereas these subclasses take
    tp_group/layer_number; only glm4 / gemma4 use them, so everything else is delegated upstream.
    """
    if mlp_spec is None:
        return False
    from mcore_bridge.model.gpts.glm4 import Glm4MLP
    from mcore_bridge.model.mm_gpts.gemma4 import Gemma4MLP, Gemma4MoELayer
    module = mlp_spec.module if isinstance(mlp_spec, ModuleSpec) else getattr(mlp_spec, 'func', None)
    module = getattr(module, '__self__', module)  # unwrap a bound classmethod (as_mlp_submodule)
    return isinstance(module, type) and issubclass(module, (Glm4MLP, Gemma4MLP, Gemma4MoELayer))


class TransformerLayer(McoreTransformerLayer):

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        is_mtp_layer: bool = False,
        add_layer_offset: bool = True,
        pp_layer_offset: Optional[int] = None,
        **kwargs,
    ):
        # Upstream accepts is_mtp_layer/add_layer_offset/pp_layer_offset since 0.17, so every
        # supported release delegates; only the bridge-specific MLPs need the forked body.
        if not _mlp_needs_custom_build(getattr(submodules, 'mlp', None)):
            init_kwargs = dict(
                layer_number=layer_number,
                hidden_dropout=hidden_dropout,
                pg_collection=pg_collection,
                vp_stage=vp_stage,
                is_mtp_layer=is_mtp_layer,
                add_layer_offset=add_layer_offset,
                pp_layer_offset=pp_layer_offset,
                **kwargs)
            params = inspect.signature(McoreTransformerLayer.__init__).parameters
            if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                init_kwargs = {k: v for k, v in init_kwargs.items() if k in params}
            super().__init__(config, submodules, **init_kwargs)
            return
        # Forked body for bridge-specific MLP subclasses.
        self.submodules_config = submodules
        # mcore main: GraphableMegatronModule.__init__ may build a local CUDA-graph manager that
        # reads is_moe_layer, so dense layers need the default before super().__init__ runs (an
        # MoETransformerLayer sets it True beforehand). Mirrors upstream; a no-op on mcore dev.
        self.is_moe_layer = getattr(self, 'is_moe_layer', False)
        super(McoreTransformerLayer, self).__init__(config=config, vp_stage=vp_stage)

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp

        # MTP inner layers use their own layer numbering (starting from 1 within each MTP depth),
        # so they should NOT add the decoder layer offset. The router.py handles MTP layer
        # numbering separately by adding config.num_layers to distinguish MTP layers from decoder
        # layers in the aux loss tracker.
        #
        # When add_layer_offset is False, the caller has already included the correct offset
        # in layer_number (e.g. when using --hybrid-layer-pattern with fVPP).
        if is_mtp_layer or not add_layer_offset:
            self.layer_number = layer_number
        else:
            self.layer_number = layer_number + get_transformer_layer_offset(self.config, vp_stage,
                                                                            get_pg_rank(pg_collection.pp))
        self.hidden_dropout = config.hidden_dropout if hidden_dropout is None else hidden_dropout
        self.is_mtp_layer = is_mtp_layer

        # This mirrors the upstream composition point. It has to be built here, and unconditionally
        # set to None otherwise, because the inherited `_forward_attention` reads `self.engram` on
        # every layer -- this `__init__` replaces upstream's rather than extending it, so anything
        # the inherited forward relies on has to be set up here too. `getattr` keeps this working
        # against a Megatron-Core whose submodules predate the Engram composition point.
        self.engram = None
        engram_submodule = getattr(submodules, 'engram', IdentityOp)
        if engram_submodule is not IdentityOp and not is_mtp_layer:
            # MTP layers use their own local layer numbering, which would collide with the
            # decoder's global Engram layer IDs; Engram never attaches to MTP layers.
            if not isinstance(engram_submodule, ModuleSpec):
                raise TypeError('The Engram composition point must be a ModuleSpec or IdentityOp.')
            engram_config = engram_submodule.params.get('engram_config')
            if engram_config is None:
                raise ValueError('The Engram ModuleSpec must provide engram_config.')
            if self.layer_number in engram_config.layer_ids:
                self.engram = build_module(
                    engram_submodule,
                    config=self.config,
                    layer_number=self.layer_number,
                    pg_collection=pg_collection,
                )

        # [Module 1: Input Layernorm] Optional Layernorm on the input data
        # TODO: add pytorch only layernorm
        self.input_layernorm = submodules.input_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        # mcore main's _run_input_layernorm / _run_pre_*_layernorm read these residual flags;
        # mirror upstream so the forked __init__ stays compatible. All are no-ops on mcore dev.
        self._input_layernorm_returns_residual = getattr(self.input_layernorm, 'returns_residual', False)

        attention_optional_kwargs = {}
        if config.context_parallel_size > 1 and config.cp_comm_type is not None:
            if isinstance(config.cp_comm_type, list):
                # layer_number is 1-indexed, so we need to subtract 1 to get the correct index
                attention_optional_kwargs['cp_comm_type'] = config.cp_comm_type[self.layer_number - 1]
            else:
                attention_optional_kwargs['cp_comm_type'] = config.cp_comm_type

        attention_optional_kwargs['pg_collection'] = pg_collection
        if pp_layer_offset is not None:
            attention_optional_kwargs['pp_layer_offset'] = pp_layer_offset

        # [Module 2: SelfAttention]
        self.self_attention = build_module(
            submodules.self_attention,
            config=self.config,
            layer_number=self.layer_number,
            **attention_optional_kwargs,
        )

        # [Module 3: BiasDropoutFusion]
        self.self_attn_bda = build_module(submodules.self_attn_bda)

        # [Module 4: Post SelfAttention] Optional Layernorm after self-attn
        self.pre_cross_attn_layernorm = submodules.pre_cross_attn_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self._pre_cross_attn_layernorm_returns_residual = getattr(self.pre_cross_attn_layernorm, 'returns_residual',
                                                                  False)

        # [Module 5: CrossAttention]
        self.cross_attention = build_module(
            submodules.cross_attention,
            config=self.config,
            layer_number=self.layer_number,
            **attention_optional_kwargs,
        )

        # [Module 6: BiasDropoutFusion]
        self.cross_attn_bda = build_module(submodules.cross_attn_bda, config=self.config)

        # [Module 7: Pre MLP] Optional Layernorm before MLP
        self.pre_mlp_layernorm = submodules.pre_mlp_layernorm(
            config=self.config,
            hidden_size=self.config.hidden_size,
            eps=self.config.layernorm_epsilon,
        )
        self._pre_mlp_layernorm_returns_residual = getattr(self.pre_mlp_layernorm, 'returns_residual', False)

        # [Module 8: MLP block]
        self.mlp = self._build_mlp(submodules.mlp)
        # [Module 9: BiasDropoutFusion]
        self.mlp_bda = build_module(submodules.mlp_bda)
        self.is_moe_layer = isinstance(self.mlp, MoELayer)

        # mcore 0.20's forward reads these; the forked __init__ replaces upstream's, so it must set them
        # too. 0.18/0.19 never read them, so no version guard is needed.
        self.mhc_checkpoint_input_layernorm = not isinstance(self.input_layernorm, IdentityOp)
        self.mhc_checkpoint_pre_mlp_layernorm = not isinstance(self.pre_mlp_layernorm, IdentityOp)
        self._padding_mask_shape_seen = None
        self._cuda_graph_padding_mask_shape = None

        self.recompute_input_layernorm = False
        self.recompute_pre_mlp_layernorm = False
        self.recompute_mlp = False
        if self.config.recompute_granularity == 'selective':
            assert self.config.recompute_modules is not None
            if 'layernorm' in self.config.recompute_modules:
                if not isinstance(self.input_layernorm, IdentityOp):
                    self.recompute_input_layernorm = True
                    if self.config.fp8 or self.config.fp4:
                        self.self_attention.set_for_recompute_input_layernorm()

                def can_recompute_pre_mlp_layernorm_for_cudagraph():
                    if (not self.is_moe_layer or CudaGraphScope.moe_router not in self.config.cuda_graph_scope
                            or self.config.cuda_graph_impl == 'local'):
                        # Not a MoE layer, or not capturing the router part.
                        return True
                    if (self.config.moe_shared_expert_intermediate_size is not None
                            and self.config.moe_shared_expert_overlap):
                        # If shared expert overlap is used, we cannot make the pre-mlp layernorm
                        # recomputation, because the shared expert takes the layernorm output as
                        # input, and it is outside of the CUDA graph scope.
                        logger.warning(
                            'pre_mlp_layernorm recompute is not supported with moe router '
                            'cudagraph + shared expert overlap. Disabling pre_mlp_layernorm '
                            'recompute.', )
                        return False
                    if CudaGraphScope.moe_preprocess in self.config.cuda_graph_scope and (
                            self.config.moe_token_dispatcher_type == 'alltoall' or self.config.moe_latent_size):
                        # Only when capturing the preprocess part and using alltoall token
                        # dispatcher or latent MoE can we make the pre-mlp layernorm recomputation.
                        # Because in other cases the layernorm output returns directly as one of the
                        # outputs of the cudagraph, which will be allocated a static buffer, thus
                        # not able to be released.
                        return True
                    logger.warning(
                        'pre_mlp_layernorm recompute is only supported with moe router + '
                        'preprocess cudagraph will alltoall token dispatcher or latent MoE. '
                        'Disabling pre_mlp_layernorm recompute.', )
                    return False

                if (not isinstance(self.pre_mlp_layernorm, IdentityOp)
                        and can_recompute_pre_mlp_layernorm_for_cudagraph()):
                    self.recompute_pre_mlp_layernorm = True
                    if self.config.fp8 or self.config.fp4:
                        if isinstance(self.mlp, MoELayer):
                            self.mlp.set_for_recompute_pre_mlp_layernorm()
                        else:
                            from megatron.core.extensions.transformer_engine import set_save_original_input

                            set_save_original_input(self.mlp.linear_fc1)
            if 'mlp' in self.config.recompute_modules:
                if not self.is_moe_layer:
                    self.recompute_mlp = True
        if hasattr(self, '_set_offload_modules'):
            from megatron.core.transformer.transformer_layer import _get_offloading_interface
            self._set_offload_modules()
            self.off_interface = _get_offloading_interface()
            self.mlp_norm_manager = None
        else:
            if hasattr(self.config, 'fine_grained_activation_offloading'):
                self.offload_attn_norm = (
                    self.config.fine_grained_activation_offloading and 'attn_norm' in self.config.offload_modules
                    and not isinstance(self.input_layernorm, IdentityOp))
                self.offload_mlp_norm = (
                    self.config.fine_grained_activation_offloading and 'mlp_norm' in self.config.offload_modules
                    and not isinstance(self.pre_mlp_layernorm, IdentityOp))

        # @jcasper how should we handle nvfuser?
        # Set bias+dropout+add fusion grad_enable execution handler.
        # TORCH_MAJOR = int(torch.__version__.split('.')[0])
        # TORCH_MINOR = int(torch.__version__.split('.')[1])
        # use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        # self.bias_dropout_add_exec_handler = nullcontext if use_nvfuser else torch.enable_grad
        self.bias_dropout_add_exec_handler = torch.enable_grad
        # mcore main's _apply_mlp_bda_step consults this to honor legacy _forward_post_mlp
        # overrides; mcore-bridge defines none, so None is correct. No-op on mcore dev.
        self._legacy_forward_post_mlp = None

    @contextmanager
    def _patch_apply_rotary_pos_emb(self):
        if self.config.apply_rope_fusion:
            yield
            return

        _origin_apply_rotary_pos_emb_bshd = rope_utils._apply_rotary_pos_emb_bshd

        def _apply_rotary_pos_emb_bshd(
            t: torch.Tensor,
            freqs: torch.Tensor,
            rotary_interleaved: bool = False,
            mla_rotary_interleaved: Optional[bool] = None,
            multi_latent_attention: Optional[bool] = None,
            mscale: float = 1.0,
            inverse: bool = False,
            mla_output_remove_interleaving: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            """Apply rotary positional embedding to input tensor T.

            check https://kexue.fm/archives/8265 for detailed formulas

            Args:
                t (Tensor): Input tensor T is of shape [seq_length, ... , dim]
                freqs (Tensor): Rotary Positional embedding tensor freq is of shape [seq_length, ..., dim]

            Returns:
                Tensor: The input tensor after applying RoPE
            """
            mscale = self.config.attention_scaling
            rot_dim = freqs.shape[-1]

            # ideally t_pass is empty so rotary pos embedding is applied to all tensor t
            t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
            if multi_latent_attention is None:
                multi_latent_attention = self.config.multi_latent_attention
            if mla_rotary_interleaved is None:
                mla_rotary_interleaved = multi_latent_attention
            if mla_rotary_interleaved:
                x1 = t[..., 0::2]
                x2 = t[..., 1::2]
                t = torch.cat((x1, x2), dim=-1)

            # first part is cosine component
            # second part is sine component, need to change signs with _rotate_half method
            cos_ = (torch.cos(freqs) * mscale).to(t.dtype)
            sin_ = (torch.sin(freqs) * mscale).to(t.dtype)
            if inverse:
                sin_ = -sin_

            t = (t * cos_) + (rope_utils._rotate_half(t, rotary_interleaved) * sin_)
            # Fallback to original permutation
            # DSv4 applies rope on V and O, so we need to uninterleave the tensor.
            # The existing MLA code is safe because the dot product is permutation-invariant.
            if mla_rotary_interleaved and mla_output_remove_interleaving:
                x1, x2 = torch.chunk(t, 2, dim=-1)
                t = torch.stack((x1, x2), dim=-1).flatten(start_dim=-2)

            return torch.cat((t, t_pass), dim=-1)

        rope_utils._apply_rotary_pos_emb_bshd = _apply_rotary_pos_emb_bshd
        try:
            yield
        finally:
            rope_utils._apply_rotary_pos_emb_bshd = _origin_apply_rotary_pos_emb_bshd

    def _build_mlp(self, mlp_spec):
        pg_collection = self.pg_collection
        additional_mlp_kwargs = {}
        if isinstance(mlp_spec, partial):
            if 'layer_number' in inspect.signature(mlp_spec.func).parameters:
                additional_mlp_kwargs['layer_number'] = self.layer_number
            mlp = mlp_spec(
                config=self.config,
                pg_collection=pg_collection,
                is_mtp_layer=self.is_mtp_layer,
                **additional_mlp_kwargs)
        else:
            # import here to avoid circular import
            from mcore_bridge.model.gpts.glm4 import Glm4MLP
            from mcore_bridge.model.mm_gpts.gemma4 import Gemma4MLP, Gemma4MoELayer

            # MLP expects tp_group but MoELayer expects pg_collection to be passed in.
            # We can change MLP to accept pg_collection but it makes the logic implicit
            # The conditional below is to make the logic explicit
            # if smlp_spec is not a ModuleSpec,we dont have to handle passing additional kwargs
            if isinstance(mlp_spec, ModuleSpec):
                if mlp_spec.module in (MoELayer, Gemma4MoELayer, TEGroupedMLP, SequentialMLP):
                    additional_mlp_kwargs['pg_collection'] = pg_collection
                    # Pass is_mtp_layer flag to MoELayer to distinguish MTP MoE layers.
                    if mlp_spec.module == MoELayer and 'is_mtp_layer' in inspect.signature(MoELayer).parameters:
                        additional_mlp_kwargs['is_mtp_layer'] = self.is_mtp_layer
                elif mlp_spec.module in (MLP, Glm4MLP):
                    assert hasattr(pg_collection, 'tp'), 'TP process group is required for MLP in TransformerLayer'
                    additional_mlp_kwargs['tp_group'] = pg_collection.tp
                elif mlp_spec.module == Gemma4MLP:
                    additional_mlp_kwargs['layer_number'] = self.layer_number
                elif TEFusedMLP is not None and mlp_spec.module == TEFusedMLP:
                    assert hasattr(pg_collection,
                                   'tp'), 'TP process group is required for TEFusedMLP in TransformerLayer'
                    additional_mlp_kwargs['tp_group'] = pg_collection.tp
                else:
                    logger.warning_once(f'Unknown MLP type: {mlp_spec.module}. Using default kwargs.')
            mlp = build_module(mlp_spec, config=self.config, **additional_mlp_kwargs)
        if hasattr(mlp, 'set_layer_number'):
            mlp.set_layer_number(self.layer_number)
        return mlp

    def forward(self, *args, **kwargs):
        """
        Perform a forward pass through the transformer layer.

        This method calls the core computation of a transformer layer, including
        self-attention, cross-attention (if applicable), and feed-forward operations.
        """
        # The padding-free MLP gather path needs the same mask attention consumes.
        padding_mask = kwargs.pop('padding_mask', None)
        mlp_kwargs = {}
        if padding_mask is not None:
            kwargs['padding_mask'] = padding_mask
            mlp_kwargs['padding_mask'] = padding_mask
        with self._patch_apply_rotary_pos_emb():
            hidden_states, context = self._forward_attention(*args, **kwargs)
        # If padding_free is set, attention_mask does not exist.
        mlp_padding_free = self.config.mlp_padding_free and 'attention_mask' in kwargs
        mask = None
        enable_sp = self.config.sequence_parallel and self.config.tensor_model_parallel_size > 1
        pad_size = 0
        if mlp_padding_free and hidden_states.shape[1] > 1:
            if enable_sp:
                hidden_states = gather_from_sequence_parallel_region(hidden_states, tensor_parallel_output_grad=False)
            mlp_kwargs.pop('padding_mask', None)
            mask = ((~kwargs['attention_mask']).sum(dim=(1, 2)) > 0).t()
            if self.config.context_parallel_size > 1:
                mask = split_cp_inputs(mask, None, 0)
            hidden_states = hidden_states[mask][:, None]
            if enable_sp:
                tp_size = self.config.tensor_model_parallel_size
                num_tokens = hidden_states.shape[0]
                remainder = num_tokens % tp_size
                if remainder != 0:
                    pad_size = tp_size - remainder
                    hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, 0, 0, pad_size))
                hidden_states = scatter_to_sequence_parallel_region(hidden_states)
        output = self._forward_mlp(hidden_states, kwargs.get('inference_context', None), **mlp_kwargs)
        if mask is not None:
            if enable_sp:
                output = gather_from_sequence_parallel_region(output, tensor_parallel_output_grad=False)
                if pad_size > 0:
                    output = output[:-pad_size]
            new_output = output.new_zeros((*mask.shape, output.shape[-1]))
            new_output[mask] = output.squeeze(1)
            output = new_output
            if enable_sp:
                output = scatter_to_sequence_parallel_region(output)
        return output, context

    def _mlp_post_step(self, mlp_output_with_bias, residual, mlp_raw_output=None):
        """Upstream's post-MLP step: recompute discard, bda, mlp-norm offload commit, viewless wrap.

        Lives here so that subclasses forking ``_forward_mlp`` (gemma4) cannot drop it. mcore 0.18 has no
        ``mlp_norm_manager`` and commits through the static interface instead.
        """
        if mlp_raw_output is None:
            mlp_raw_output = mlp_output_with_bias[0]
        if self.recompute_pre_mlp_layernorm:
            self.pre_mlp_norm_checkpoint.discard_output_and_register_recompute(mlp_raw_output)

        # A fork never sets the fc2 residual, so the bda always runs (upstream skips it only for fused tp inference).
        hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(mlp_output_with_bias, residual,
                                                                                     self.hidden_dropout)

        manager = getattr(self, 'mlp_norm_manager', None)
        if manager is not None:
            hidden_states = manager.group_offload(hidden_states, forced_released_tensors=[residual])
            self.mlp_norm_manager = None
        elif self.offload_mlp_norm:
            from megatron.core.pipeline_parallel.fine_grained_activation_offload import \
                FineGrainedActivationOffloadingInterface
            hidden_states = FineGrainedActivationOffloadingInterface.group_commit(
                hidden_states, name='mlp_norm', forced_released_tensors=[residual])
        return make_viewless_tensor(inp=hidden_states, requires_grad=hidden_states.requires_grad, keep_graph=True)
