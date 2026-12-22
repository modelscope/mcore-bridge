# Copyright (c) ModelScope Contributors. All rights reserved.
"""Mask-aware MoE routing replay for the mcore-bridge ``TopKRouter``: subclasses mcore's
``RouterReplay`` to blend replayed and native routes per token via ``replay_mask``.
With ``replay_mask=None`` it behaves exactly like mcore's built-in whole-sequence replay."""
import inspect
import torch
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from typing import Callable, List, Optional, Tuple

_SUPPORTS_MTP_TAG = 'is_mtp_layer' in inspect.signature(RouterReplay.__init__).parameters


class MaskedRouterReplay(RouterReplay):
    """mcore ``RouterReplay`` extended with a per-token ``replay_mask`` for selective replay.

    Instances register themselves in ``RouterReplay.global_router_replay_instances`` via the base
    ``__init__``, so every static driver method mcore/twinkle already uses (``set_global_router_
    replay_action`` / ``get_recorded_data`` / ``clear_global_indices`` ...) keeps working on them.
    """

    def __init__(self, is_mtp_layer: bool = False):
        # appends self to RouterReplay.global_router_replay_instances
        if _SUPPORTS_MTP_TAG:
            super().__init__(is_mtp_layer=is_mtp_layer)
        else:
            super().__init__()
        # Per-token mask selecting which tokens replay their recorded routing (True) versus recompute
        # natively (False). Mirrored into a backward FIFO so activation recompute pops index+mask pairs.
        self.target_replay_mask: Optional[torch.Tensor] = None
        self.replay_backward_mask_list: List[Optional[torch.Tensor]] = []

    def set_target_indices(self, topk_indices: torch.Tensor, replay_mask: Optional[torch.Tensor] = None):
        """Store the replay target plus its per-token mask: mirror ``replay_mask`` into
        ``replay_backward_mask_list`` at the same FIFO position so REPLAY_BACKWARD pops
        indices and masks as a pair.
        """
        super().set_target_indices(topk_indices)
        self.target_replay_mask = replay_mask
        self.replay_backward_mask_list.append(replay_mask)

    def clear_indices(self):
        super().clear_indices()
        self.target_replay_mask = None
        self.replay_backward_mask_list = []

    @staticmethod
    def set_replay_data(all_layers_topk_indices: List[torch.Tensor], replay_mask: Optional[torch.Tensor] = None):
        """Distribute each layer's target indices with the shared per-token ``replay_mask``
        (one mask serves every layer of the microbatch). ``replay_mask=None`` degrades to
        mcore's whole-sequence behavior.
        """
        instances = RouterReplay.global_router_replay_instances
        if len(all_layers_topk_indices) != len(instances):
            raise ValueError(f'The number of replay tensors ({len(all_layers_topk_indices)}) '
                             f'does not match instances ({len(instances)}).')
        for i, router_instance in enumerate(instances):
            router_instance.set_target_indices(all_layers_topk_indices[i], replay_mask)

    def get_replay_topk(
        self,
        scores: torch.Tensor,
        topk: int,
        num_groups: Optional[int] = None,
        group_topk: Optional[int] = None,
        default_compute_topk: Callable[[torch.Tensor, int, Optional[int], Optional[int]], Tuple[torch.Tensor,
                                                                                                torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-k with replay actions, blending replayed and native routes per token under a mask.
        Signature is identical to the base so mcore calls it unchanged; masked-in rows take the
        replayed indices, masked-out rows freshly computed native ones.
        """
        action = self.router_replay_action
        if action == RouterReplayAction.RECORD:
            probs, top_indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
            self.record_indices(top_indices)
            return probs, top_indices
        call_topk_idx = getattr(self, 'call_topk_idx', None)
        if (call_topk_idx is not None
                and action in (RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.REPLAY_BACKWARD)):
            top_indices = call_topk_idx.to(scores.device)
            return scores.gather(1, top_indices), top_indices
        if action == RouterReplayAction.REPLAY_FORWARD:
            top_indices, replay_mask = self.target_topk_idx, self.target_replay_mask
        elif action == RouterReplayAction.REPLAY_BACKWARD:
            top_indices = self.replay_backward_list.pop(0)
            replay_mask = self.replay_backward_mask_list.pop(0)
        else:
            return default_compute_topk(scores, topk, num_groups, group_topk)

        if top_indices is None:
            # Nothing to replay for this step (e.g. a layer with no recorded routing): recompute
            # natively rather than crash -- matches the base engine's tolerance for a missing target.
            return default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)

        top_indices = top_indices.to(scores.device)
        if replay_mask is not None:
            _, native_indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
            replay_mask = replay_mask.to(scores.device)
            if top_indices.shape != native_indices.shape or replay_mask.numel() != scores.shape[0]:
                raise RuntimeError('Router replay tensors are not aligned: '
                                   f'scores={tuple(scores.shape)}, targets={tuple(top_indices.shape)}, '
                                   f'native={tuple(native_indices.shape)}, mask={tuple(replay_mask.shape)}')
            top_indices = torch.where(replay_mask.bool().unsqueeze(-1), top_indices, native_indices)
        probs = scores.gather(1, top_indices)
        return probs, top_indices
