# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM LoopLM slot layout as pure functions (no torch / device state).

A ``glm_loop`` checkpoint stores ``P + L + C`` physical decoder layers that run as
``P + K * L + C`` effective slots:

* prelude slots ``0 .. P-1``          -> physical ``0 .. P-1``
* loop cycle ``k`` slots              -> physical ``P .. P+L-1`` (weights shared)
* coda slots ``P+K*L .. P+K*L+C-1``   -> physical ``P+L .. P+L+C-1``

Top-k index groups: an F slot opens a group, S slots join the current group, a
later-cycle slot joins its paired cycle-0 slot's group, and the coda resumes the
group cycle 0 ended with.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class GlmLoopLayout:
    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers + self.coda_layers

    @property
    def first_cycle_start(self) -> int:
        return self.prelude_layers

    @property
    def first_loop_end(self) -> int:
        return self.prelude_layers + self.loop_layers

    @property
    def first_coda_slot(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers

    @property
    def coda_shift(self) -> int:
        return (self.cycles - 1) * self.loop_layers

    @property
    def cycle_starts(self) -> Tuple[int, ...]:
        return tuple(self.prelude_layers + c * self.loop_layers for c in range(self.cycles))

    @property
    def region_boundaries(self) -> Tuple[int, ...]:
        return self.cycle_starts + (self.first_coda_slot, )

    def physical(self, slot: int) -> int:
        prelude, loop = self.prelude_layers, self.loop_layers
        if slot < prelude:
            return slot
        if slot < self.first_coda_slot:
            return prelude + (slot - prelude) % loop
        return slot - self.coda_shift

    def cycle(self, slot: int) -> int:
        """Loop cycle of ``slot``; -1 outside the loop."""
        if self.first_cycle_start <= slot < self.first_coda_slot:
            return (slot - self.first_cycle_start) // self.loop_layers
        return -1

    def alias_source(self, slot: int) -> Optional[int]:
        """Paired cycle-0 slot of a later-cycle slot."""
        if self.cycle(slot) > 0:
            return self.prelude_layers + (slot - self.prelude_layers) % self.loop_layers
        return None


@dataclass(frozen=True)
class GlmLoopSlot:
    index: int
    physical: int
    cycle: int  # -1 prelude/coda
    runs_indexer: bool  # this slot computes (and owns) its group's top-k
    group: int
    prefix_source: Optional[int]  # later cycles: cycle-0 slot whose KV is the prefix bank

    @property
    def is_later(self) -> bool:
        return self.prefix_source is not None


def resolve_layout(prelude_layers: int, loop_layers: int, cycles: int, coda_layers: int) -> GlmLoopLayout:
    if not (prelude_layers >= 0 and loop_layers > 0 and cycles >= 2 and coda_layers >= 0):
        raise ValueError(f'invalid GLM Loop layout P={prelude_layers} L={loop_layers} K={cycles} C={coda_layers}')
    return GlmLoopLayout(prelude_layers, loop_layers, cycles, coda_layers)


def resolve_glm_loop_layout(config) -> GlmLoopLayout:
    return resolve_layout(
        config.glm_loop_prelude_layers,
        config.glm_loop_layers,
        config.glm_loop_cycles,
        config.glm_loop_coda_layers,
    )


def index_pattern(indexer_types: Sequence[str], layout: GlmLoopLayout) -> str:
    """Per-effective-slot F/S pattern: cycle 0's loop pattern is repeated with S for later cycles."""
    physical = ''.join('F' if kind == 'full' else 'S' for kind in indexer_types)
    if len(physical) != layout.physical_layers:
        raise ValueError('indexer_types must list every physical layer')
    end = layout.first_loop_end
    return physical[:end] + 'S' * layout.coda_shift + physical[end:]


def build_slot_table(indexer_types: Sequence[str], layout: GlmLoopLayout) -> Tuple[GlmLoopSlot, ...]:
    pattern = index_pattern(indexer_types, layout)
    slots = []
    group_of = {}
    current = None
    groups = 0
    for s in range(layout.effective_layers):
        src = layout.alias_source(s)
        if src is not None:
            group_of[s] = group_of[src]
            slots.append(GlmLoopSlot(s, layout.physical(s), layout.cycle(s), False, group_of[s], src))
            continue
        if s == layout.first_coda_slot and layout.first_loop_end - 1 in group_of:
            current = group_of[layout.first_loop_end - 1]
        anchor = pattern[s] == 'F'
        if anchor:
            current = groups
            groups += 1
        if current is None:
            raise ValueError(f'slot {s} reads top-k before any indexer slot')
        group_of[s] = current
        slots.append(GlmLoopSlot(s, layout.physical(s), layout.cycle(s), anchor, current, None))
    return tuple(slots)


def pattern_for_slots(slots: Sequence[GlmLoopSlot]) -> str:
    """Per-slot F/S string: a slot that runs the indexer is F, everything else reads a shared top-k."""
    return ''.join('F' if slot.runs_indexer else 'S' for slot in slots)
