# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from mcore_bridge.model.modules.glm_loop_layout import (build_slot_table, index_pattern, pattern_for_slots,
                                                        resolve_layout)


def _real_indexer_types(num_layers: int = 78):
    return ['full' if i < 3 or i % 4 == 2 else 'shared' for i in range(num_layers)]


def test_real_layout_properties():
    layout = resolve_layout(26, 28, 2, 24)
    assert layout.physical_layers == 78
    assert layout.effective_layers == 106
    assert layout.first_cycle_start == 26
    assert layout.first_loop_end == 54
    assert layout.first_coda_slot == 82
    assert layout.coda_shift == 28
    assert layout.cycle_starts == (26, 54)
    assert layout.region_boundaries == (26, 54, 82)
    assert layout.physical(0) == 0
    assert layout.physical(26) == 26
    assert layout.physical(53) == 53
    assert layout.physical(54) == 26
    assert layout.physical(81) == 53
    assert layout.physical(82) == 54
    assert layout.physical(105) == 77
    assert layout.cycle(25) == -1 and layout.cycle(26) == 0 and layout.cycle(54) == 1 and layout.cycle(82) == -1
    assert layout.alias_source(26) is None and layout.alias_source(54) == 26 and layout.alias_source(81) == 53


def test_real_slot_table_groups_and_aliases():
    layout = resolve_layout(26, 28, 2, 24)
    indexer_types = _real_indexer_types()
    slots = build_slot_table(indexer_types, layout)
    assert len(slots) == 106
    assert [s.index for s in slots] == list(range(106))

    # Prelude/coda map straight through; loop cycles alias onto cycle 0.
    assert all(slots[i].physical == i and slots[i].cycle == -1 for i in range(26))
    assert all(slots[54 + j].physical == 26 + j and slots[54 + j].cycle == 1 for j in range(28))
    assert all(slots[82 + j].physical == 54 + j and slots[82 + j].cycle == -1 for j in range(24))

    # Later-cycle slots reuse their paired cycle-0 group and never run the indexer.
    for j in range(28):
        later, first = slots[54 + j], slots[26 + j]
        assert later.prefix_source == first.index
        assert later.group == first.group
        assert later.is_later and not later.runs_indexer

    # Anchors open a new group; shared slots inherit the open group.
    expected_pattern = index_pattern(indexer_types, layout)
    assert len(expected_pattern) == 106
    assert pattern_for_slots(slots) == expected_pattern
    last_group = None
    for slot in slots:
        if slot.runs_indexer:
            assert slot.group >= 0 and slot.group != last_group
            last_group = slot.group
        assert slot.group >= 0


def test_coda_resumes_cycle_zero_group_when_shared():
    layout = resolve_layout(1, 2, 2, 1)
    slots = build_slot_table(['full', 'full', 'shared', 'shared'], layout)
    assert [s.runs_indexer for s in slots] == [True, True, False, False, False, False]
    # Slot 5 is the coda (physical 3) and is shared: it continues the last cycle-0 loop group.
    assert slots[5].physical == 3 and slots[5].cycle == -1
    assert slots[5].group == slots[2].group
    assert slots[2].group == slots[1].group


def test_layout_and_pattern_validation():
    with pytest.raises(ValueError):
        resolve_layout(0, 0, 2, 0)
    with pytest.raises(ValueError):
        resolve_layout(0, 1, 1, 0)
    layout = resolve_layout(1, 2, 2, 1)
    with pytest.raises(ValueError, match='every physical layer'):
        index_pattern(['full', 'full', 'shared'], layout)
