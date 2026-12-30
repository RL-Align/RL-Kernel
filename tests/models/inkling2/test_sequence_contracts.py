# SPDX-License-Identifier: Apache-2.0
"""INK-23, INK-34 and INK-71 sequence contract tests."""

from collections import Counter

import pytest
import torch

from rl_engine.models.inkling2.loop_schedule import inkling2_mini_visits
from rl_engine.models.inkling2.sequence_contracts import (
    ChunkRange,
    LongContextPlan,
    SequenceContractError,
    backward_recompute_order,
    build_recompute_schedule,
    causal_position_mask,
    chunked_prefill_ranges,
    decode_position_ids,
    pack_rows,
    recompute_forward,
    unpack_rows,
    validate_unrelated_row_invariance,
)


def test_chunked_prefill_and_cached_decode_positions():
    assert chunked_prefill_ranges(10, 4) == (ChunkRange(0, 4), ChunkRange(4, 8), ChunkRange(8, 10))
    cache_lengths = torch.tensor([0, 7, 12])
    assert torch.equal(decode_position_ids(cache_lengths), cache_lengths[:, None])
    assert torch.equal(
        decode_position_ids(cache_lengths, step=2),
        torch.tensor([[0, 1], [7, 8], [12, 13]]),
    )


def test_packing_round_trip_and_unrelated_row_invariance():
    rows = (torch.arange(6).reshape(3, 2), torch.arange(8, 12).reshape(2, 2))
    packed = pack_rows(rows)
    assert torch.equal(packed.offsets, torch.tensor([0, 3, 5]))
    assert torch.equal(packed.row_ids, torch.tensor([0, 0, 0, 1, 1]))
    assert torch.equal(packed.position_ids, torch.tensor([0, 1, 2, 0, 1]))
    unpacked = unpack_rows(packed)
    for actual, expected in zip(unpacked, rows, strict=True):
        assert torch.equal(actual, expected)
    reference = torch.stack((torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])))
    changed = reference.clone()
    changed[1] += 5
    validate_unrelated_row_invariance(reference, changed, row=1)


def test_causal_and_local_position_masks():
    query = torch.tensor([[0, 1, 4]])
    key = torch.tensor([[0, 1, 2, 4]])
    causal = causal_position_mask(query, key)
    local = causal_position_mask(query, key, window=2)
    assert torch.equal(
        causal,
        torch.tensor(
            [[[True, False, False, False], [True, True, False, False], [True, True, True, True]]]
        ),
    )
    assert torch.equal(
        local,
        torch.tensor(
            [[[True, False, False, False], [True, True, False, False], [False, False, False, True]]]
        ),
    )


def test_recompute_preserves_forward_and_backward():
    x = torch.randn(5, 7, requires_grad=True)
    weight = torch.randn(7, 3, requires_grad=True)
    output = recompute_forward(lambda value, matrix: torch.tanh(value @ matrix), x, weight)
    reference = torch.tanh(x @ weight)
    gradient = torch.randn_like(output)
    actual = torch.autograd.grad(output, (x, weight), gradient)
    expected = torch.autograd.grad(reference, (x, weight), gradient)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right)


def test_recompute_schedule_matches_the_released_loop_schedule():
    """INK-23: only core layers 6-17 repeat; prelude 0-5 and coda 18-23 run once."""
    schedule = build_recompute_schedule()
    visits = inkling2_mini_visits()
    assert len(schedule) == len(visits) == 48
    for entry, visit in zip(schedule, visits, strict=True):
        assert (entry.physical_layer, entry.pass_index, entry.logical_visit, entry.phase) == (
            visit.physical_layer,
            visit.pass_index,
            visit.logical_index,
            visit.phase,
        )
    counts = Counter(entry.physical_layer for entry in schedule)
    assert {layer: counts[layer] for layer in range(24)} == {
        layer: 3 if 6 <= layer < 18 else 1 for layer in range(24)
    }
    assert [entry.physical_layer for entry in schedule[:8]] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert schedule[18].physical_layer == 6 and schedule[18].pass_index == 1
    assert [entry.physical_layer for entry in schedule[-6:]] == list(range(18, 24))
    assert all(entry.pass_index is None for entry in schedule[:6] + schedule[-6:])


def test_recompute_schedule_small_loop_and_backward_order():
    schedule = build_recompute_schedule(
        prelude_layers=1, core_layers=2, coda_layers=1, repeated_passes=3
    )
    assert [
        (entry.physical_layer, entry.pass_index, entry.logical_visit) for entry in schedule
    ] == [
        (0, None, 0),
        (1, 0, 1),
        (2, 0, 2),
        (1, 1, 3),
        (2, 1, 4),
        (1, 2, 5),
        (2, 2, 6),
        (3, None, 7),
    ]
    backward = backward_recompute_order(schedule)
    assert [entry.logical_visit for entry in backward] == list(range(7, -1, -1))
    assert [entry.pass_index for entry in backward if entry.physical_layer == 1] == [2, 1, 0]
    with pytest.raises(SequenceContractError):
        backward_recompute_order(schedule[1:])
    with pytest.raises(SequenceContractError):
        build_recompute_schedule(core_layers=0)


def test_long_context_plan_and_relative_clipping():
    plan = LongContextPlan()
    plan.validate(4096)
    plan.validate(1048576)
    query = torch.tensor([[0, 2000]])
    key = torch.tensor([[0, 3000]])
    assert torch.equal(
        plan.clipped_relative_positions(query, key), torch.tensor([[[0, -1024], [1024, -1000]]])
    )
    with pytest.raises(SequenceContractError, match="outside"):
        plan.validate(8192)


def test_invalid_sequence_metadata_fails_closed():
    with pytest.raises(SequenceContractError, match="positive"):
        chunked_prefill_ranges(0, 4)
    with pytest.raises(SequenceContractError, match="nonempty"):
        decode_position_ids(torch.empty(0, dtype=torch.int64))
