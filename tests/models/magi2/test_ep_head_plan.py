# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for MAGI-2 Preview expert-head ownership plan (RFC #1114 row 21)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.magi2.checkpoint_identity import (
    PREVIEW_MOE_NUM_EXPERTS,
    PREVIEW_MOE_NUM_HEADS,
)
from rl_engine.models.magi2.ep_head_plan import (
    EP_HEAD_PLAN_SCHEMA_VERSION,
    EP_SHARDED_SUFFIXES,
    build_ep_head_plan,
    classify_checkpoint_key,
    is_ep_sharded_key,
    validate_ep_head_plan,
)


def _unique_rank_inputs(
    ep_size: int, seq_len: int, num_heads: int, d_head: int
) -> list[torch.Tensor]:
    """Build deterministic tensors where every (src_rank, token, head, dim) is distinct."""
    inputs: list[torch.Tensor] = []
    for r in range(ep_size):
        s_idx = torch.arange(seq_len, dtype=torch.int64)[:, None, None]
        h_idx = torch.arange(num_heads, dtype=torch.int64)[None, :, None]
        d_idx = torch.arange(d_head, dtype=torch.int64)[None, None, :]
        val = r * 1_000_000 + s_idx * 10_000 + h_idx * 100 + d_idx
        inputs.append(val.to(torch.float32))
    return inputs


@pytest.mark.parametrize(
    ("ep_size", "expected_padded", "expected_pad", "expected_local"),
    [
        (1, 12, 0, 12),
        (2, 12, 0, 6),
        (4, 12, 0, 3),
        (8, 16, 4, 2),
    ],
)
def test_magi2_12_head_partitions(
    ep_size: int,
    expected_padded: int,
    expected_pad: int,
    expected_local: int,
) -> None:
    assert not torch.distributed.is_initialized()
    plan = build_ep_head_plan(ep_size=ep_size)
    assert plan.schema_version == EP_HEAD_PLAN_SCHEMA_VERSION
    assert plan.num_heads == PREVIEW_MOE_NUM_HEADS == 12
    assert plan.num_experts == PREVIEW_MOE_NUM_EXPERTS == 256
    assert plan.padded_num_heads == expected_padded
    assert plan.ep_pad_heads == expected_pad
    assert plan.local_num_heads == expected_local

    # Every real head is assigned exactly once.
    assigned = [h for r in plan.ranks for h in r.real_global_heads]
    assert sorted(assigned) == list(range(12))
    assert len(assigned) == 12

    for h in range(12):
        owner = plan.owner_of_head(h)
        assert not owner.is_dummy
        assert owner.global_head == h
        assert owner.checkpoint_head == h
        assert owner.expert_row_start == h * 256
        assert owner.expert_row_end == (h + 1) * 256

    # All dummy slots have zero checkpoint ownership.
    for slot_idx in range(12, expected_padded):
        slot = plan.slot_assignment(slot_idx)
        assert slot.is_dummy
        assert slot.global_head is None
        assert slot.checkpoint_head is None
        assert slot.expert_row_start is None
        assert slot.expert_row_end is None

    # Deterministic JSON round-trip.
    payload = json.dumps(plan.to_dict(), sort_keys=True)
    assert json.loads(payload)["ep_size"] == ep_size


def test_ep8_dummy_ranks_have_no_checkpoint_owner() -> None:
    plan = build_ep_head_plan(ep_size=8)
    for rank in range(6):
        info = plan.rank_ownership(rank)
        assert info.has_real_moe_heads is True
        assert info.real_global_heads == (2 * rank, 2 * rank + 1)
        assert info.dummy_padded_slots == ()
        assert info.checkpoint_expert_row_slice == (2 * rank * 256, (2 * rank + 2) * 256)
        assert info.local_valid_expert_rows == 512
        assert info.local_pad_expert_rows == 0

    for rank in (6, 7):
        info = plan.rank_ownership(rank)
        assert info.has_real_moe_heads is False
        assert info.real_global_heads == ()
        assert info.dummy_padded_slots == (2 * rank, 2 * rank + 1)
        assert plan.checkpoint_slice_for_rank(rank) is None
        assert info.local_valid_expert_rows == 0
        assert info.local_pad_expert_rows == 512


@pytest.mark.parametrize(
    ("num_heads", "ep_size", "expected_slices", "expected_dummies"),
    [
        # Partially dummy rank 1 (1 real head + 1 dummy slot) — Row 22 fixture.
        (3, 2, [(0, 512), (512, 768)], [(), (3,)]),
        # Fully dummy rank 3 (2 dummy slots) — Row 22 fixture.
        (6, 4, [(0, 512), (512, 1024), (1024, 1536), None], [(), (), (), (6, 7)]),
    ],
)
def test_reduced_head_dummy_slot_fixtures(
    num_heads: int,
    ep_size: int,
    expected_slices: list[tuple[int, int] | None],
    expected_dummies: list[tuple[int, ...]],
) -> None:
    plan = build_ep_head_plan(ep_size=ep_size, num_heads=num_heads, num_experts=256)
    assert [r.checkpoint_expert_row_slice for r in plan.ranks] == expected_slices
    assert [r.dummy_padded_slots for r in plan.ranks] == expected_dummies

    if num_heads == 3 and ep_size == 2:
        r1 = plan.rank_ownership(1)
        assert r1.has_real_moe_heads is True
        assert r1.local_valid_expert_rows == 256
        assert r1.local_pad_expert_rows == 256


@pytest.mark.parametrize(
    ("num_heads", "ep_size", "seq_len"),
    [
        (12, 1, 3),
        (12, 2, 3),
        (12, 4, 3),
        (12, 8, 2),
        (3, 2, 4),
        (6, 4, 2),
    ],
)
def test_dispatch_undispatch_round_trip_and_dummy_isolation(
    num_heads: int,
    ep_size: int,
    seq_len: int,
) -> None:
    d_head = 8
    plan = build_ep_head_plan(ep_size=ep_size, num_heads=num_heads, num_experts=256)
    inputs = _unique_rank_inputs(ep_size, seq_len, num_heads, d_head)
    dispatched = plan.simulate_dispatch(inputs)

    index_map = plan.build_dispatch_index_map(seq_len)
    for dst_rank, tensor in enumerate(dispatched):
        assert tensor.shape == (ep_size * seq_len, plan.local_num_heads, d_head)
        rank_info = plan.rank_ownership(dst_rank)
        entries = index_map[dst_rank]
        assert len(entries) == ep_size * seq_len * plan.local_num_heads
        for idx, (src_rank, src_tok, global_head) in enumerate(entries):
            dst_tok = idx // plan.local_num_heads
            local_slot = idx % plan.local_num_heads
            if global_head is None:
                assert rank_info.slots[local_slot].is_dummy
                assert torch.all(tensor[dst_tok, local_slot] == 0)
            else:
                assert not rank_info.slots[local_slot].is_dummy
                assert torch.equal(
                    tensor[dst_tok, local_slot],
                    inputs[src_rank][src_tok, global_head],
                )

    # Corrupt every dummy slot with NaN / sentinel values and confirm zero leak on restore.
    contaminated = []
    for dst_rank, tensor in enumerate(dispatched):
        copy = tensor.clone()
        rank_info = plan.rank_ownership(dst_rank)
        for local_slot, slot in enumerate(rank_info.slots):
            if slot.is_dummy:
                copy[:, local_slot, :] = float("nan")
        contaminated.append(copy)

    restored = plan.simulate_undispatch(contaminated)
    for src_rank in range(ep_size):
        assert restored[src_rank].shape == inputs[src_rank].shape
        assert torch.equal(restored[src_rank], inputs[src_rank])
        assert torch.isfinite(restored[src_rank]).all()


def test_checkpoint_key_ownership_classification() -> None:
    plan = build_ep_head_plan(ep_size=8)
    for suffix in EP_SHARDED_SUFFIXES:
        key = f"block.layers.2.{suffix}"
        assert is_ep_sharded_key(key)
        assert classify_checkpoint_key(key) == "ep_sharded"
        owner_map = plan.checkpoint_key_owner_map(key)
        assert len(owner_map) == 8
        assert owner_map[0] == (0, 512)
        assert owner_map[5] == (2560, 3072)
        assert owner_map[6] is None
        assert owner_map[7] is None

    for replicated_key in (
        "block.layers.0.mlp.w1",
        "block.layers.2.moe_mlp.split_linear.weight",
        "block.layers.2.moe_mlp.merge_linear.weight",
        "block.layers.2.moe_mlp.shared_expert.w1",
        "img_in.weight",
    ):
        assert not is_ep_sharded_key(replicated_key)
        assert classify_checkpoint_key(replicated_key) == "replicated"
        with pytest.raises(ValueError, match="replicated"):
            plan.checkpoint_key_owner_map(replicated_key)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(ep_size=0), "ep_size"),
        (dict(ep_size=-2), "ep_size"),
        (dict(ep_size=True), "ep_size"),
        (dict(ep_size=8, num_heads=0), "num_heads"),
        (dict(ep_size=8, num_heads=False), "num_heads"),
        (dict(ep_size=8, num_experts=0), "num_experts"),
        (dict(ep_size=8, num_experts=True), "num_experts"),
        (dict(ep_size=8, model_id=""), "model_id"),
    ],
)
def test_builder_rejects_invalid_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_ep_head_plan(**kwargs)


def test_validator_rejects_forged_dummy_owner_and_duplicate_heads() -> None:
    plan = build_ep_head_plan(ep_size=8)

    # Forge a checkpoint owner onto dummy slot 12.
    bad_slots = list(plan.slots)
    bad_slots[12] = replace(
        bad_slots[12],
        global_head=0,
        checkpoint_head=0,
        expert_row_start=0,
        expert_row_end=256,
    )
    with pytest.raises(ValueError, match="dummy slot 12"):
        validate_ep_head_plan(replace(plan, slots=tuple(bad_slots)))

    # Duplicate real head 0 into slot 1.
    dup_slots = list(plan.slots)
    dup_slots[1] = replace(dup_slots[1], global_head=0, checkpoint_head=0)
    with pytest.raises(ValueError, match="duplicate owner"):
        validate_ep_head_plan(replace(plan, slots=tuple(dup_slots)))

    # Missing real head (mark slot 11 as dummy while keeping padded_num_heads=16).
    miss_slots = list(plan.slots)
    miss_slots[11] = replace(
        miss_slots[11],
        is_dummy=True,
        global_head=None,
        checkpoint_head=None,
        expert_row_start=None,
        expert_row_end=None,
    )
    with pytest.raises(ValueError, match="is_dummy"):
        validate_ep_head_plan(replace(plan, slots=tuple(miss_slots)))


def test_plan_methods_reject_bad_ranks_and_shapes() -> None:
    plan = build_ep_head_plan(ep_size=4, num_heads=6)
    with pytest.raises(ValueError, match="ep_rank"):
        plan.rank_ownership(4)
    with pytest.raises(ValueError, match="global_head"):
        plan.owner_of_head(6)
    with pytest.raises(ValueError, match="padded_slot"):
        plan.slot_assignment(8)

    with pytest.raises(ValueError, match="expected 4 rank input tensors"):
        plan.simulate_dispatch([torch.zeros(2, 6, 4)])
    with pytest.raises(ValueError, match="expected num_heads=6"):
        plan.simulate_dispatch([torch.zeros(2, 5, 4) for _ in range(4)])
    with pytest.raises(ValueError, match="expected 4 dispatched tensors"):
        plan.simulate_undispatch([torch.zeros(8, 2, 4)])
    with pytest.raises(ValueError, match="divisible by ep_size=4"):
        plan.simulate_undispatch([torch.zeros(7, 2, 4) for _ in range(4)])
    with pytest.raises(ValueError, match="expected local_num_heads=2"):
        plan.simulate_undispatch([torch.zeros(8, 3, 4) for _ in range(4)])
