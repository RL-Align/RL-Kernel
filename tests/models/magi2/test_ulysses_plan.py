# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for MAGI-2 Preview Ulysses CP plan (RFC #1114 row 19)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rl_engine.models.magi2.checkpoint_identity import PREVIEW_HEAD_DIM, PREVIEW_NUM_QUERY_GROUPS
from rl_engine.models.magi2.packed_layout import (
    Modality,
    PackedLayoutError,
    build_official_t2va_layout,
    build_packed_layout,
    layout_evidence_records,
)
from rl_engine.models.magi2.ulysses_plan import (
    PAD_SENTINEL,
    ULYSSES_PLAN_SCHEMA_VERSION,
    TokenKind,
    UlyssesPlanError,
    build_ulysses_plan,
    build_ulysses_plan_from_offsets,
    ulysses_plan_evidence_records,
    validate_ulysses_plan,
)

# Pinned SHA-256 digests from luoyueyuguang/RL-Kernel-magi2-row03-official-fixtures @ 1b863543
_ROW03_REQUESTS = (
    (
        17,
        19,
        429,
        115636,
        "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
    ),
    (
        18,
        19,
        429,
        115636,
        "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
    ),
    (
        19,
        19,
        429,
        115636,
        "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
    ),
    (
        42,
        18,
        429,
        115635,
        "563f37ff7486f59eeb22e38d78db754f28dec05bb058340b0b720b87fe7acf52",
        "5c65f15e528de86e5aaeab7b19d9082c1a0bee90dd0bf3142d236f982c15e6e4",
    ),
)


def _make_ragged_layout(seg_lengths: tuple[int, ...], *, layout_pad: int = 0):
    cu = [0]
    mods: list[int] = []
    for seg_len in seg_lengths:
        cu.append(cu[-1] + seg_len)
        mods.extend([i % 4 for i in range(seg_len)])
    valid = cu[-1]
    if layout_pad > 0:
        mods.extend([int(Modality.TEXT)] * layout_pad)
    return build_packed_layout(
        torch.tensor(cu, dtype=torch.int32),
        torch.tensor(mods, dtype=torch.int32),
        total_tokens=valid + layout_pad,
    )


@pytest.mark.parametrize("req_spec", _ROW03_REQUESTS, ids=["seed17", "seed18", "seed19", "seed42"])
@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_row03_four_requests_cp248_plans_and_digests(
    req_spec: tuple[int, int, int, int, str, str],
    cp_size: int,
) -> None:
    assert not torch.distributed.is_initialized()
    seed, pos_text, neg_text, expected_total, expected_cu_sha, expected_mm_sha = req_spec
    layout = build_official_t2va_layout(
        video_tokens=32 * 32 * 56,
        audio_tokens=250,
        text_tokens_by_branch=(pos_text, neg_text),
    )
    recs = layout_evidence_records(layout)
    assert recs["packed_layout.cu_seqlens"].sha256 == expected_cu_sha
    assert recs["packed_layout.modality_mapping"].sha256 == expected_mm_sha

    plan = build_ulysses_plan(layout, cp_size=cp_size)
    assert plan.schema_version == ULYSSES_PLAN_SCHEMA_VERSION
    assert plan.num_heads == PREVIEW_NUM_QUERY_GROUPS == 24
    assert plan.head_dim == PREVIEW_HEAD_DIM == 128
    assert plan.local_num_heads == 24 // cp_size
    assert plan.total_valid_tokens == expected_total
    assert plan.layout_pad_tokens == 0
    assert plan.cp_pad_tokens == (-expected_total) % cp_size
    assert plan.attention_cu_seqlens.dtype == torch.int32
    assert plan.attention_modality_mapping.dtype == torch.int32

    # Index-only round-trip restores every valid (token_id, head_id) exactly.
    restored_t, restored_h = plan.round_trip_global_ids()
    assert restored_t.shape == (expected_total, 24)
    assert restored_h.shape == (expected_total, 24)
    assert torch.equal(
        restored_t,
        torch.arange(expected_total, dtype=torch.int32)[:, None].expand(expected_total, 24),
    )
    assert torch.equal(
        restored_h,
        torch.arange(24, dtype=torch.int32)[None, :].expand(expected_total, 24),
    )

    # Verify owner lookup matches assigned rank tables for boundary tokens & heads.
    for tok in (0, 57343, 57612, expected_total - 1):
        r, idx = plan.owner_of_global_token(tok)
        assert int(plan.rank_assignment(r).local_global_token_ids[idx].item()) == tok
    for h in (0, 7, 23):
        r, lh = plan.owner_of_head(h)
        info = plan.rank_assignment(r)
        assert info.head_start + lh == h

    # Verify deterministic plan serialization carries seed-specific totals & rank_order.
    payload = json.loads(json.dumps(plan.to_dict(), sort_keys=True))
    assert payload["rank_order"] == list(range(cp_size))
    assert payload["total_valid_tokens"] == expected_total, f"seed {seed} mismatch"


@pytest.mark.parametrize(
    ("seg_lengths", "layout_pad"),
    [
        ((5, 8), 0),  # valid=13 (indivisible by 2, 4, 8)
        ((7, 12), 3),  # valid=19, layout_total=22 (separate layout_pad=3 & cp_pad)
        ((9, 16), 5),  # valid=25, layout_total=30
        ((11, 26), 0),  # valid=37 (indivisible by 2, 4, 8)
    ],
)
@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_ragged_non_divisible_separates_layout_pad_and_cp_pad(
    seg_lengths: tuple[int, ...],
    layout_pad: int,
    cp_size: int,
) -> None:
    layout = _make_ragged_layout(seg_lengths, layout_pad=layout_pad)
    plan = build_ulysses_plan(layout, cp_size=cp_size)
    valid = sum(seg_lengths)
    layout_total = valid + layout_pad
    expected_cp_pad = (-layout_total) % cp_size

    assert plan.total_valid_tokens == valid
    assert plan.layout_pad_tokens == layout_pad
    assert plan.cp_pad_tokens == expected_cp_pad
    assert plan.cp_padded_tokens == layout_total + expected_cp_pad
    assert sum(r.valid_tokens for r in plan.ranks) == valid
    assert sum(r.layout_pad_tokens for r in plan.ranks) == layout_pad
    assert sum(r.cp_pad_tokens for r in plan.ranks) == expected_cp_pad

    # Poison BOTH layout padding and CP padding with NaN during head-sharded execution
    # and confirm zero contamination survives restore.
    d_dim = 4
    vals = torch.arange(valid * 24 * d_dim, dtype=torch.float32).view(valid, 24, d_dim)
    if layout_pad > 0:
        lpad_buf = torch.full((layout_pad, 24, d_dim), float("nan"), dtype=torch.float32)
        global_in = torch.cat([vals, lpad_buf], dim=0)
    else:
        global_in = vals

    token_shards = plan.shard_tokens(global_in)
    head_shards = list(plan.simulate_forward_exchange(token_shards))
    # Corrupt every non-valid row inside head-sharded buffers (both LAYOUT_PAD and CP_PAD).
    for h_shard in head_shards:
        h_shard[valid:, :, :] = float("nan")

    restored_shards = plan.simulate_inverse_exchange(head_shards)
    restored_valid = plan.unshard_tokens(restored_shards, strip_layout_pad=True)
    assert restored_valid.shape == vals.shape
    assert torch.isfinite(restored_valid).all()
    assert torch.equal(restored_valid, vals)

    # Without strip_layout_pad, cp_pad is stripped while layout_total_tokens is preserved.
    restored_layout = plan.unshard_tokens(restored_shards, strip_layout_pad=False)
    assert restored_layout.shape == (layout_total, 24, d_dim)
    assert torch.equal(restored_layout[:valid], vals)

    # Also verify token_kinds on every rank strictly distinguishes VALID / LAYOUT_PAD / CP_PAD.
    all_kinds = torch.cat([plan.ranks[r].local_token_kinds for r in plan.rank_order], dim=0)
    assert torch.all(all_kinds[:valid] == int(TokenKind.VALID))
    if layout_pad > 0:
        assert torch.all(all_kinds[valid:layout_total] == int(TokenKind.LAYOUT_PAD))
    if expected_cp_pad > 0:
        assert torch.all(all_kinds[layout_total:] == int(TokenKind.CP_PAD))


@pytest.mark.parametrize(
    "rank_order",
    [
        (1, 0),
        (3, 1, 2, 0),
        (7, 2, 5, 0, 6, 3, 1, 4),
    ],
)
def test_custom_rank_order_recorded_and_round_trips(rank_order: tuple[int, ...]) -> None:
    cp_size = len(rank_order)
    layout = _make_ragged_layout((6, 9, 4), layout_pad=2)
    plan = build_ulysses_plan(layout, cp_size=cp_size, rank_order=rank_order)
    assert plan.rank_order == rank_order
    for pos, cp_rank in enumerate(rank_order):
        assert plan.rank_position[cp_rank] == pos
        assert plan.rank_assignment(cp_rank).logical_pos == pos
    assert len(plan.exchange_schedule) == cp_size * cp_size
    assert plan.to_dict()["rank_order"] == list(rank_order)

    # Verify index-only and tensor exchange round-trips follow the custom rank order.
    rt_t, rt_h = plan.round_trip_global_ids()
    assert torch.equal(rt_t, torch.arange(19, dtype=torch.int32)[:, None].expand(19, 24))
    assert torch.equal(rt_h, torch.arange(24, dtype=torch.int32)[None, :].expand(19, 24))

    g = torch.arange(21 * 24 * 2, dtype=torch.float32).view(21, 24, 2)
    shards = plan.shard_tokens(g)
    # Check logical position 0 sits on rank_order[0], NOT necessarily rank 0.
    first_rank = rank_order[0]
    assert torch.equal(shards[first_rank], g[: plan.tokens_per_rank])
    out = plan.unshard_tokens(
        plan.simulate_inverse_exchange(plan.simulate_forward_exchange(shards)),
        strip_layout_pad=True,
    )
    assert torch.equal(out, g[:19])


def test_empty_segments_and_zero_token_layout() -> None:
    cu = torch.tensor([0, 0, 7, 7, 11], dtype=torch.int32)
    mm = torch.tensor([i % 4 for i in range(11)], dtype=torch.int32)
    plan = build_ulysses_plan_from_offsets(cu, mm, cp_size=4)
    assert plan.total_valid_tokens == 11
    assert plan.cp_pad_tokens == 1
    rt_t, _ = plan.round_trip_global_ids()
    assert torch.equal(rt_t, torch.arange(11, dtype=torch.int32)[:, None].expand(11, 24))

    empty_plan = build_ulysses_plan_from_offsets(
        torch.tensor([0, 0], dtype=torch.int32),
        torch.empty((0,), dtype=torch.int32),
        cp_size=2,
    )
    assert empty_plan.total_valid_tokens == 0
    assert empty_plan.tokens_per_rank == 0
    assert empty_plan.cp_pad_tokens == 0
    et, eh = empty_plan.round_trip_global_ids()
    assert et.shape == (0, 24) and eh.shape == (0, 24)


def test_validation_rejects_bad_splits_rank_order_dtypes_and_tampering() -> None:
    layout = _make_ragged_layout((5, 6), layout_pad=1)
    with pytest.raises(UlyssesPlanError, match="divisible"):
        build_ulysses_plan(layout, cp_size=5, num_heads=24)
    with pytest.raises(UlyssesPlanError, match="divisible"):
        build_ulysses_plan(layout, cp_size=4, num_heads=24, num_kv_heads=6)
    with pytest.raises(UlyssesPlanError, match="permutation"):
        build_ulysses_plan(layout, cp_size=4, rank_order=(0, 1, 1, 2))
    with pytest.raises(UlyssesPlanError, match="length"):
        build_ulysses_plan(layout, cp_size=4, rank_order=(0, 1))
    with pytest.raises(UlyssesPlanError, match="int32"):
        build_ulysses_plan_from_offsets(
            torch.tensor([0, 5, 11], dtype=torch.int64),
            torch.zeros((11,), dtype=torch.int32),
            cp_size=2,
        )
    with pytest.raises(PackedLayoutError):
        build_ulysses_plan_from_offsets(
            torch.tensor([0, 5, 12], dtype=torch.int32),
            torch.zeros((11,), dtype=torch.int32),
            cp_size=2,
        )

    plan = build_ulysses_plan(layout, cp_size=4)
    # Tampered rank_position rejected.
    with pytest.raises(UlyssesPlanError, match="rank_position"):
        validate_ulysses_plan(replace(plan, rank_position=(1, 0, 2, 3)))
    # Tampered padding sentinel rejected.
    bad_ids = plan.ranks[3].local_global_token_ids.clone()
    bad_ids[-1] = 0
    bad_ranks = (*plan.ranks[:3], replace(plan.ranks[3], local_global_token_ids=bad_ids))
    with pytest.raises(UlyssesPlanError, match="PAD_SENTINEL"):
        validate_ulysses_plan(replace(plan, ranks=bad_ranks))
    # Simulator rejects mismatched shard shapes.
    g = torch.zeros((12, 24, 2))
    shards = list(plan.shard_tokens(g))
    shards[1] = shards[1][:, :12, :]
    with pytest.raises(UlyssesPlanError, match="shape"):
        plan.simulate_forward_exchange(shards)

    # Evidence records are deterministic and contain exact rank_order & per-rank digests.
    recs = ulysses_plan_evidence_records(plan)
    assert "ulysses_plan.rank_order" in recs
    assert recs["ulysses_plan.rank0.token_kinds"].dtype == "int32"
    assert recs["ulysses_plan.rank3.global_token_ids"].shape == (plan.tokens_per_rank,)
    assert PAD_SENTINEL == -1
