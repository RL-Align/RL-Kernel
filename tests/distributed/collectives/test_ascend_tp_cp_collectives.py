# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, multi-rank simulation, and NPU-gated tests for Ascend TP/CP collectives."""

from __future__ import annotations

import itertools
import json
import math
import os
import socket
import subprocess
import sys
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import rl_engine.distributed.algorithms.collectives as collectives_mod
import rl_engine.distributed.transports.hccl as hccl_mod
from rl_engine.contracts.collectives import (
    CollectiveBackendCapability,
    CollectiveContractError,
    CollectiveDowncastPoint,
    CollectiveKind,
    CollectiveOrder,
    CollectiveSpec,
    build_ascend_cp_attention_merge_spec,
    build_ascend_cp_gather_spec,
    build_ascend_tp_sum_spec,
    dispatch_collective_backend,
    min_gather_workspace_bytes,
    resolve_cp_merge_accuracy_tolerance,
)
from rl_engine.contracts.operators.attention import (
    DowncastPoint as AttentionDowncastPoint,
)
from rl_engine.distributed.algorithms.canonical_cp import CPLayout, packed_gather_indices
from rl_engine.distributed.transports.hccl import (
    AscendDeterministicCollective,
    CollectiveAccounting,
    fixed_tree_reduce,
    fixed_tree_reduce_fp32_acc,
    fixed_tree_reduce_per_add_round,
    merge_cp_attention_partials_ordered,
)
from rl_engine.reference.attention.cp_attention import (
    AttentionPartialState,
    merge_attention_partial_states,
)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    view_dtype = {
        torch.float32: torch.int32,
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
        torch.int64: torch.int64,
        torch.int32: torch.int32,
    }[tensor.dtype]
    return tensor.contiguous().view(view_dtype)


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool((_bits(a) == _bits(b)).all())


def _independent_tree_per_add_oracle(leaves: list[torch.Tensor]) -> torch.Tensor:
    level = [leaf.clone() for leaf in leaves]
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def _independent_tree_fp32_oracle(leaves: list[torch.Tensor]) -> torch.Tensor:
    out_dtype = leaves[0].dtype
    level = [leaf.to(torch.float32) for leaf in leaves]
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0] if out_dtype == torch.float32 else level[0].to(out_dtype)


class _FakeDistributed:
    """In-process deterministic model of rank-ordered AllGather transport."""

    def __init__(
        self,
        peer_inputs: list[torch.Tensor],
        *,
        rank: int = 0,
        backend: str = "gloo",
        peer_metas: list[dict[str, Any]] | None = None,
        peer_signatures: list[tuple[Any, ...]] | None = None,
        peer_block_indices: list[int] | None = None,
    ) -> None:
        self.peer_inputs = [p.contiguous().view(-1) for p in peer_inputs]
        self.rank = rank
        self.backend = backend
        self.peer_metas = peer_metas
        self.peer_signatures = peer_signatures
        self.peer_block_indices = peer_block_indices
        self.offset = 0
        self.gather_calls = 0
        self.object_calls = 0

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def is_initialized() -> bool:
        return True

    def get_rank(self, *, group: Any) -> int:
        del group
        return self.rank

    def get_world_size(self, *, group: Any) -> int:
        del group
        return len(self.peer_inputs)

    def get_backend(self, group: Any) -> str:
        del group
        return self.backend

    def all_gather_object(self, output: list[Any], value: Any, *, group: Any) -> None:
        del group
        self.object_calls += 1
        if isinstance(value, dict):
            output[:] = self.peer_metas or [value] * len(self.peer_inputs)
        elif isinstance(value, int):
            output[:] = self.peer_block_indices or [value] * len(self.peer_inputs)
        else:
            output[:] = self.peer_signatures or [value] * len(self.peer_inputs)

    def all_gather(
        self,
        output: list[torch.Tensor],
        input: torch.Tensor,
        *,
        group: Any,
    ) -> None:
        del group
        self.gather_calls += 1
        chunk_len = input.numel()
        total_len = self.peer_inputs[0].numel()
        start = self.offset % total_len if total_len > 0 else 0
        end = start + chunk_len
        for dest, peer in zip(output, self.peer_inputs, strict=True):
            assert dest.shape == input.shape, f"shape mismatch: {dest.shape} vs {input.shape}"
            dest.copy_(peer[start:end].view(dest.shape))
        self.offset = 0 if end >= total_len else end

    def all_gather_into_tensor(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        group: Any,
    ) -> None:
        chunks = list(output.reshape(len(self.peer_inputs), input.numel()).unbind(0))
        self.all_gather(chunks, input, group=group)

    def barrier(self, *, group: Any = None) -> None:
        del group


def _make_ascend_sim(
    monkeypatch: pytest.MonkeyPatch,
    peer_inputs: list[torch.Tensor],
    *,
    rank: int = 0,
    max_size_bytes: int = 1024 * 1024,
    max_workspace_bytes: int | None = None,
    reduction_order: CollectiveOrder = CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
    enable_accounting: bool = True,
    peer_metas: list[dict[str, Any]] | None = None,
    peer_signatures: list[tuple[Any, ...]] | None = None,
    peer_block_indices: list[int] | None = None,
) -> tuple[AscendDeterministicCollective, _FakeDistributed]:
    fake = _FakeDistributed(
        peer_inputs,
        rank=rank,
        peer_metas=peer_metas,
        peer_signatures=peer_signatures,
        peer_block_indices=peer_block_indices,
    )
    monkeypatch.setattr(hccl_mod, "dist", fake)
    coll = AscendDeterministicCollective(
        group=object(),
        device="cpu",
        max_size_bytes=max_size_bytes,
        max_workspace_bytes=max_workspace_bytes,
        reduction_order=reduction_order,
        allow_cpu_simulation=True,
        enable_accounting=enable_accounting,
    )
    return coll, fake


# ---------------------------------------------------------------------------
# 1. Communication Contract & Capability Dispatch Tests
# ---------------------------------------------------------------------------


def _standalone_cp_merge_same_device(
    partials: list[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].to(torch.float32)
    first_lse = ordered[0][2].to(torch.float32)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()
    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.to(torch.float32)
        cur_lse = lse_part.to(torch.float32)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse
    return (acc_out if output_dtype == torch.float32 else acc_out.to(output_dtype)), acc_lse


def _standalone_cp_merge_cpu_fp64(
    partials: list[tuple[int, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    ordered = sorted(partials, key=lambda item: item[0])
    first_out = ordered[0][1].cpu().to(torch.float64)
    first_lse = ordered[0][2].cpu().to(torch.float64)
    acc_out = torch.where(
        torch.isneginf(first_lse).unsqueeze(-1), torch.zeros_like(first_out), first_out
    )
    acc_lse = first_lse.clone()
    for _, out_part, lse_part in ordered[1:]:
        cur_out = out_part.cpu().to(torch.float64)
        cur_lse = lse_part.cpu().to(torch.float64)
        cur_out = torch.where(
            torch.isneginf(cur_lse).unsqueeze(-1), torch.zeros_like(cur_out), cur_out
        )
        merged_lse = torch.logaddexp(acc_lse, cur_lse)
        finite = torch.isfinite(merged_lse)
        w_acc = torch.where(finite, torch.exp(acc_lse - merged_lse), torch.zeros_like(merged_lse))
        w_cur = torch.where(finite, torch.exp(cur_lse - merged_lse), torch.zeros_like(merged_lse))
        acc_out = w_acc.unsqueeze(-1) * acc_out + w_cur.unsqueeze(-1) * cur_out
        acc_lse = merged_lse
    return acc_out, acc_lse


def test_cp_merge_accuracy_tolerance_contract_resolution() -> None:
    """Two-axis CP merge tolerances resolve from ws1.json and fail closed on invalid dtype."""
    bf16_tol = resolve_cp_merge_accuracy_tolerance("bf16")
    fp16_tol = resolve_cp_merge_accuracy_tolerance(torch.float16)
    fp32_tol = resolve_cp_merge_accuracy_tolerance("fp32")

    assert bf16_tol.out_atol == pytest.approx(5.0e-2)
    assert bf16_tol.out_rtol == pytest.approx(2.0e-2)
    assert bf16_tol.lse_atol == pytest.approx(1.0e-4)
    assert bf16_tol.lse_rtol == pytest.approx(1.0e-4)
    assert fp16_tol.out_atol == pytest.approx(1.0e-3)
    assert fp32_tol.out_atol == pytest.approx(1.0e-4)
    assert bf16_tol.invariance_claim == "same_device_bitwise_zero_tolerance"
    json.dumps(bf16_tol.to_dict())

    with pytest.raises(CollectiveContractError, match="wire_dtype"):
        resolve_cp_merge_accuracy_tolerance("int64")


def test_collective_spec_builders_and_fingerprint() -> None:
    tp_per_add = build_ascend_tp_sum_spec(
        "layers.0.mlp.down_proj.tp_reduce",
        world_size=4,
        wire_dtype=torch.bfloat16,
        order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
        canonical_leaves=8,
        max_workspace_bytes=4096,
    )
    # P0-5: low-precision FP32-acc defaults canonical_leaves to None
    tp_fp32_bf16 = build_ascend_tp_sum_spec(
        "layers.0.mlp.down_proj.tp_reduce",
        world_size=4,
        wire_dtype="bf16",
        order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    tp_fp32_fp32 = build_ascend_tp_sum_spec(
        "layers.0.mlp.down_proj.tp_reduce",
        world_size=4,
        wire_dtype="fp32",
        order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    cp_gather = build_ascend_cp_gather_spec("layers.0.cp_gather", world_size=2, wire_dtype="bf16")
    cp_merge = build_ascend_cp_attention_merge_spec(
        "layers.0.self_attn.cp_merge", cp_world_size=2, wire_dtype="bf16"
    )

    assert tp_per_add.downcast_at is CollectiveDowncastPoint.PER_TREE_LEVEL
    assert tp_per_add.canonical_leaves == 8
    assert tp_fp32_bf16.downcast_at is CollectiveDowncastPoint.FINAL_WRITE
    assert tp_fp32_bf16.acc_dtype == "fp32"
    assert tp_fp32_bf16.canonical_leaves is None
    assert tp_fp32_fp32.canonical_leaves == 8
    assert tp_per_add.fingerprint() != tp_fp32_bf16.fingerprint()
    assert cp_gather.kind is CollectiveKind.MOVE
    assert cp_merge.kind is CollectiveKind.MERGE
    assert cp_merge.order is CollectiveOrder.GLOBAL_BLOCK_INDEX
    assert cp_merge.downcast_at.value == AttentionDowncastPoint.FINAL_WRITE.value
    json.dumps(tp_per_add.to_dict())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": True,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "fixed_tree_per_add_round_v1",
                "downcast_at": "per_tree_level",
                "profile": "p",
            },
            "positive integer",
        ),
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": 3,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "fixed_tree_per_add_round_v1",
                "downcast_at": "per_tree_level",
                "profile": "p",
            },
            "world_size in",
        ),
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": 8,
                "canonical_leaves": 4,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "fixed_tree_per_add_round_v1",
                "downcast_at": "per_tree_level",
                "profile": "p",
            },
            "must not exceed",
        ),
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": 4,
                "canonical_leaves": 6,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "fixed_tree_per_add_round_v1",
                "downcast_at": "per_tree_level",
                "profile": "p",
            },
            "power of two",
        ),
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": 4,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "ascend_fixed_tree_fp32_acc_v1",
                "downcast_at": "final_write",
                "profile": "p",
            },
            "acc_dtype='fp32'",
        ),
        # P0-5: low-precision fp32_acc cannot claim canonical_leaves cross-TP invariance
        (
            {
                "site": "s",
                "group": "tp",
                "kind": "sum",
                "world_size": 4,
                "canonical_leaves": 8,
                "wire_dtype": "bf16",
                "acc_dtype": "fp32",
                "order": "ascend_fixed_tree_fp32_acc_v1",
                "downcast_at": "final_write",
                "profile": "p",
            },
            "not cross-TP nested-prefix invariant",
        ),
        (
            {
                "site": "s",
                "group": "cp",
                "kind": "merge",
                "world_size": 2,
                "wire_dtype": "bf16",
                "acc_dtype": "bf16",
                "order": "global_block_index",
                "downcast_at": "final_write",
                "profile": "p",
            },
            "acc_dtype='fp32'",
        ),
        (
            {
                "site": "s",
                "group": "cp",
                "kind": "move",
                "world_size": 2,
                "wire_dtype": "bf16",
                "acc_dtype": "fp32",
                "order": "rank_ordered_gather_v1",
                "downcast_at": "none",
                "profile": "p",
            },
            "acc_dtype='none'",
        ),
    ],
)
def test_collective_spec_fails_closed(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(CollectiveContractError, match=match):
        CollectiveSpec(**kwargs)


def test_validate_tensors_checks_alignment_even_on_zero_numel() -> None:
    spec = build_ascend_tp_sum_spec("s", world_size=2, wire_dtype="bf16")
    empty = torch.empty((0, 8), dtype=torch.bfloat16)
    with pytest.raises(CollectiveContractError, match="alignment_bytes"):
        spec.validate_tensors(empty, alignment_bytes=0)
    with pytest.raises(CollectiveContractError, match="alignment_bytes"):
        spec.validate_tensors(empty, alignment_bytes=True)


def test_dispatch_rejects_non_strict_hccl_fallback_in_strict_mode() -> None:
    spec = build_ascend_tp_sum_spec(
        "layers.0.o_proj.tp_reduce",
        world_size=4,
        wire_dtype="bf16",
        strict=True,
    )
    raw_hccl = CollectiveBackendCapability(
        backend_id="raw_hccl_allreduce",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.SUM,),
        supported_orders=(CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,),
        supported_wire_dtypes=("fp32", "fp16", "bf16"),
        max_message_bytes=128 * 1024 * 1024,
        max_workspace_bytes=128 * 1024 * 1024,
        strict_deterministic=False,
    )
    with pytest.raises(CollectiveContractError, match="non-strict backend disallowed"):
        dispatch_collective_backend(spec, [raw_hccl], message_bytes=1024)

    strict_ascend = CollectiveBackendCapability(
        backend_id="ascend_hccl_gather_fixed_tree",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.SUM, CollectiveKind.MOVE),
        supported_orders=(
            CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
            CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
            CollectiveOrder.RANK_ORDERED_GATHER_V1,
        ),
        supported_wire_dtypes=("fp32", "fp16", "bf16"),
        max_message_bytes=64 * 1024 * 1024,
        max_workspace_bytes=64 * 1024 * 1024,
        supports_chunked_gather_fold=True,
        strict_deterministic=True,
    )
    selected, prov = dispatch_collective_backend(
        spec,
        [raw_hccl, strict_ascend],
        message_bytes=1024,
    )
    assert selected.backend_id == "ascend_hccl_gather_fixed_tree"
    assert prov.fallback is False
    assert "raw_hccl_allreduce" in prov.rejection_reasons
    parsed = json.loads(prov.to_json())
    assert parsed["selected_backend"] == "ascend_hccl_gather_fixed_tree"


# ---------------------------------------------------------------------------
# 2. Golden Oracle & Profile Discriminator Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fixed_tree_reduce_matches_independent_oracles_bitwise(
    world_size: int,
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(20260563 + world_size)
    stacked = torch.randn(world_size, 257, dtype=torch.float32, generator=gen).to(dtype)
    leaves = list(stacked.unbind(0))

    out_per_add = fixed_tree_reduce_per_add_round(stacked)
    exp_per_add = _independent_tree_per_add_oracle(leaves)
    assert _bitwise_equal(out_per_add, exp_per_add)

    out_fp32 = fixed_tree_reduce_fp32_acc(stacked)
    exp_fp32 = _independent_tree_fp32_oracle(leaves)
    assert _bitwise_equal(out_fp32, exp_fp32)

    if dtype == torch.float32:
        assert _bitwise_equal(out_per_add, out_fp32)


def test_balanced_tree_discriminates_from_left_fold_and_profiles_differ_for_bf16() -> None:
    vals = torch.tensor([[float(2**25)], [1.0], [-float(2**25)], [1.0]], dtype=torch.float32)
    balanced = fixed_tree_reduce(vals, order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1)
    left_fold = ((vals[0] + vals[1]) + vals[2]) + vals[3]
    assert float(balanced.item()) == 0.0
    assert float(left_fold.item()) == 1.0

    bf16_vals = torch.tensor(
        [[1.0], [2.0**-9], [2.0**-9], [2.0**-9]],
        dtype=torch.bfloat16,
    )
    per_add = fixed_tree_reduce(bf16_vals, order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1)
    fp32_acc = fixed_tree_reduce(bf16_vals, order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1)
    assert not _bitwise_equal(per_add, fp32_acc)


# ---------------------------------------------------------------------------
# 3. Chunked vs Unchunked Bitwise Invariance & Workspace Bounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "order",
    [
        CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
        CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 7), (17, 19), (257, 13)])
def test_all_reduce_chunked_bitwise_equal_to_unchunked_and_bounded(
    monkeypatch: pytest.MonkeyPatch,
    order: CollectiveOrder,
    dtype: torch.dtype,
    shape: tuple[int, int],
) -> None:
    world_size = 4
    gen = torch.Generator().manual_seed(777 + shape[0])
    peers = [
        torch.randn(*shape, dtype=torch.float32, generator=gen).to(dtype)
        for _ in range(world_size)
    ]
    expected = fixed_tree_reduce(torch.stack(peers, dim=0), order=order)

    results: list[torch.Tensor] = []
    for ws_budget in (64, 256, 1024, 1024 * 1024):
        coll, _ = _make_ascend_sim(
            monkeypatch,
            peers,
            rank=1,
            max_workspace_bytes=ws_budget,
            reduction_order=order,
        )
        out = coll.all_reduce(peers[1])
        assert _bitwise_equal(out, expected)
        summary = coll.accounting.summary()
        assert summary["max_gather_workspace_bytes"] <= ws_budget
        assert "total_transport_time_ms" in summary
        assert coll.workspace_size_bytes <= ws_budget
        results.append(out)

    for res in results[1:]:
        assert _bitwise_equal(res, results[0])


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
@pytest.mark.parametrize("ws_budget", [64, 192, 1024, 1024 * 1024])
def test_reduce_scatter_chunked_bitwise_equal_to_unchunked(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    ws_budget: int,
) -> None:
    world_size = 4
    gen = torch.Generator().manual_seed(12345)
    peers = [
        torch.randn(16, 11, dtype=torch.float32, generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    full_expected = fixed_tree_reduce(
        torch.stack(peers, dim=0),
        order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    expected_shard = full_expected.chunk(world_size, dim=0)[rank]

    coll, _ = _make_ascend_sim(
        monkeypatch,
        peers,
        rank=rank,
        max_workspace_bytes=ws_budget,
        reduction_order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    out = coll.reduce_scatter(peers[rank])
    assert _bitwise_equal(out, expected_shard)
    assert coll.accounting.summary()["max_gather_workspace_bytes"] <= ws_budget


def test_accounting_is_opt_in_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    peers = [torch.ones(4, 2, dtype=torch.bfloat16) for _ in range(2)]
    coll, _ = _make_ascend_sim(monkeypatch, peers, enable_accounting=False)
    coll.all_reduce(peers[0])
    with pytest.raises(RuntimeError, match="accounting is disabled"):
        _ = coll.accounting


# ---------------------------------------------------------------------------
# 4. Message-Size / Batch-Size Bitwise Invariance
# ---------------------------------------------------------------------------


def test_message_size_batch_invariance_decode_vs_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    world_size = 4
    gen = torch.Generator().manual_seed(8080)
    full_peers = [
        torch.randn(64, 32, dtype=torch.float32, generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    coll_prefill, _ = _make_ascend_sim(
        monkeypatch,
        full_peers,
        max_workspace_bytes=512,
        reduction_order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    prefill_out = coll_prefill.all_reduce(full_peers[0])

    tok_idx = 17
    decode_peers = [p[tok_idx : tok_idx + 1].contiguous() for p in full_peers]
    coll_decode, _ = _make_ascend_sim(
        monkeypatch,
        decode_peers,
        max_workspace_bytes=512,
        reduction_order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
    )
    decode_out = coll_decode.all_reduce(decode_peers[0])

    assert _bitwise_equal(decode_out, prefill_out[tok_idx : tok_idx + 1])


# ---------------------------------------------------------------------------
# 5. Cross-TP Nested-Prefix Invariance & Negative Non-Subtree-Root Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cross_tp_nested_prefix_invariance_1_2_4_8(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(20260815)
    canonical_leaves = list(
        torch.randn(8, 129, dtype=torch.float32, generator=gen).to(dtype).unbind(0)
    )
    canonical_expected = _independent_tree_per_add_oracle(canonical_leaves)

    outputs: list[torch.Tensor] = []
    for tp_size in (1, 2, 4, 8):
        leaves_per_rank = 8 // tp_size
        rank_partials = [
            _independent_tree_per_add_oracle(
                canonical_leaves[r * leaves_per_rank : (r + 1) * leaves_per_rank]
            )
            for r in range(tp_size)
        ]
        coll, _ = _make_ascend_sim(
            monkeypatch,
            rank_partials,
            rank=0,
            max_workspace_bytes=256,
            reduction_order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
        )
        out = coll.all_reduce(rank_partials[0])
        assert _bitwise_equal(out, canonical_expected)
        outputs.append(out)

    for out in outputs[1:]:
        assert _bitwise_equal(out, outputs[0])


def test_cross_tp_invariance_breaks_when_partials_are_not_canonical_subtree_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative test (testing-matrix.md): non-subtree-root partials break TP invariance."""
    # Canonical 8 leaves where (0+1) != (0+2) due to FP32 cancellation.
    leaves = [
        torch.tensor([float(2**25)], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([-float(2**25)], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
    ]
    coll8, _ = _make_ascend_sim(monkeypatch, leaves, rank=0)
    out_tp8 = coll8.all_reduce(leaves[0])

    # Mis-grouped TP=4 partials: rank0 sums (leaf0 + leaf2) instead of (leaf0 + leaf1).
    bad_tp4_partials = [
        leaves[0] + leaves[2],
        leaves[1] + leaves[3],
        leaves[4] + leaves[6],
        leaves[5] + leaves[7],
    ]
    coll4, _ = _make_ascend_sim(monkeypatch, bad_tp4_partials, rank=0)
    out_tp4_bad = coll4.all_reduce(bad_tp4_partials[0])

    assert float(out_tp8.item()) == 0.0
    assert float(out_tp4_bad.item()) == 2.0
    assert not _bitwise_equal(out_tp8, out_tp4_bad)


# ---------------------------------------------------------------------------
# 6. CP Attention (out, lse) Merge Delegation, NaN Guard & Validation
# ---------------------------------------------------------------------------


def test_cp_attention_merge_matches_canonical_reference_and_is_permutation_independent() -> None:
    gen = torch.Generator().manual_seed(314159)
    b, h, sq, skv, d = 1, 4, 6, 12, 16
    q = torch.randn(b, h, sq, d, generator=gen, dtype=torch.float32)
    k = torch.randn(b, h, skv, d, generator=gen, dtype=torch.float32)
    v = torch.randn(b, h, skv, d, generator=gen, dtype=torch.float32)
    scale = 1.0 / math.sqrt(d)

    partials = []
    states = []
    block_size = skv // 4
    for blk in range(4):
        kb = k[:, :, blk * block_size : (blk + 1) * block_size, :]
        vb = v[:, :, blk * block_size : (blk + 1) * block_size, :]
        sb = torch.matmul(q, kb.transpose(-1, -2)) * scale
        lse_b = torch.logsumexp(sb, dim=-1)
        out_b = torch.matmul(torch.softmax(sb, dim=-1), vb).to(torch.bfloat16)
        partials.append((blk, out_b, lse_b))
        states.append(
            AttentionPartialState(
                out=out_b.to(torch.float32),
                lse=lse_b,
                block_start=blk,
                block_end=blk + 1,
            )
        )

    canonical = merge_attention_partial_states(states)
    merged_asc, lse_asc = merge_cp_attention_partials_ordered(partials, output_dtype=torch.bfloat16)
    merged_rev, lse_rev = merge_cp_attention_partials_ordered(
        list(reversed(partials)), output_dtype=torch.bfloat16
    )
    merged_perm, lse_perm = merge_cp_attention_partials_ordered(
        [partials[2], partials[0], partials[3], partials[1]], output_dtype=torch.bfloat16
    )

    assert _bitwise_equal(merged_asc, canonical.out.to(torch.bfloat16))
    assert _bitwise_equal(lse_asc, canonical.lse)
    assert _bitwise_equal(merged_asc, merged_rev)
    assert _bitwise_equal(merged_asc, merged_perm)
    assert _bitwise_equal(lse_asc, lse_rev)
    assert _bitwise_equal(lse_asc, lse_perm)


def test_cp_attention_merge_masked_nan_guard_and_world_size_1_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P0-7: fully-masked block (lse=-inf) with NaN in out must NOT poison valid block!
    valid_out = torch.full((1, 2, 4, 8), 2.5, dtype=torch.bfloat16)
    valid_lse = torch.zeros((1, 2, 4), dtype=torch.float32)
    masked_nan_out = torch.full((1, 2, 4, 8), float("nan"), dtype=torch.bfloat16)
    masked_lse = torch.full((1, 2, 4), float("-inf"), dtype=torch.float32)

    merged, lse = merge_cp_attention_partials_ordered(
        [(0, valid_out, valid_lse), (1, masked_nan_out, masked_lse)],
        output_dtype=torch.bfloat16,
    )
    assert not torch.isnan(merged).any()
    assert _bitwise_equal(merged, valid_out)
    assert _bitwise_equal(lse, valid_lse)

    # All-masked rows stay finite-free (-inf lse, zero out, no NaN).
    merged_all, lse_all = merge_cp_attention_partials_ordered(
        [(0, masked_nan_out, masked_lse), (1, masked_nan_out, masked_lse)],
        output_dtype=torch.bfloat16,
    )
    assert not torch.isnan(merged_all).any()
    assert torch.isneginf(lse_all).all()

    # P0-7 & OCR round-3: world_size == 1 and multi-rank reject non-4-D out_part before gather.
    coll1, _ = _make_ascend_sim(monkeypatch, [valid_out], rank=0)
    for bad_out, bad_lse in (
        (torch.ones(4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.float32)),
        (torch.ones((4, 8), dtype=torch.bfloat16), torch.ones((4,), dtype=torch.float32)),
        (torch.ones((1, 4, 8), dtype=torch.bfloat16), torch.ones((1, 4), dtype=torch.float32)),
    ):
        with pytest.raises(CollectiveContractError, match="4-D"):
            coll1.merge_cp_attention_partials(bad_out, bad_lse, 0)
    with pytest.raises(CollectiveContractError, match="lse shape"):
        coll1.merge_cp_attention_partials(
            valid_out,
            torch.zeros((1, 2, 3), dtype=torch.float32),
            0,
        )

    coll2, fake_dist2 = _make_ascend_sim(monkeypatch, [valid_out, valid_out], rank=0)
    for bad_out, bad_lse in (
        (torch.ones((4, 8), dtype=torch.bfloat16), torch.ones((4,), dtype=torch.float32)),
        (torch.ones((1, 4, 8), dtype=torch.bfloat16), torch.ones((1, 4), dtype=torch.float32)),
    ):
        with pytest.raises(CollectiveContractError, match="4-D"):
            coll2.merge_cp_attention_partials(bad_out, bad_lse, 0)
    assert fake_dist2.gather_calls == 0


# ---------------------------------------------------------------------------
# 7. Zero-Numel, Aliasing, Non-Contiguous, AllGather, ReduceScatterMany, Order-Free
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 8), (4, 0)])
def test_zero_numel_short_circuits_transport_without_hccl_call(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int],
) -> None:
    peers = [torch.empty(shape, dtype=torch.bfloat16) for _ in range(2)]
    coll, fake = _make_ascend_sim(monkeypatch, peers, rank=0)

    ar = coll.all_reduce(peers[0])
    rs = coll.reduce_scatter(peers[0])
    ag = coll.all_gather(peers[0])
    ag_many = coll.all_gather_many((peers[0], peers[0]))
    of = coll.all_reduce_order_free(peers[0], op="max")

    assert ar.shape == shape
    assert rs.shape == (shape[0] // 2, shape[1])
    assert ag.shape == (shape[0] * 2, shape[1])
    assert len(ag_many) == 2 and ag_many[0].shape == (shape[0] * 2, shape[1])
    assert of.shape == shape
    assert fake.gather_calls == 0


def test_storage_aliasing_and_non_contiguous_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator().manual_seed(555)
    peers = [
        torch.randn(8, 4, dtype=torch.float32, generator=gen).to(torch.bfloat16)
        for _ in range(2)
    ]
    coll, _ = _make_ascend_sim(monkeypatch, peers, rank=0, max_workspace_bytes=32)

    # P0-6: overlapping slice out = local[:4] aliases local's storage in reduce_scatter
    local = peers[0].clone()
    alias_out = local[:4]
    expected_rs = fixed_tree_reduce(torch.stack(peers, dim=0)).chunk(2, dim=0)[0]
    returned = coll.reduce_scatter(local, out=alias_out)
    assert returned is alias_out
    assert _bitwise_equal(alias_out, expected_rs)

    # In-place all_reduce
    local_ar = peers[0].clone()
    expected_ar = fixed_tree_reduce(torch.stack(peers, dim=0))
    assert _bitwise_equal(coll.all_reduce(local_ar, out=local_ar), expected_ar)

    # Non-contiguous input and out rejected
    non_contig = peers[0].t()
    with pytest.raises(ValueError, match="contiguous"):
        coll.all_reduce(non_contig)
    with pytest.raises(ValueError, match="contiguous"):
        coll.all_reduce(peers[0], out=torch.empty(4, 8, dtype=torch.bfloat16).t())


def test_all_gather_reduce_scatter_many_and_order_free_policies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct all_gather
    ag_peers = [torch.arange(r * 6, (r + 1) * 6, dtype=torch.int64).reshape(2, 3) for r in range(2)]
    coll_ag, _ = _make_ascend_sim(monkeypatch, ag_peers, rank=1)
    assert _bitwise_equal(coll_ag.all_gather(ag_peers[1]), torch.cat(ag_peers, dim=0))

    # reduce_scatter_many
    rs_peers = [torch.full((4, 3), float(r + 1), dtype=torch.bfloat16) for r in range(2)]
    coll_rs, _ = _make_ascend_sim(monkeypatch, rs_peers, rank=0, max_workspace_bytes=16)
    outs = coll_rs.reduce_scatter_many((rs_peers[0], rs_peers[0]))
    assert len(outs) == 2
    assert _bitwise_equal(outs[0], torch.full((2, 3), 3.0, dtype=torch.bfloat16))

    # P2-1: order-free max/min NaN propagation and canonical +0.0 zero policy
    of_peers = [
        torch.tensor([float("nan"), -0.0, -0.0, 2.0], dtype=torch.float32),
        torch.tensor([1.0, +0.0, -0.0, -3.0], dtype=torch.float32),
    ]
    coll_of, _ = _make_ascend_sim(monkeypatch, of_peers, rank=0, max_workspace_bytes=16)
    out_max = coll_of.all_reduce_order_free(of_peers[0], op="max")
    out_min = coll_of.all_reduce_order_free(of_peers[0], op="min")
    assert torch.isnan(out_max[0]) and torch.isnan(out_min[0])
    # All winning zeros (+0.0 or -0.0) canonicalize to +0.0 (signbit False)
    assert not bool(torch.signbit(out_max[1]).item())
    assert not bool(torch.signbit(out_min[1]).item())
    assert not bool(torch.signbit(out_max[2]).item())
    assert not bool(torch.signbit(out_min[2]).item())
    assert float(out_max[3].item()) == 2.0 and float(out_min[3].item()) == -3.0

    # P1-3: int_sum accepts int32/int64 and rejects bool/float/complex
    int_peers = [
        torch.tensor([10, 20], dtype=torch.int64),
        torch.tensor([5, -3], dtype=torch.int64),
    ]
    coll_int, _ = _make_ascend_sim(monkeypatch, int_peers, rank=0)
    assert torch.equal(
        coll_int.all_reduce_order_free(int_peers[0], op="int_sum"),
        torch.tensor([15, 17], dtype=torch.int64),
    )
    with pytest.raises(CollectiveContractError, match="int_sum"):
        coll_int.all_reduce_order_free(torch.tensor([True, False]), op="int_sum")
    with pytest.raises(CollectiveContractError, match="int_sum"):
        coll_int.all_reduce_order_free(torch.tensor([1.0, 2.0]), op="int_sum")

    # P1-3: world_size == 1 records accounting consistently for order_free
    coll_one, _ = _make_ascend_sim(monkeypatch, [int_peers[0]], rank=0, enable_accounting=True)
    coll_one.all_reduce_order_free(int_peers[0], op="int_sum")
    assert coll_one.accounting.summary()["call_count"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_order_free_mixed_nonzero_signed_zero_and_nan_permutation_invariant(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    """P2-1: mixed non-zero + +0.0/-0.0 + NaN must be bitwise identical across all permutations."""
    max_values = [-1.0, -0.0, +0.0, -2.0]
    min_values = [1.0, +0.0, -0.0, 2.0]
    nan_values = [float("nan"), -0.0, +0.0, 1.0]

    for op, base_vals in (("max", max_values), ("min", min_values)):
        baseline: torch.Tensor | None = None
        for perm in itertools.permutations(base_vals):
            peers = [torch.tensor([v], dtype=dtype) for v in perm]
            coll, _ = _make_ascend_sim(monkeypatch, peers, rank=0, enable_accounting=False)
            out = coll.all_reduce_order_free(peers[0], op=op)
            assert not bool(torch.signbit(out).item())
            if baseline is None:
                baseline = out
            else:
                assert _bitwise_equal(out, baseline)

    for op in ("max", "min"):
        for perm in itertools.permutations(nan_values):
            peers = [torch.tensor([v], dtype=dtype) for v in perm]
            coll, _ = _make_ascend_sim(monkeypatch, peers, rank=0, enable_accounting=False)
            out = coll.all_reduce_order_free(peers[0], op=op)
            assert torch.isnan(out).all()


def test_strict_max_workspace_bytes_enforcement_contract_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: max_workspace_bytes below minimum feasible fails closed; valid spec caps allocation."""
    # world_size=4, fp32 -> min gather workspace = 4 * 4 = 16 bytes; 8 must fail closed.
    with pytest.raises(CollectiveContractError, match="minimum feasible gather workspace"):
        build_ascend_tp_sum_spec(
            "layers.0.o_proj.tp_reduce",
            world_size=4,
            wire_dtype="fp32",
            max_workspace_bytes=8,
        )

    # Collective with max_workspace_bytes=8 rejects fp32 (needs 16B) at execution time.
    fp32_peers = [torch.ones(8, dtype=torch.float32) for _ in range(4)]
    coll_8b, _ = _make_ascend_sim(monkeypatch, fp32_peers, rank=0, max_workspace_bytes=8)
    with pytest.raises(ValueError, match="minimum feasible gather workspace"):
        coll_8b.all_reduce(fp32_peers[0])

    # Collective with larger 256B cap still strictly respects a tighter spec.max_workspace_bytes=16.
    bf16_peers = [torch.ones(64, dtype=torch.bfloat16) for _ in range(4)]
    coll_256b, _ = _make_ascend_sim(monkeypatch, bf16_peers, rank=0, max_workspace_bytes=256)
    tight_spec = build_ascend_tp_sum_spec(
        "layers.0.o_proj.tp_reduce",
        world_size=4,
        wire_dtype="bf16",
        max_workspace_bytes=16,
    )
    out = coll_256b.all_reduce(bf16_peers[0], spec=tight_spec)
    assert _bitwise_equal(out, torch.full((64,), 4.0, dtype=torch.bfloat16))
    assert coll_256b.workspace_size_bytes <= 16
    assert coll_256b.accounting.summary()["max_gather_workspace_bytes"] <= 16


def test_verify_signatures_first_call_rejects_dynamic_order_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: non-'always' signature policy rejects per-call order override."""
    peers = [torch.ones(4, dtype=torch.bfloat16) for _ in range(2)]
    fake = _FakeDistributed(peers, rank=0)
    monkeypatch.setattr(hccl_mod, "dist", fake)
    coll = AscendDeterministicCollective(
        group=object(),
        device="cpu",
        allow_cpu_simulation=True,
        strict=False,
        verify_signatures="first_call",
        reduction_order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
    )
    with pytest.raises(CollectiveContractError, match="verify_signatures='always'"):
        coll.all_reduce(peers[0], order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1)


def _gloo_interleaved_order_mismatch_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=2),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            x = torch.tensor([1.0, 2.0**-9], dtype=torch.bfloat16)
            # Warm BOTH orders cleanly across all 4 ranks first.
            coll.all_reduce(x, order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1)
            coll.all_reduce(x, order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1)

            # Now interleave mismatched orders: ranks 0,2 vs ranks 1,3.
            chosen = (
                CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1
                if rank % 2 == 0
                else CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1
            )
            with pytest.raises(ValueError, match="matching shapes and dtypes"):
                coll.all_reduce(x, order=chosen)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_interleaved_order_mismatch_fails_closed() -> None:
    """P1-1 regression: 4-rank Gloo interleaved order mismatch fails closed on all ranks."""
    mp.spawn(
        _gloo_interleaved_order_mismatch_worker,
        args=(_find_free_port(),),
        nprocs=4,
        join=True,
    )


def _gloo_empty_vs_nonempty_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=2),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            empty = torch.empty((0, 8), dtype=torch.bfloat16)
            nonempty = torch.ones((2, 8), dtype=torch.bfloat16)

            # All ranks empty -> succeeds cleanly on all ops.
            assert coll.all_reduce(empty).shape == (0, 8)
            assert coll.reduce_scatter(empty).shape == (0, 8)
            assert coll.all_gather(empty).shape == (0, 8)
            assert coll.all_reduce_order_free(empty, op="max").shape == (0, 8)

            # Rank 0 empty vs rank 1 non-empty -> fails closed cleanly on BOTH ranks without hang.
            local = empty if rank == 0 else nonempty
            for fn in (
                lambda t: coll.all_reduce(t),
                lambda t: coll.reduce_scatter(t),
                lambda t: coll.all_gather(t),
                lambda t: coll.all_reduce_order_free(t, op="max"),
            ):
                with pytest.raises(ValueError, match="matching shapes and dtypes"):
                    fn(local)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_empty_vs_nonempty_fails_closed_without_hang() -> None:
    """P1-2 regression: rank 0 empty vs rank 1 non-empty fails closed without timeout."""
    mp.spawn(
        _gloo_empty_vs_nonempty_worker,
        args=(_find_free_port(),),
        nprocs=2,
        join=True,
    )


def _gloo_many_batch_validation_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            t0 = torch.ones((4, 8), dtype=torch.bfloat16)
            t1 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
            t1_bad_shape = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
            t1_bad_dtype = torch.full((4, 8), 2.0, dtype=torch.float32)

            # 1. All ranks pass [] -> fail closed with ValueError atomically on every rank.
            with pytest.raises(ValueError, match="requires at least one input"):
                coll.reduce_scatter_many([])
            with pytest.raises(ValueError, match="requires at least one input"):
                coll.all_gather_many([])

            # Valid non-empty calls return tuples matching CUDA ABI.
            rs_ok = coll.reduce_scatter_many([t0])
            ag_ok = coll.all_gather_many([t0])
            assert isinstance(rs_ok, tuple) and len(rs_ok) == 1
            assert isinstance(ag_ok, tuple) and len(ag_ok) == 1

            # 2. Mismatched sequence lengths where tensor 0 matches ([t0] vs [t0, t1]).
            seq_len_mismatch = [t0] if rank == 0 else [t0, t1]
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.reduce_scatter_many(seq_len_mismatch)
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.all_gather_many(seq_len_mismatch)

            # 3. Empty sequence [] vs non-empty [t0] across ranks -> both fail closed atomically.
            empty_vs_nonempty = [] if rank == 0 else [t0]
            with pytest.raises(ValueError):
                coll.reduce_scatter_many(empty_vs_nonempty)
            with pytest.raises(ValueError):
                coll.all_gather_many(empty_vs_nonempty)

            # 4. reduce_scatter_many with mismatched order across ranks.
            order = (
                CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1
                if rank == 0
                else CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1
            )
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.reduce_scatter_many([t0, t1], order=order)

            # 5. Equal-length sequences where 2nd tensor differs in shape or dtype.
            seq_shape_mismatch = [t0, t1] if rank == 0 else [t0, t1_bad_shape]
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.reduce_scatter_many(seq_shape_mismatch)
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.all_gather_many(seq_shape_mismatch)

            seq_dtype_mismatch = [t0, t1] if rank == 0 else [t0, t1_bad_dtype]
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.reduce_scatter_many(seq_dtype_mismatch)
            with pytest.raises(ValueError, match="matching tensor sequences"):
                coll.all_gather_many(seq_dtype_mismatch)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_many_batch_signature_validation_bounded_timeout() -> None:
    """Supplemental P1 regression: *_many batch validation fails closed without hang."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_many_batch_validation_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out during *_many validation")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def _gloo_unilateral_local_error_retry_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            # 1. RS many: rank 0 valid (1/2), rank 1 invalid 2nd tensor (3 rows) -> BOTH raise,
            #    then immediate retry (100 / 200) must produce 300 (NOT 201), plus 3rd call.
            rs_t0 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            rs_t1 = (
                torch.full((4, 4), 1.0, dtype=torch.float32)
                if rank == 0
                else torch.full((3, 4), 2.0, dtype=torch.float32)
            )
            with pytest.raises(ValueError):
                coll.reduce_scatter_many([rs_t0, rs_t1])

            retry_val = 100.0 if rank == 0 else 200.0
            r0, r1 = coll.reduce_scatter_many(
                [
                    torch.full((4, 4), retry_val, dtype=torch.float32),
                    torch.full((4, 4), retry_val, dtype=torch.float32),
                ]
            )
            assert torch.equal(r0, torch.full((2, 4), 300.0, dtype=torch.float32))
            assert torch.equal(r1, torch.full((2, 4), 300.0, dtype=torch.float32))

            # Follow-up call confirms peers remain synchronized (no stale handshake / timeout).
            (r_follow,) = coll.reduce_scatter_many(
                [torch.full((4, 4), 5.0 if rank == 0 else 7.0, dtype=torch.float32)]
            )
            assert torch.equal(r_follow, torch.full((2, 4), 12.0, dtype=torch.float32))

            # 2. AG many: rank 0 valid (1/2), rank 1 scalar 2nd tensor -> BOTH raise,
            #    then immediate retry (100 / 200) must produce [100, 200] (NOT [1, 200]).
            ag_t0 = torch.full((2, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            ag_t1 = (
                torch.full((2, 4), 1.0, dtype=torch.float32)
                if rank == 0
                else torch.tensor(2.0, dtype=torch.float32)
            )
            with pytest.raises(ValueError):
                coll.all_gather_many([ag_t0, ag_t1])

            g0, g1 = coll.all_gather_many(
                [
                    torch.full((2, 4), retry_val, dtype=torch.float32),
                    torch.full((2, 4), retry_val, dtype=torch.float32),
                ]
            )
            expected_ag = torch.cat(
                [
                    torch.full((2, 4), 100.0, dtype=torch.float32),
                    torch.full((2, 4), 200.0, dtype=torch.float32),
                ],
                dim=0,
            )
            assert torch.equal(g0, expected_ag)
            assert torch.equal(g1, expected_ag)

            # Follow-up call confirms no desync/timeout.
            (g_follow,) = coll.all_gather_many(
                [torch.full((2, 4), 11.0 if rank == 0 else 22.0, dtype=torch.float32)]
            )
            assert torch.equal(
                g_follow,
                torch.cat(
                    [
                        torch.full((2, 4), 11.0, dtype=torch.float32),
                        torch.full((2, 4), 22.0, dtype=torch.float32),
                    ],
                    dim=0,
                ),
            )

            # 3. Same-shape non-contiguous 2nd tensor in hccl.py (*_many) -> BOTH raise,
            #    then subsequent valid call succeeds cleanly.
            nc_t0 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            nc_t1 = (
                torch.full((4, 4), 1.0, dtype=torch.float32)
                if rank == 0
                else torch.full((4, 4), 2.0, dtype=torch.float32).t()
            )
            with pytest.raises(ValueError):
                coll.reduce_scatter_many([nc_t0, nc_t1])
            with pytest.raises(ValueError):
                coll.all_gather_many([nc_t0, nc_t1])

            (ok_after_nc,) = coll.all_gather_many(
                [torch.full((2, 4), 33.0 if rank == 0 else 44.0, dtype=torch.float32)]
            )
            assert torch.equal(
                ok_after_nc,
                torch.cat(
                    [
                        torch.full((2, 4), 33.0, dtype=torch.float32),
                        torch.full((2, 4), 44.0, dtype=torch.float32),
                    ],
                    dim=0,
                ),
            )

        # 4. Same-shape non-contiguous 2nd tensor in DeterministicCollective NPU path
        #    (algorithms/collectives.py) over real 2-rank Gloo.
        det_coll = collectives_mod.DeterministicCollective.__new__(
            collectives_mod.DeterministicCollective
        )
        det_coll.world_size = 2
        det_coll.rank = rank
        det_coll.max_size_bytes = 4096
        det_coll.max_workspace_bytes = 4096
        det_coll.device = torch.device("cpu")
        det_coll.group = dist.group.WORLD
        det_coll._backend = "npu"

        def _fake_stage(handle: int, inp: torch.Tensor) -> None:
            del handle
            det_coll._staging[: inp.numel() * inp.element_size()].view(inp.dtype).copy_(
                inp.view(-1)
            )

        det_coll._extension = SimpleNamespace(
            deterministic_collective_create=lambda staging, ws, r: 123,
            deterministic_collective_destroy=lambda handle: None,
            deterministic_collective_stage=_fake_stage,
            deterministic_collective_reduce=lambda handle, g, o, off: None,
        )
        def _sync() -> None:
            dist.barrier(group=dist.group.WORLD)

        det_coll._synchronize_ranks = _sync  # type: ignore[method-assign]
        det_coll._create_npu_state()

        det_t0 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
        det_t1 = (
            torch.full((4, 4), 1.0, dtype=torch.float32)
            if rank == 0
            else torch.full((4, 4), 2.0, dtype=torch.float32).t()
        )
        with pytest.raises(ValueError):
            det_coll.all_gather_many((det_t0, det_t1))

        (det_ok,) = det_coll.all_gather_many(
            (torch.full((2, 4), 55.0 if rank == 0 else 66.0, dtype=torch.float32),)
        )
        assert torch.equal(
            det_ok,
            torch.cat(
                [
                    torch.full((2, 4), 55.0, dtype=torch.float32),
                    torch.full((2, 4), 66.0, dtype=torch.float32),
                ],
                dim=0,
            ),
        )
        det_coll._handle = 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_unilateral_local_error_retry_no_desync() -> None:
    """Atomic handshake regression: unilateral local errors never corrupt retries or hang."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_unilateral_local_error_retry_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out after unilateral local error")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def _gloo_four_p1_regressions_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=32,  # Forces multi-chunk comm on (4, 4) float32 tensors
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            # 1. Cross-item memory aliasing: outs[0] overlaps inputs[1][:2]
            rs_in0 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            rs_in1 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            rs_out0 = rs_in1[:2]  # Aliases inputs[1] storage!
            rs_out1 = torch.empty((2, 4), dtype=torch.float32)
            out0, out1 = coll.reduce_scatter_many([rs_in0, rs_in1], outs=[rs_out0, rs_out1])
            assert torch.equal(out0, torch.full((2, 4), 3.0, dtype=torch.float32))
            assert torch.equal(out1, torch.full((2, 4), 3.0, dtype=torch.float32))

            ag_in0 = torch.full((2, 4), 10.0 if rank == 0 else 20.0, dtype=torch.float32)
            ag_in1 = torch.full((4, 4), 30.0 if rank == 0 else 40.0, dtype=torch.float32)
            ag_out0 = ag_in1  # Shape (4, 4) aliases ag_in1!
            ag_out1 = torch.empty((8, 4), dtype=torch.float32)
            ag0, ag1 = coll.all_gather_many([ag_in0, ag_in1], outs=[ag_out0, ag_out1])
            expected_ag1 = torch.cat(
                [
                    torch.full((4, 4), 30.0, dtype=torch.float32),
                    torch.full((4, 4), 40.0, dtype=torch.float32),
                ],
                dim=0,
            )
            assert torch.equal(ag1, expected_ag1)
            expected_ag0 = torch.cat(
                [
                    torch.full((2, 4), 10.0, dtype=torch.float32),
                    torch.full((2, 4), 20.0, dtype=torch.float32),
                ],
                dim=0,
            )
            assert torch.equal(ag0, expected_ag0)

            # 2. Unilateral None sequence in hccl.py -> BOTH raise, retry yields exact values
            valid_rs = [torch.full((4, 4), 1.0, dtype=torch.float32)]
            with pytest.raises((TypeError, ValueError)):
                coll.reduce_scatter_many(valid_rs if rank == 0 else None)  # type: ignore[arg-type]
            retry_v = 100.0 if rank == 0 else 200.0
            (rs_retry,) = coll.reduce_scatter_many([torch.full((4, 4), retry_v)])
            assert torch.equal(rs_retry, torch.full((2, 4), 300.0, dtype=torch.float32))

            valid_ag = [torch.full((2, 4), 1.0, dtype=torch.float32)]
            with pytest.raises((TypeError, ValueError)):
                coll.all_gather_many(valid_ag if rank == 0 else None)  # type: ignore[arg-type]
            (ag_retry,) = coll.all_gather_many([torch.full((2, 4), retry_v)])
            expected_ag_retry = torch.cat(
                [torch.full((2, 4), 100.0), torch.full((2, 4), 200.0)], dim=0
            )
            assert torch.equal(ag_retry, expected_ag_retry)

            # 3. Unilateral CP local_lse shape error -> BOTH raise, retry yields 150 (NOT 100.5)
            cp_out = torch.full((1, 1, 2, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            cp_lse_good = torch.zeros((1, 1, 2), dtype=torch.float32)
            cp_lse_bad = torch.zeros((1, 1, 3), dtype=torch.float32)
            with pytest.raises((ValueError, CollectiveContractError)):
                coll.merge_cp_attention_partials(
                    cp_out,
                    cp_lse_good if rank == 0 else cp_lse_bad,
                    global_block_index=rank,
                )
            # Immediate retry with equal LSE (0.0) and values 100 / 200 -> exact mean 150.0
            cp_out_retry = torch.full((1, 1, 2, 4), retry_v, dtype=torch.float32)
            merged_out, _ = coll.merge_cp_attention_partials(
                cp_out_retry, cp_lse_good, global_block_index=rank
            )
            assert torch.equal(merged_out, torch.full((1, 1, 2, 4), 150.0, dtype=torch.float32))
            # Follow-up CP merge confirms no stale handshake / timeout
            merged_follow, _ = coll.merge_cp_attention_partials(
                torch.full((1, 1, 2, 4), 10.0 if rank == 0 else 20.0, dtype=torch.float32),
                cp_lse_good,
                global_block_index=rank,
            )
            assert torch.equal(merged_follow, torch.full((1, 1, 2, 4), 15.0, dtype=torch.float32))

            # 4. Unilateral requires_grad=True leaf out tensor -> BOTH raise pre-handshake
            #    across chunked all_reduce, reduce_scatter, all_gather, and *_many
            ar_in = torch.full((4, 4), retry_v, dtype=torch.float32)
            leaf_ar_out = torch.empty((4, 4), dtype=torch.float32, requires_grad=(rank == 1))
            with pytest.raises((RuntimeError, ValueError)):
                coll.all_reduce(ar_in, out=leaf_ar_out)
            ar_ok = coll.all_reduce(ar_in)
            assert torch.equal(ar_ok, torch.full((4, 4), 300.0, dtype=torch.float32))

            leaf_rs_out = torch.empty((2, 4), dtype=torch.float32, requires_grad=(rank == 1))
            with pytest.raises((RuntimeError, ValueError)):
                coll.reduce_scatter(ar_in, out=leaf_rs_out)
            assert torch.equal(
                coll.reduce_scatter(ar_in), torch.full((2, 4), 300.0, dtype=torch.float32)
            )

            ag_s_in = torch.full((2, 4), retry_v, dtype=torch.float32)
            leaf_ag_out = torch.empty((4, 4), dtype=torch.float32, requires_grad=(rank == 1))
            with pytest.raises((RuntimeError, ValueError)):
                coll.all_gather(ag_s_in, out=leaf_ag_out)
            assert torch.equal(coll.all_gather(ag_s_in), expected_ag_retry)

            with pytest.raises((RuntimeError, ValueError)):
                coll.reduce_scatter_many([ar_in], outs=[leaf_rs_out])
            (rs_many_ok,) = coll.reduce_scatter_many([ar_in])
            assert torch.equal(rs_many_ok, torch.full((2, 4), 300.0, dtype=torch.float32))

        # 5. algorithms/collectives.py DeterministicCollective NPU path:
        #    unilateral None sequence + requires_grad=True leaf out -> BOTH raise + clean retry
        det_coll = collectives_mod.DeterministicCollective.__new__(
            collectives_mod.DeterministicCollective
        )
        det_coll.world_size = 2
        det_coll.rank = rank
        det_coll.max_size_bytes = 4096
        det_coll.max_workspace_bytes = 32
        det_coll.device = torch.device("cpu")
        det_coll.group = dist.group.WORLD
        det_coll._backend = "npu"

        def _fake_stage(handle: int, inp: torch.Tensor) -> None:
            del handle
            det_coll._staging[: inp.numel() * inp.element_size()].view(inp.dtype).copy_(
                inp.view(-1)
            )

        det_coll._extension = SimpleNamespace(
            deterministic_collective_create=lambda staging, ws, r: 456,
            deterministic_collective_destroy=lambda handle: None,
            deterministic_collective_stage=_fake_stage,
            deterministic_collective_reduce=lambda handle, g, o, off: None,
        )

        def _sync() -> None:
            dist.barrier(group=dist.group.WORLD)

        det_coll._synchronize_ranks = _sync  # type: ignore[method-assign]
        det_coll._create_npu_state()

        retry_v = 100.0 if rank == 0 else 200.0
        with pytest.raises((TypeError, ValueError)):
            det_coll.all_gather_many(
                (torch.full((2, 4), 1.0),) if rank == 0 else None  # type: ignore[arg-type]
            )
        (det_ag_ok,) = det_coll.all_gather_many((torch.full((2, 4), retry_v),))
        assert torch.equal(
            det_ag_ok,
            torch.cat([torch.full((2, 4), 100.0), torch.full((2, 4), 200.0)], dim=0),
        )

        with pytest.raises((TypeError, ValueError)):
            det_coll.reduce_scatter_many(
                (torch.full((4, 4), 1.0),) if rank == 0 else None  # type: ignore[arg-type]
            )
        (det_rs_ok,) = det_coll.reduce_scatter_many((torch.full((4, 4), retry_v),))
        assert torch.equal(det_rs_ok, torch.full((2, 4), 300.0, dtype=torch.float32))

        det_leaf_out = torch.empty((4, 4), dtype=torch.float32, requires_grad=(rank == 1))
        with pytest.raises((RuntimeError, ValueError)):
            det_coll.all_reduce(torch.full((4, 4), retry_v), out=det_leaf_out)
        assert torch.equal(
            det_coll.all_reduce(torch.full((4, 4), retry_v)),
            torch.full((4, 4), 300.0, dtype=torch.float32),
        )
        det_coll._handle = 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_four_p1_regressions() -> None:
    """Bounded-timeout 2-rank Gloo regression for aliasing, None seq, CP merge, leaf out."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_four_p1_regressions_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out in 4-P1 regression test")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def _gloo_p1_p2_overlap_and_nonleaf_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=16,  # Tight 16-byte gather cap (2 ranks * 4B * 2 elems)
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            in0 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            in1 = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)

            # 1a. Full output overlap [buf, buf] in RS many (unilateral on rank 1) -> BOTH raise
            buf_full = torch.empty((2, 4), dtype=torch.float32)
            outs_full = (
                [torch.empty((2, 4)), torch.empty((2, 4))] if rank == 0 else [buf_full, buf_full]
            )
            with pytest.raises(ValueError):
                coll.reduce_scatter_many([in0, in1], outs=outs_full)
            r0, r1 = coll.reduce_scatter_many([in0, in1])
            assert torch.equal(r0, torch.full((2, 4), 3.0))
            assert torch.equal(r1, torch.full((2, 4), 3.0))

            # 1b. Partial output overlap [buf[:2], buf[1:3]] in RS many -> BOTH raise + clean retry
            buf_part = torch.empty((3, 4), dtype=torch.float32)
            outs_part = (
                [torch.empty((2, 4)), torch.empty((2, 4))]
                if rank == 0
                else [buf_part[:2], buf_part[1:3]]
            )
            with pytest.raises(ValueError):
                coll.reduce_scatter_many([in0, in1], outs=outs_part)
            r0, r1 = coll.reduce_scatter_many([in0, in1])
            assert torch.equal(r0, torch.full((2, 4), 3.0))
            assert torch.equal(r1, torch.full((2, 4), 3.0))

            # 1c. Partial output overlap in AG many (unilateral on rank 1) -> BOTH raise + retry
            ag_in = torch.full((2, 2), 10.0 if rank == 0 else 20.0, dtype=torch.float32)
            ag_buf = torch.empty((6, 2), dtype=torch.float32)
            ag_outs = (
                [torch.empty((4, 2)), torch.empty((4, 2))]
                if rank == 0
                else [ag_buf[:4], ag_buf[2:6]]
            )
            with pytest.raises(ValueError):
                coll.all_gather_many([ag_in, ag_in], outs=ag_outs)
            g0, g1 = coll.all_gather_many([ag_in, ag_in])
            expected_ag = torch.cat([torch.full((2, 2), 10.0), torch.full((2, 2), 20.0)], dim=0)
            assert torch.equal(g0, expected_ag)
            assert torch.equal(g1, expected_ag)

            # 2a. Non-leaf requires_grad=True chunk() view as out (unilateral on rank 1) in hccl.py
            non_leaf_base = torch.ones((8, 4), dtype=torch.float32, requires_grad=True) * 2.0
            non_leaf_chunk = non_leaf_base.chunk(2, dim=0)[0]
            assert not non_leaf_chunk.is_leaf
            ar_out = torch.empty((4, 4)) if rank == 0 else non_leaf_chunk
            with pytest.raises((RuntimeError, ValueError)):
                coll.all_reduce(in0, out=ar_out)
            assert torch.equal(coll.all_reduce(in0), torch.full((4, 4), 3.0))

            # 3. Empty (4, 0) expanded view accepted cleanly without false rejection
            empty_exp_in = torch.empty((1, 0), dtype=torch.float32).expand(4, 0)
            empty_exp_out = torch.empty((1, 0), dtype=torch.float32).expand(4, 0)
            assert coll.all_reduce(empty_exp_in, out=empty_exp_out).shape == (4, 0)

        # 2b. Non-leaf requires_grad=True chunk() view in algorithms/collectives.py NPU path
        det_coll = collectives_mod.DeterministicCollective.__new__(
            collectives_mod.DeterministicCollective
        )
        det_coll.world_size = 2
        det_coll.rank = rank
        det_coll.max_size_bytes = 4096
        det_coll.max_workspace_bytes = 32
        det_coll.device = torch.device("cpu")
        det_coll.group = dist.group.WORLD
        det_coll._backend = "npu"

        def _fake_stage(handle: int, inp: torch.Tensor) -> None:
            del handle
            det_coll._staging[: inp.numel() * inp.element_size()].view(inp.dtype).copy_(
                inp.view(-1)
            )

        det_coll._extension = SimpleNamespace(
            deterministic_collective_create=lambda staging, ws, r: 789,
            deterministic_collective_destroy=lambda handle: None,
            deterministic_collective_stage=_fake_stage,
            deterministic_collective_reduce=lambda handle, g, o, off: None,
        )

        def _sync() -> None:
            dist.barrier(group=dist.group.WORLD)

        det_coll._synchronize_ranks = _sync  # type: ignore[method-assign]
        det_coll._create_npu_state()

        det_in = torch.full((4, 4), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
        non_leaf_base2 = torch.ones((8, 4), dtype=torch.float32, requires_grad=True) * 2.0
        non_leaf_chunk2 = non_leaf_base2.chunk(2, dim=0)[0]
        det_out = torch.empty((4, 4)) if rank == 0 else non_leaf_chunk2
        with pytest.raises((RuntimeError, ValueError)):
            det_coll.all_reduce(det_in, out=det_out)
        assert torch.equal(det_coll.all_reduce(det_in), torch.full((4, 4), 3.0))
        det_coll._handle = 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_overlapping_outs_nonleaf_grad_and_empty_expanded() -> None:
    """Bounded-timeout 2-rank Gloo test for P1-1, P1-2, P2-1."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_p1_p2_overlap_and_nonleaf_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out in overlap/nonleaf test")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def test_disjoint_slices_and_exact_inplace_avoid_unnecessary_snapshot_clones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-2 & P2-3: disjoint slices and exact in-place all_reduce do not clone snapshots."""
    buf = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    in_slice = buf[:4]
    out_slice = buf[4:8]
    assert not hccl_mod._tensors_overlap(in_slice, out_slice)
    assert hccl_mod._tensors_overlap(buf[:4], buf[2:6])
    assert not hccl_mod._tensors_overlap(torch.empty((0, 4)), buf[:4])

    peers = [in_slice.clone(), torch.full((4, 4), 10.0, dtype=torch.float32)]
    coll, _ = _make_ascend_sim(
        monkeypatch, peers, rank=0, max_workspace_bytes=16, enable_accounting=False
    )

    clone_calls = 0
    orig_clone = torch.Tensor.clone

    def _counting_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    # Baseline (out=None): zero input snapshot clones (only fixed_tree_reduce internal work)
    monkeypatch.setattr(torch.Tensor, "clone", _counting_clone)
    clone_calls = 0
    baseline_out = coll.all_reduce(in_slice)
    baseline_clones = clone_calls

    # Disjoint slice all_reduce: same clone count as baseline (no extra snapshot clone)
    clone_calls = 0
    coll.all_reduce(in_slice, out=out_slice)
    disjoint_clones = clone_calls

    # Exact in-place all_reduce(x, out=x): same clone count as baseline
    exact_x = orig_clone(in_slice)
    clone_calls = 0
    coll.all_reduce(exact_x, out=exact_x)
    inplace_clones = clone_calls

    # Partially overlapping slice all_reduce: requires exactly one extra input snapshot clone
    overlap_buf = orig_clone(buf)
    clone_calls = 0
    coll.all_reduce(overlap_buf[:4], out=overlap_buf[2:6])
    overlap_clones = clone_calls
    monkeypatch.setattr(torch.Tensor, "clone", orig_clone)

    expected = peers[0] + peers[1]
    assert torch.equal(baseline_out, expected)
    assert torch.equal(out_slice, expected)
    assert torch.equal(exact_x, expected)
    assert torch.equal(overlap_buf[2:6], expected)
    assert disjoint_clones == baseline_clones
    assert inplace_clones == baseline_clones
    assert overlap_clones == baseline_clones + 1


def _gloo_dlpack_overlap_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=16,  # 16B = 2 ranks * 4B * 2 elems -> 4 chunks for 8-elem float32
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            # 1a. DLPack overlapping outs in reduce_scatter_many (unilateral on rank 1)
            rs_in0 = torch.full((4,), 1.0 if rank == 0 else 2.0, dtype=torch.float32)
            rs_in1 = torch.full((4,), 10.0 if rank == 0 else 20.0, dtype=torch.float32)
            rs_buf = torch.empty((3,), dtype=torch.float32)
            rs_dlpack_shifted = torch.from_dlpack(rs_buf[1:])  # shape (2,), overlaps rs_buf[:2]
            rs_outs = (
                [torch.empty((2,)), torch.empty((2,))]
                if rank == 0
                else [rs_buf[:2], rs_dlpack_shifted]
            )
            with pytest.raises(ValueError):
                coll.reduce_scatter_many([rs_in0, rs_in1], outs=rs_outs)
            r0, r1 = coll.reduce_scatter_many([rs_in0, rs_in1])
            assert torch.equal(r0, torch.tensor([3.0, 3.0], dtype=torch.float32))
            assert torch.equal(r1, torch.tensor([30.0, 30.0], dtype=torch.float32))

            # 1b. DLPack overlapping outs in all_gather_many (unilateral on rank 1)
            ag_in = torch.full((1,), 5.0 if rank == 0 else 7.0, dtype=torch.float32)
            ag_buf = torch.empty((3,), dtype=torch.float32)
            ag_dlpack_shifted = torch.from_dlpack(ag_buf[1:])  # shape (2,), overlaps ag_buf[:2]
            ag_outs = (
                [torch.empty((2,)), torch.empty((2,))]
                if rank == 0
                else [ag_buf[:2], ag_dlpack_shifted]
            )
            with pytest.raises(ValueError):
                coll.all_gather_many([ag_in, ag_in], outs=ag_outs)
            g0, g1 = coll.all_gather_many([ag_in, ag_in])
            expected_ag = torch.tensor([5.0, 7.0], dtype=torch.float32)
            assert torch.equal(g0, expected_ag)
            assert torch.equal(g1, expected_ag)

            # 2. DLPack shifted input/out in 16-byte chunked all_reduce:
            #    rank 0 has [0,1,2,3,4,5,6,7], rank 1 has [1,2,3,4,5,6,7,8]
            #    -> exact sum is [1,3,5,7,9,11,13,15] (NOT [1,3,3,6,7,11,13,18]).
            buf = torch.zeros((9,), dtype=torch.float32)
            buf[:8].copy_(torch.arange(rank, rank + 8, dtype=torch.float32))
            ar_in = buf[0:8]
            ar_out = torch.from_dlpack(buf[1:9])
            assert hccl_mod._tensors_overlap(ar_in, ar_out)
            res = coll.all_reduce(ar_in, out=ar_out)
            expected_sum = torch.tensor(
                [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0], dtype=torch.float32
            )
            assert torch.equal(res, expected_sum)
            assert torch.equal(buf[1:9], expected_sum)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_dlpack_overlap_and_chunked_all_reduce() -> None:
    """P1 regression: DLPack shifted views detected by absolute byte-span overlap."""
    # 3. Disjoint DLPack views must NOT be flagged as overlapping.
    disjoint_buf = torch.arange(8, dtype=torch.float32)
    assert not hccl_mod._tensors_overlap(
        disjoint_buf[:4], torch.from_dlpack(disjoint_buf[4:8])
    )
    assert hccl_mod._tensors_overlap(
        disjoint_buf[:5], torch.from_dlpack(disjoint_buf[4:8])
    )

    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_dlpack_overlap_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out in DLPack overlap test")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def test_cross_rank_order_mismatch_fails_closed_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-6: mismatched reduction_order across ranks must fail signature check."""
    peers = [torch.ones(4, 2, dtype=torch.bfloat16) for _ in range(2)]
    coll, fake = _make_ascend_sim(
        monkeypatch,
        peers,
        peer_signatures=[
            ("all_reduce:fixed_tree_per_add_round_v1", (4, 2), "torch.bfloat16", 8),
            ("all_reduce:ascend_fixed_tree_fp32_acc_v1", (4, 2), "torch.bfloat16", 8),
        ],
    )
    with pytest.raises(ValueError, match="matching shapes and dtypes"):
        coll.all_reduce(peers[0], order=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1)
    assert fake.gather_calls == 0


# ---------------------------------------------------------------------------
# 8. Unified Dispatch (create_deterministic_collective / collective_for_group)
#    & DeterministicCollective NPU Path Fixes
# ---------------------------------------------------------------------------


def test_factory_and_collective_for_group_dispatch_to_ascend_on_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: create_deterministic_collective and collective_for_group use Ascend on NPU."""
    sentinel = SimpleNamespace(max_size_bytes=4096)
    calls: list[dict[str, Any]] = []

    def fake_ascend(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return sentinel

    fake_dist = SimpleNamespace(get_rank=lambda group=None: 0, get_world_size=lambda group=None: 2)
    fake_npu = SimpleNamespace(current_device=lambda: 3)

    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", fake_ascend)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)
    monkeypatch.setattr(collectives_mod.torch, "npu", fake_npu, raising=False)
    collectives_mod._COLLECTIVES.clear()

    group = object()
    created = collectives_mod.create_deterministic_collective(
        group=group, device=3, max_size_bytes=2048
    )
    assert created is sentinel
    cached = collectives_mod.collective_for_group(
        group, min_size_bytes=1024, minimum_capacity_bytes=4096
    )
    assert cached is sentinel
    assert len(calls) == 2
    assert str(calls[1]["device"]) == "npu:3"
    collectives_mod._COLLECTIVES.clear()


def test_factory_respects_explicit_cuda_device_even_when_npu_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: explicit device='cuda:1' must route to DeterministicCollective on Ascend."""
    cuda_sentinel = object()
    ascend_sentinel = object()
    cuda_calls: list[dict[str, Any]] = []
    ascend_calls: list[dict[str, Any]] = []

    def fake_cuda(**kwargs: Any) -> object:
        cuda_calls.append(kwargs)
        return cuda_sentinel

    def fake_ascend(**kwargs: Any) -> object:
        ascend_calls.append(kwargs)
        return ascend_sentinel

    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "DeterministicCollective", fake_cuda)
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", fake_ascend)

    group = object()
    res_cuda = collectives_mod.create_deterministic_collective(
        group=group, device="cuda:1", max_size_bytes=4321
    )
    assert res_cuda is cuda_sentinel
    assert cuda_calls == [
        {
            "group": group,
            "device": "cuda:1",
            "max_size_bytes": 4321,
            "max_workspace_bytes": None,
        }
    ]
    assert ascend_calls == []

    res_none = collectives_mod.create_deterministic_collective(
        group=group, device=None, max_size_bytes=1024
    )
    res_npu = collectives_mod.create_deterministic_collective(
        group=group, device="npu:0", max_size_bytes=2048
    )
    assert res_none is ascend_sentinel
    assert res_npu is ascend_sentinel
    assert ascend_calls == [
        {"group": group, "device": None, "max_size_bytes": 1024, "max_workspace_bytes": None},
        {"group": group, "device": "npu:0", "max_size_bytes": 2048, "max_workspace_bytes": None},
    ]


def test_canonical_cp_layout_gather_many_uses_unified_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp_world = 2
    lengths = (5, 3)
    global_x = torch.arange(8 * 4, dtype=torch.bfloat16).reshape(8, 4)
    local_rows = 6
    gather_indices = packed_gather_indices(lengths, local_rows, cp_world)

    rank_shards = [torch.zeros(local_rows, 4, dtype=torch.bfloat16) for _ in range(cp_world)]
    for logical_idx, flat_pos in enumerate(gather_indices):
        r, loc = divmod(flat_pos, local_rows)
        rank_shards[r][loc] = global_x[logical_idx]

    coll, _ = _make_ascend_sim(monkeypatch, rank_shards, rank=0)
    monkeypatch.setattr(
        collectives_mod,
        "collective_for_group",
        lambda group, min_size_bytes=0: coll,
    )
    layout = CPLayout(
        order=torch.tensor(gather_indices, dtype=torch.long),
        local_rows=local_rows,
        cp_world=cp_world,
        cp_group=object(),
        tp_world=1,
        tp_group=None,
        cp_rank=0,
        tp_rank=0,
    )
    (reconstructed,) = layout.gather_many(rank_shards[0])
    assert _bitwise_equal(reconstructed, global_x)


def test_deterministic_collective_npu_chunked_reduce_and_all_gather_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1/P0-2/P0-3/P1-6: test DeterministicCollective NPU chunking, meta, and 0-numel."""
    peers = [torch.arange(1, 33, dtype=torch.float32).reshape(4, 8) * (r + 1) for r in range(2)]
    fake_dist = _FakeDistributed(peers, rank=0)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)

    staged_buf: list[torch.Tensor] = []

    def fake_stage(handle: int, inp: torch.Tensor) -> None:
        del handle
        staged_buf.clear()
        staged_buf.append(inp.clone())

    fake_ext = SimpleNamespace(
        deterministic_collective_create=lambda staging, ws, r: 999,
        deterministic_collective_destroy=lambda handle: None,
        deterministic_collective_stage=fake_stage,
        deterministic_collective_reduce=lambda handle, gathered, out, offset: None,
    )

    coll = collectives_mod.DeterministicCollective.__new__(collectives_mod.DeterministicCollective)
    coll.world_size = 2
    coll.rank = 0
    coll.max_size_bytes = 1024
    coll.max_workspace_bytes = 64  # Forces multi-chunk reduction (32*4*2 = 256B > 64B)
    coll.device = torch.device("cpu")
    coll.group = object()
    coll._backend = "npu"
    coll._extension = fake_ext
    monkeypatch.setattr(coll, "_synchronize_ranks", lambda: None)

    # P0-2: mismatched max_workspace_bytes across ranks fails closed
    monkeypatch.setattr(
        coll,
        "_exchange_meta",
        lambda meta: [meta, {**meta, "max_workspace_bytes": 128}],
    )
    with pytest.raises(ValueError, match="same max_workspace_bytes"):
        coll._create_npu_state()

    # Valid meta initialization
    monkeypatch.setattr(coll, "_exchange_meta", lambda meta: [meta, meta])
    coll._create_npu_state()
    assert coll.backend_id == "ascend_hccl_gather_fixed_tree"
    assert collectives_mod.DeterministicCollective.backend_id == "cuda_ipc_fixed_tree"

    # P0-1: chunked _run_reduction produces exact fixed-tree result without full clone
    coll._staging[: peers[0].numel() * 4].view(torch.float32).copy_(peers[0].view(-1))
    out = torch.empty_like(peers[0])
    coll._run_reduction(peers[0], out, slice_offset=0)
    assert _bitwise_equal(out, peers[0] + peers[1])
    assert fake_dist.gather_calls > 1

    # P0-3: all_gather_many works on NPU and short-circuits 0-numel
    fake_dist.gather_calls = 0
    empty = torch.empty((0, 8), dtype=torch.float32)
    (out_empty,) = coll.all_gather_many((empty,), validate_signature=False)
    assert out_empty.shape == (0, 8)
    assert fake_dist.gather_calls == 0


def test_ascend_collective_fail_closed_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDistributed([torch.ones(4), torch.ones(4)])
    monkeypatch.setattr(hccl_mod, "dist", fake)
    with pytest.raises(ValueError, match="allow_cpu_simulation=True"):
        AscendDeterministicCollective(group=object(), device="cpu")

    fake3 = _FakeDistributed([torch.ones(4)] * 3)
    monkeypatch.setattr(hccl_mod, "dist", fake3)
    with pytest.raises(ValueError, match="world_size in"):
        AscendDeterministicCollective(group=object(), device="cpu", allow_cpu_simulation=True)

    peers = [torch.ones(4, 2, dtype=torch.bfloat16), torch.ones(4, 2, dtype=torch.bfloat16)]
    coll_tiny, _ = _make_ascend_sim(monkeypatch, peers, max_workspace_bytes=2)
    with pytest.raises(ValueError, match="too small"):
        coll_tiny.all_reduce(peers[0])

    acct = CollectiveAccounting()
    with pytest.raises(CollectiveContractError, match="zero active tokens"):
        acct.record_logprob_validation(
            name="empty",
            train_logp=torch.zeros(4),
            rollout_logp=torch.zeros(4),
            threshold=1e-5,
            active_mask=torch.zeros(4, dtype=torch.bool),
        )


# ---------------------------------------------------------------------------
# 9. Multi-Process Gloo Simulation (Real ProcessGroup + Synthetic Logprob + CP Merge)
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=2),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            reduction_order=CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
            allow_cpu_simulation=True,
            enable_accounting=True,
            config_name=f"gloo_tp{world_size}",
            tp_world_size=world_size,
        ) as coll:
            # 1. Chunked all_reduce bitwise == golden oracle
            gen = torch.Generator().manual_seed(56323)
            leaves = torch.randn(world_size, 17, 9, generator=gen).to(torch.bfloat16)
            out = coll.all_reduce(leaves[rank])
            expected = fixed_tree_reduce_fp32_acc(leaves)
            assert _bitwise_equal(out, expected)

            # 2. Synthetic vocab-parallel logprob parity vs unsharded FP32 reference
            vgen = torch.Generator().manual_seed(98765)
            vocab = 32
            tokens = 8
            logits = torch.randn(tokens, vocab, generator=vgen).to(torch.bfloat16)
            targets = torch.randint(0, vocab, (tokens,), generator=vgen)
            shard = vocab // world_size
            local_logits = logits[:, rank * shard : (rank + 1) * shard].contiguous().float()
            local_max = local_logits.max(dim=-1).values
            g_max = coll.all_reduce_order_free(local_max, op="max")
            local_sum = torch.exp(local_logits - g_max.unsqueeze(-1)).sum(dim=-1)
            g_sum = coll.all_reduce(local_sum)
            in_shard = (targets >= rank * shard) & (targets < (rank + 1) * shard)
            safe_idx = (targets - rank * shard).clamp(0, shard - 1)
            local_tgt = torch.where(
                in_shard,
                local_logits.gather(-1, safe_idx.unsqueeze(-1)).squeeze(-1),
                torch.zeros(tokens, dtype=torch.float32),
            )
            g_tgt = coll.all_reduce(local_tgt)
            tp_logp = g_tgt - g_max - torch.log(g_sum)
            ref_logp = torch.log_softmax(logits.float(), dim=-1).gather(
                -1, targets.unsqueeze(-1)
            ).squeeze(-1)
            entry = coll.accounting.record_logprob_validation(
                name="gloo_synthetic_logprob",
                train_logp=tp_logp,
                rollout_logp=ref_logp,
                threshold=1e-5,
            )
            assert entry["passed"]
            assert coll.accounting.summary()["max_gather_workspace_bytes"] <= 128

            # 3. 3-Layer CP attention partial merge verification (including masked -inf block)
            all_partials = []
            for r in range(world_size):
                cgen = torch.Generator().manual_seed(111 + r)
                r_out = torch.randn(1, 2, 4, 8, generator=cgen).to(torch.bfloat16)
                r_lse = torch.randn(1, 2, 4, generator=cgen, dtype=torch.float32)
                if r == 1:
                    # Mask query row 0 on rank 1 with -inf LSE and NaN out to verify guard
                    r_out[:, :, 0, :] = float("nan")
                    r_lse[:, :, 0] = float("-inf")
                all_partials.append((world_size - 1 - r, r_out, r_lse))
            blk, local_out, local_lse = all_partials[rank]

            # Layer 1: Transport integrity (bitwise)
            gathered_out = coll.all_gather(local_out.unsqueeze(0))
            gathered_lse = coll.all_gather(local_lse.unsqueeze(0))
            for r in range(world_size):
                assert _bitwise_equal(gathered_out[r], all_partials[r][1])
                assert _bitwise_equal(gathered_lse[r], all_partials[r][2])

            # Layer 2: Same-device bitwise invariance (repeatability, cross-rank, standalone oracle)
            merged_out, merged_lse = coll.merge_cp_attention_partials(
                local_out,
                local_lse,
                global_block_index=blk,
            )
            repeat_out, repeat_lse = coll.merge_cp_attention_partials(
                local_out,
                local_lse,
                global_block_index=blk,
            )
            assert _bitwise_equal(merged_out, repeat_out)
            assert _bitwise_equal(merged_lse, repeat_lse)

            peer_outs = coll.all_gather(merged_out.unsqueeze(0))
            peer_lses = coll.all_gather(merged_lse.unsqueeze(0))
            for r in range(world_size):
                assert _bitwise_equal(peer_outs[r], merged_out)
                assert _bitwise_equal(peer_lses[r], merged_lse)

            ref_same_out, ref_same_lse = _standalone_cp_merge_same_device(
                all_partials, output_dtype=torch.bfloat16
            )
            assert _bitwise_equal(merged_out, ref_same_out)
            assert _bitwise_equal(merged_lse, ref_same_lse)

            # Layer 3: Accuracy vs independent CPU FP64 reference (contract tolerances)
            fp64_out, fp64_lse = _standalone_cp_merge_cpu_fp64(all_partials)
            cp_tol = resolve_cp_merge_accuracy_tolerance("bf16")
            assert not torch.isnan(merged_out).any()
            assert torch.allclose(
                merged_out.cpu().double(), fp64_out, atol=cp_tol.out_atol, rtol=cp_tol.out_rtol
            )
            assert torch.allclose(
                merged_lse.cpu().double(), fp64_lse, atol=cp_tol.lse_atol, rtol=cp_tol.lse_rtol
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_ascend_collective_simulation() -> None:
    mp.spawn(_gloo_worker, args=(2, _find_free_port()), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 10. Real Ascend NPU Hardware Tests (torch_npu-gated, independent CPU oracle)
# ---------------------------------------------------------------------------


def _npu_visible_count() -> int:
    try:
        import torch_npu  # noqa: F401

        return int(torch.npu.device_count())
    except Exception:
        return 0


def _npu_worker(rank: int, world_size: int, port: int) -> None:
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group(
        backend="hccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=5),
    )
    try:
        for order in (
            CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
            CollectiveOrder.ASCEND_FIXED_TREE_FP32_ACC_V1,
        ):
            with AscendDeterministicCollective(
                group=dist.group.WORLD,
                device=device,
                max_size_bytes=4 * 1024 * 1024,
                max_workspace_bytes=1024,
                reduction_order=order,
                enable_accounting=True,
            ) as coll:
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    gen = torch.Generator().manual_seed(20260563)
                    # P1-5: Independent CPU golden oracle (never NPU self-comparison)
                    leaves_cpu = torch.randn(
                        world_size, world_size * 17, 9, dtype=torch.float32, generator=gen
                    ).to(dtype=dtype)
                    local_npu = leaves_cpu[rank].to(device=device)

                    # all_reduce
                    out_ar = coll.all_reduce(local_npu)
                    exp_ar_cpu = (
                        _independent_tree_per_add_oracle(list(leaves_cpu.unbind(0)))
                        if order is CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1
                        else _independent_tree_fp32_oracle(list(leaves_cpu.unbind(0)))
                    )
                    assert _bitwise_equal(out_ar.cpu(), exp_ar_cpu)

                    # reduce_scatter
                    out_rs = coll.reduce_scatter(local_npu)
                    exp_rs_cpu = exp_ar_cpu.chunk(world_size, dim=0)[rank]
                    assert _bitwise_equal(out_rs.cpu(), exp_rs_cpu)

                    # all_gather
                    out_ag = coll.all_gather(local_npu)
                    exp_ag_cpu = torch.cat(list(leaves_cpu.unbind(0)), dim=0)
                    assert _bitwise_equal(out_ag.cpu(), exp_ag_cpu)

                # 3-Layer CP attention merge check on real Ascend NPU
                cp_spec = build_ascend_cp_attention_merge_spec(
                    site="layers.0.self_attn.cp_merge",
                    cp_world_size=world_size,
                    wire_dtype="bf16",
                )
                cp_tol = resolve_cp_merge_accuracy_tolerance("bf16")
                cp_partials_cpu = []
                for r in range(world_size):
                    cgen = torch.Generator().manual_seed(4242 + r)
                    r_out = torch.randn(1, 2, 4, 8, generator=cgen).to(torch.bfloat16)
                    r_lse = torch.randn(1, 2, 4, generator=cgen, dtype=torch.float32)
                    if r == 1:
                        r_out[:, :, 0, :] = float("nan")
                        r_lse[:, :, 0] = float("-inf")
                    cp_partials_cpu.append((world_size - 1 - r, r_out, r_lse))
                blk, lo_cpu, ll_cpu = cp_partials_cpu[rank]
                lo_npu, ll_npu = lo_cpu.to(device=device), ll_cpu.to(device=device)

                # Layer 1: HCCL transport bitwise integrity
                g_out = coll.all_gather(lo_npu.unsqueeze(0))
                g_lse = coll.all_gather(ll_npu.unsqueeze(0))
                for r in range(world_size):
                    assert _bitwise_equal(g_out[r].cpu(), cp_partials_cpu[r][1])
                    assert _bitwise_equal(g_lse[r].cpu(), cp_partials_cpu[r][2])

                # Layer 2: Same-device NPU bitwise invariance
                m_out, m_lse = coll.merge_cp_attention_partials(
                    lo_npu, ll_npu, global_block_index=blk, spec=cp_spec
                )
                rep_out, rep_lse = coll.merge_cp_attention_partials(
                    lo_npu, ll_npu, global_block_index=blk, spec=cp_spec
                )
                assert _bitwise_equal(m_out.cpu(), rep_out.cpu())
                assert _bitwise_equal(m_lse.cpu(), rep_lse.cpu())

                cp_partials_npu = [
                    (b, o.to(device=device), ls.to(device=device))
                    for b, o, ls in cp_partials_cpu
                ]
                ref_npu_out, ref_npu_lse = _standalone_cp_merge_same_device(
                    cp_partials_npu, output_dtype=torch.bfloat16
                )
                assert _bitwise_equal(m_out.cpu(), ref_npu_out.cpu())
                assert _bitwise_equal(m_lse.cpu(), ref_npu_lse.cpu())

                # Layer 3: Accuracy vs independent CPU FP64 reference
                fp64_out, fp64_lse = _standalone_cp_merge_cpu_fp64(cp_partials_cpu)
                assert not torch.isnan(m_out.cpu()).any()
                assert torch.allclose(
                    m_out.cpu().double(), fp64_out, atol=cp_tol.out_atol, rtol=cp_tol.out_rtol
                )
                assert torch.allclose(
                    m_lse.cpu().double(), fp64_lse, atol=cp_tol.lse_atol, rtol=cp_tol.lse_rtol
                )

                assert coll.accounting.summary()["max_gather_workspace_bytes"] <= 1024
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="Ascend NPU test owns its worker processes",
)
@pytest.mark.skipif(
    _npu_visible_count() < 2,
    reason="requires at least two visible Ascend NPUs with torch_npu + HCCL",
)
def test_ascend_npu_hccl_chunked_collectives() -> None:
    world_size = 8 if _npu_visible_count() >= 8 else (4 if _npu_visible_count() >= 4 else 2)
    mp.spawn(_npu_worker, args=(world_size, _find_free_port()), nprocs=world_size, join=True)


# ---------------------------------------------------------------------------
# 10. PR #1130 OpenCodeReview (OCR) Regression Tests
# ---------------------------------------------------------------------------


def test_capability_workspace_cap_checked_when_spec_workspace_is_none() -> None:
    """OCR High #1: capability.max_workspace_bytes and ORDER_FREE footprint are enforced."""
    tiny_cap = CollectiveBackendCapability(
        backend_id="tiny_ws_backend",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.SUM, CollectiveKind.ORDER_FREE),
        supported_orders=(
            CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
            CollectiveOrder.EXACT_ORDER_FREE_V1,
        ),
        supported_wire_dtypes=("bf16", "fp32"),
        max_message_bytes=1024 * 1024,
        max_workspace_bytes=1,
        supports_chunked_gather_fold=True,
    )
    sum_spec_no_ws = build_ascend_tp_sum_spec(
        site="ocr.tiny.sum",
        world_size=8,
        wire_dtype="bf16",
        max_workspace_bytes=None,
    )
    of_spec_no_ws = CollectiveSpec(
        site="ocr.tiny.order_free",
        group="tp",
        world_size=8,
        kind=CollectiveKind.ORDER_FREE,
        order=CollectiveOrder.EXACT_ORDER_FREE_V1,
        wire_dtype="bf16",
        acc_dtype="bf16",
        downcast_at="none",
        profile="ascend-tp-order-free-bf16-v1",
        max_workspace_bytes=None,
    )
    ok_sum, reasons_sum = tiny_cap.check_compatibility(sum_spec_no_ws, message_bytes=32)
    assert not ok_sum
    assert any("minimum feasible gather workspace" in r for r in reasons_sum)
    ok_of, reasons_of = tiny_cap.check_compatibility(of_spec_no_ws, message_bytes=32)
    assert not ok_of
    assert any("minimum feasible gather workspace" in r for r in reasons_of)

    no_chunk_cap = CollectiveBackendCapability(
        backend_id="no_chunk_backend",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.SUM, CollectiveKind.ORDER_FREE),
        supported_orders=(
            CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1,
            CollectiveOrder.EXACT_ORDER_FREE_V1,
        ),
        supported_wire_dtypes=("bf16", "fp32"),
        max_message_bytes=1024 * 1024,
        max_workspace_bytes=64,
        supports_chunked_gather_fold=False,
    )
    sum_spec_ws4 = build_ascend_tp_sum_spec(
        site="ocr.nochunk.sum",
        world_size=4,
        wire_dtype="bf16",
        max_workspace_bytes=None,
    )
    of_spec_ws4 = CollectiveSpec(
        site="ocr.nochunk.order_free",
        group="tp",
        world_size=4,
        kind=CollectiveKind.ORDER_FREE,
        order=CollectiveOrder.EXACT_ORDER_FREE_V1,
        wire_dtype="bf16",
        acc_dtype="bf16",
        downcast_at="none",
        profile="ascend-tp-order-free-bf16-v1",
        max_workspace_bytes=None,
    )
    of_spec_explicit_ws = CollectiveSpec(
        site="ocr.nochunk.order_free_explicit",
        group="tp",
        world_size=4,
        kind=CollectiveKind.ORDER_FREE,
        order=CollectiveOrder.EXACT_ORDER_FREE_V1,
        wire_dtype="bf16",
        acc_dtype="bf16",
        downcast_at="none",
        profile="ascend-tp-order-free-bf16-v1",
        max_workspace_bytes=64,
    )
    for spec_item in (sum_spec_ws4, of_spec_ws4, of_spec_explicit_ws):
        ok, reasons = no_chunk_cap.check_compatibility(spec_item, message_bytes=32)
        assert not ok
        assert any("chunked gather-then-fold" in r for r in reasons)


def _gloo_all_gather_overlap_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            verify_signatures="always",
        ) as coll:
            # 1. Normal slice overlap: input = buf[1:3], out = buf[0:4]
            buf = (
                torch.tensor([10.0, 11.0, 12.0, 13.0], dtype=torch.float32)
                if rank == 0
                else torch.tensor([20.0, 21.0, 22.0, 23.0], dtype=torch.float32)
            )
            expected = torch.tensor([11.0, 12.0, 21.0, 22.0], dtype=torch.float32)
            out = coll.all_gather(buf[1:3], out=buf[0:4])
            assert torch.equal(out, expected)
            assert torch.equal(buf, expected)

            # 2. Shifted DLPack view overlap: out = from_dlpack(buf2[0:4]), input = buf2[1:3]
            buf2 = (
                torch.tensor([30.0, 31.0, 32.0, 33.0], dtype=torch.float32)
                if rank == 0
                else torch.tensor([40.0, 41.0, 42.0, 43.0], dtype=torch.float32)
            )
            dl_out = torch.from_dlpack(buf2[0:4])
            expected2 = torch.tensor([31.0, 32.0, 41.0, 42.0], dtype=torch.float32)
            out2 = coll.all_gather(buf2[1:3], out=dl_out)
            assert torch.equal(out2, expected2)
            assert torch.equal(buf2, expected2)

            # 3. Shifted DLPack input overlap: input = from_dlpack(buf3[1:3]), out = buf3[0:4]
            buf3 = (
                torch.tensor([50.0, 51.0, 52.0, 53.0], dtype=torch.float32)
                if rank == 0
                else torch.tensor([60.0, 61.0, 62.0, 63.0], dtype=torch.float32)
            )
            dl_in = torch.from_dlpack(buf3[1:3])
            expected3 = torch.tensor([51.0, 52.0, 61.0, 62.0], dtype=torch.float32)
            out3 = coll.all_gather(dl_in, out=buf3[0:4])
            assert torch.equal(out3, expected3)
            assert torch.equal(buf3, expected3)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_all_gather_overlapping_out_and_dlpack() -> None:
    """OCR High #2: single-tensor all_gather clones overlapping input (slice & DLPack)."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_all_gather_overlap_worker, args=(r, port)) for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out during all_gather overlap test")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def test_strict_mode_rejects_non_always_verify_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR High #3: strict=True requires verify_signatures='always'; strict=False opts out."""
    peers = [torch.ones(4, dtype=torch.bfloat16) for _ in range(2)]
    fake = _FakeDistributed(peers, rank=0)
    monkeypatch.setattr(hccl_mod, "dist", fake)

    for policy in ("first_call", "off"):
        with pytest.raises(ValueError, match="strict=True requires verify_signatures='always'"):
            AscendDeterministicCollective(
                group=object(),
                device="cpu",
                allow_cpu_simulation=True,
                strict=True,
                verify_signatures=policy,
            )
        coll = AscendDeterministicCollective(
            group=object(),
            device="cpu",
            allow_cpu_simulation=True,
            strict=False,
            verify_signatures=policy,
        )
        assert coll.verify_signatures == policy
        coll.close()


def test_collective_for_group_separates_cuda_and_npu_cache_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR Medium #5: collective_for_group separates cuda:0 and npu:0 cache entries."""
    cuda_sentinel = SimpleNamespace(max_size_bytes=4096, kind="cuda")
    npu_sentinel = SimpleNamespace(max_size_bytes=4096, kind="npu")
    cuda_calls: list[dict[str, Any]] = []
    npu_calls: list[dict[str, Any]] = []

    def fake_cuda(**kwargs: Any) -> Any:
        cuda_calls.append(kwargs)
        return cuda_sentinel

    def fake_npu_coll(**kwargs: Any) -> Any:
        npu_calls.append(kwargs)
        return npu_sentinel

    fake_dist = SimpleNamespace(get_rank=lambda group=None: 0, get_world_size=lambda group=None: 2)
    fake_npu = SimpleNamespace(current_device=lambda: 0)

    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "DeterministicCollective", fake_cuda)
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", fake_npu_coll)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)
    monkeypatch.setattr(collectives_mod.torch, "npu", fake_npu, raising=False)
    collectives_mod._COLLECTIVES.clear()

    group = object()
    c_cuda = collectives_mod.collective_for_group(
        group, min_size_bytes=1024, minimum_capacity_bytes=4096, device="cuda:0"
    )
    c_npu = collectives_mod.collective_for_group(
        group, min_size_bytes=1024, minimum_capacity_bytes=4096, device="npu:0"
    )
    assert c_cuda is cuda_sentinel
    assert c_npu is npu_sentinel
    assert len(cuda_calls) == 1
    assert len(npu_calls) == 1
    assert cuda_calls[0]["device"] == torch.device("cuda", 0)
    assert str(npu_calls[0]["device"]) == "npu:0"

    # Second calls hit their own separate cache entries without recreating.
    assert collectives_mod.collective_for_group(group, min_size_bytes=1024, device="cuda:0") is (
        cuda_sentinel
    )
    assert collectives_mod.collective_for_group(group, min_size_bytes=1024, device="npu:0") is (
        npu_sentinel
    )
    assert len(cuda_calls) == 1
    assert len(npu_calls) == 1
    collectives_mod._COLLECTIVES.clear()


def test_cp_merge_rejects_gapped_block_indices() -> None:
    """OCR Medium #6: merge_cp_attention_partials_ordered preserves gap-free range checks."""
    out0 = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    lse0 = torch.randn(1, 2, 4, dtype=torch.float32)
    out2 = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    lse2 = torch.randn(1, 2, 4, dtype=torch.float32)

    with pytest.raises(ValueError):
        merge_cp_attention_partials_ordered(
            [(0, out0, lse0), (2, out2, lse2)],
            output_dtype=torch.bfloat16,
        )

    # Contiguous out-of-order blocks [1, 0] still merge cleanly.
    merged_out, merged_lse = merge_cp_attention_partials_ordered(
        [(1, out2, lse2), (0, out0, lse0)],
        output_dtype=torch.bfloat16,
    )
    assert merged_out.shape == out0.shape
    assert merged_lse.shape == lse0.shape


def _gloo_strict_init_and_validate_bypass_worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        # 1. Unilateral strict=True with verify_signatures="off"/"first_call" vs "always".
        for bad_policy in ("off", "first_call"):
            with pytest.raises(ValueError):
                AscendDeterministicCollective(
                    group=dist.group.WORLD,
                    device="cpu",
                    allow_cpu_simulation=True,
                    strict=True,
                    verify_signatures="always" if rank == 1 else bad_policy,
                )

        # 2. Mismatched strict=True vs strict=False across ranks.
        with pytest.raises(ValueError, match="same strict mode"):
            AscendDeterministicCollective(
                group=dist.group.WORLD,
                device="cpu",
                allow_cpu_simulation=True,
                strict=(rank == 0),
                verify_signatures="always",
            )

        # 3. Subsequent valid construction + strict=True validate_signature=False bypass tests.
        with AscendDeterministicCollective(
            group=dist.group.WORLD,
            device="cpu",
            max_size_bytes=1024 * 1024,
            max_workspace_bytes=128,
            allow_cpu_simulation=True,
            strict=True,
            verify_signatures="always",
        ) as coll:
            t = torch.tensor([rank + 1.0, rank + 2.0], dtype=torch.float32)
            assert torch.equal(
                coll.all_gather(t), torch.tensor([1.0, 2.0, 2.0, 3.0], dtype=torch.float32)
            )

            # 3a. Both ranks pass validate_signature=False with unilateral bad out.
            for op_name in ("all_reduce", "all_gather", "reduce_scatter", "all_reduce_order_free"):
                fn = getattr(coll, op_name)
                bad_out = torch.empty(9, dtype=torch.float32) if rank == 0 else None
                with pytest.raises(ValueError, match="validate_signature=False is disallowed"):
                    fn(t, out=bad_out, validate_signature=False)

            # 3b. Unilateral validate_signature=False (only rank 0 passes False, rank 1 True).
            with pytest.raises(ValueError):
                coll.all_reduce(t, validate_signature=(rank == 1))
            with pytest.raises(ValueError):
                coll.all_gather(t, validate_signature=(rank == 1))

            # 3c. *_many with validate_signature=False and [] vs [torch.empty(0)].
            for many_name in ("all_gather_many", "reduce_scatter_many"):
                fn_many = getattr(coll, many_name)
                seq = [] if rank == 0 else [torch.empty(0, dtype=torch.float32)]
                with pytest.raises(ValueError, match="validate_signature=False is disallowed"):
                    fn_many(seq, validate_signature=False)

            # 3d. merge_cp_attention_partials with validate_signature=False.
            cp_out = torch.full((1, 1, 1, 2), float(rank), dtype=torch.float32)
            cp_lse = torch.zeros((1, 1, 1), dtype=torch.float32)
            with pytest.raises(ValueError):
                coll.merge_cp_attention_partials(
                    cp_out, cp_lse, rank, validate_signature=(rank == 1)
                )

            # 3e. Immediate valid retries succeed with exact values and zero desync.
            retry_t = torch.tensor([10.0 * (rank + 1), 20.0 * (rank + 1)], dtype=torch.float32)
            assert torch.equal(
                coll.all_reduce(retry_t), torch.tensor([30.0, 60.0], dtype=torch.float32)
            )
            assert torch.equal(
                coll.all_gather(retry_t),
                torch.tensor([10.0, 20.0, 20.0, 40.0], dtype=torch.float32),
            )
            expected_rs = torch.tensor([30.0 if rank == 0 else 60.0], dtype=torch.float32)
            assert torch.equal(coll.reduce_scatter(retry_t), expected_rs)
            (rs_many_res,) = coll.reduce_scatter_many([retry_t])
            assert torch.equal(rs_many_res, expected_rs)
            (ag_many_res,) = coll.all_gather_many([retry_t])
            assert torch.equal(
                ag_many_res, torch.tensor([10.0, 20.0, 20.0, 40.0], dtype=torch.float32)
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason="multi-rank simulation owns its worker processes",
)
def test_multirank_gloo_strict_init_and_validate_signature_bypass_bounded_timeout() -> None:
    """Codex P1 regression: strict init mismatch and validate_signature=False fail atomically."""
    ctx = mp.get_context("spawn")
    port = _find_free_port()
    procs = [
        ctx.Process(target=_gloo_strict_init_and_validate_bypass_worker, args=(r, port))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker pid={p.pid} hung/timed out during strict bypass test")
        assert p.exitcode == 0, f"worker pid={p.pid} failed with exitcode={p.exitcode}"


def test_ascend_direct_staging_view_api_parity_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR High #1: Ascend exposes bounded direct-staging views like CUDA/ROCm."""
    peers = [torch.zeros(4, 2, dtype=torch.bfloat16) for _ in range(2)]
    coll, _ = _make_ascend_sim(
        monkeypatch,
        peers,
        max_size_bytes=64,
        max_workspace_bytes=64,
        enable_accounting=False,
    )
    assert callable(getattr(coll, "prepare_direct_staging_views", None))
    assert callable(getattr(coll, "direct_staging_view", None))
    assert coll.direct_staging_view((4, 2), dtype=torch.bfloat16) is None

    # (4, 2) bf16 = 16B accepted; (8, 8) bf16 = 128B exceeds the 64B cap and is skipped.
    coll.prepare_direct_staging_views([(4, 2), (8, 8), (0, 4), ()], dtype=torch.bfloat16)
    view = coll.direct_staging_view((4, 2), dtype=torch.bfloat16)
    assert isinstance(view, torch.Tensor)
    assert view.shape == (4, 2)
    assert view.dtype == torch.bfloat16
    assert view.device == coll.device
    assert view.is_contiguous()
    view.fill_(3.0)
    assert torch.equal(view, torch.full((4, 2), 3.0, dtype=torch.bfloat16))
    assert coll.direct_staging_view((8, 8), dtype=torch.bfloat16) is None
    empty_view = coll.direct_staging_view((0, 4), dtype=torch.bfloat16)
    assert empty_view is not None and empty_view.shape == (0, 4)
    scalar_view = coll.direct_staging_view((), dtype=torch.bfloat16)
    assert scalar_view is not None and scalar_view.shape == ()
    assert coll.direct_staging_view((4, 2), dtype=torch.float32) is None

    # The 256 KiB direct-staging slot cap bounds views even with large capacity budgets.
    large_coll, _ = _make_ascend_sim(
        monkeypatch,
        peers,
        max_size_bytes=1024 * 1024,
        max_workspace_bytes=1024 * 1024,
        enable_accounting=False,
    )
    too_large_shape = (1024, 129)  # 264_192 bytes > 256 KiB direct-staging cap
    large_coll.prepare_direct_staging_views([too_large_shape], dtype=torch.bfloat16)
    assert large_coll.direct_staging_view(too_large_shape, dtype=torch.bfloat16) is None
    with pytest.raises(TypeError, match="unsupported direct-staging dtype"):
        large_coll.prepare_direct_staging_views([(1, 2)], dtype=torch.int32)
    with pytest.raises(ValueError, match="non-negative"):
        large_coll.prepare_direct_staging_views([(-1, 2)], dtype=torch.bfloat16)
    large_coll.close()
    assert large_coll.direct_staging_view((1, 2), dtype=torch.bfloat16) is None
    with pytest.raises(RuntimeError, match="closed"):
        large_coll.prepare_direct_staging_views([(1, 2)], dtype=torch.bfloat16)
    coll.close()


@pytest.mark.parametrize("bad_budget", [0, -1, True, 1.5, "1024"])
def test_factory_rejects_invalid_max_workspace_bytes(
    monkeypatch: pytest.MonkeyPatch,
    bad_budget: Any,
) -> None:
    """OCR High #1: factories validate max_workspace_bytes before dispatch."""
    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        collectives_mod.create_deterministic_collective(max_workspace_bytes=bad_budget)

    fake_dist = SimpleNamespace(get_rank=lambda group=None: 0, get_world_size=lambda group=None: 2)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        collectives_mod.collective_for_group(object(), max_workspace_bytes=bad_budget)


def test_factory_forwards_max_workspace_bytes_to_every_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR High #1: create_deterministic_collective forwards the workspace budget."""
    group = object()
    calls: dict[str, list[dict[str, Any]]] = {"rccl": [], "ascend": [], "cuda": []}

    def make_fake(bucket: str) -> Any:
        def fake(**kwargs: Any) -> Any:
            calls[bucket].append(kwargs)
            return bucket

        return fake

    monkeypatch.setattr(collectives_mod, "RCCLDeterministicCollective", make_fake("rccl"))
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", make_fake("ascend"))
    monkeypatch.setattr(collectives_mod, "DeterministicCollective", make_fake("cuda"))

    monkeypatch.setattr(collectives_mod.torch.version, "hip", "6.3", raising=False)
    assert (
        collectives_mod.create_deterministic_collective(
            group=group, device="cuda:0", max_size_bytes=1024, max_workspace_bytes=4096
        )
        == "rccl"
    )

    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    assert (
        collectives_mod.create_deterministic_collective(
            group=group, device="npu:0", max_size_bytes=1024, max_workspace_bytes=4096
        )
        == "ascend"
    )

    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: False)
    assert (
        collectives_mod.create_deterministic_collective(
            group=group, device="cuda:0", max_size_bytes=1024, max_workspace_bytes=4096
        )
        == "cuda"
    )

    for bucket, device in (("rccl", "cuda:0"), ("ascend", "npu:0"), ("cuda", "cuda:0")):
        assert calls[bucket] == [
            {
                "group": group,
                "device": device,
                "max_size_bytes": 1024,
                "max_workspace_bytes": 4096,
            }
        ]


def test_collective_for_group_forwards_and_caches_max_workspace_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR High #1: workspace budget is forwarded and part of cache validation."""
    created: list[dict[str, Any]] = []

    def fake_ascend(**kwargs: Any) -> Any:
        created.append(kwargs)
        budget = kwargs.get("max_workspace_bytes")
        return SimpleNamespace(
            max_size_bytes=kwargs["max_size_bytes"],
            max_workspace_bytes=64 * 1024 * 1024 if budget is None else budget,
            backend_id="fake_ascend",
        )

    fake_dist = SimpleNamespace(get_rank=lambda group=None: 0, get_world_size=lambda group=None: 2)
    fake_npu = SimpleNamespace(current_device=lambda: 0)
    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", fake_ascend)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)
    monkeypatch.setattr(collectives_mod.torch, "npu", fake_npu, raising=False)
    collectives_mod._COLLECTIVES.clear()

    group = object()
    first = collectives_mod.collective_for_group(
        group,
        min_size_bytes=256,
        minimum_capacity_bytes=1024,
        max_workspace_bytes=2048,
    )
    assert created[-1]["max_workspace_bytes"] == 2048
    assert first.max_size_bytes == 1024

    # Same request reuses the cached entry without constructing another collective.
    same = collectives_mod.collective_for_group(
        group,
        min_size_bytes=256,
        minimum_capacity_bytes=1024,
        max_workspace_bytes=2048,
    )
    assert same is first
    assert len(created) == 1

    # A different workspace budget must not reuse the cached collective.
    second = collectives_mod.collective_for_group(
        group,
        min_size_bytes=256,
        minimum_capacity_bytes=1024,
        max_workspace_bytes=4096,
    )
    assert second is not first
    assert created[-1]["max_workspace_bytes"] == 4096
    assert len(created) == 2

    # The default (None) budget is distinct from an explicit budget.
    third = collectives_mod.collective_for_group(
        group, min_size_bytes=256, minimum_capacity_bytes=1024
    )
    assert third is not first and third is not second
    assert created[-1]["max_workspace_bytes"] is None
    assert len(created) == 3

    # Insufficient message capacity still forces recreation with the same budget.
    fourth = collectives_mod.collective_for_group(
        group,
        min_size_bytes=4096,
        minimum_capacity_bytes=1024,
        max_workspace_bytes=2048,
    )
    assert fourth is not first
    assert created[-1]["max_size_bytes"] == 4096
    assert created[-1]["max_workspace_bytes"] == 2048
    assert len(created) == 4

    # A cached entry whose actual workspace budget differs from the request is rejected.
    cached_keys = [k for k, v in collectives_mod._COLLECTIVES.items() if v is second]
    assert len(cached_keys) == 1
    actual_key = cached_keys[0]
    for expected_count, stale_budget in enumerate((1024, 8192), start=5):
        cached_entry = collectives_mod._COLLECTIVES[actual_key]
        cached_entry.max_size_bytes = 8192
        cached_entry.max_workspace_bytes = stale_budget
        fresh = collectives_mod.collective_for_group(
            group,
            min_size_bytes=256,
            minimum_capacity_bytes=1024,
            max_workspace_bytes=4096,
        )
        assert fresh is not cached_entry
        assert collectives_mod._COLLECTIVES[actual_key] is fresh
        assert created[-1]["max_workspace_bytes"] == 4096
        assert len(created) == expected_count
    collectives_mod._COLLECTIVES.clear()


def test_validate_tensors_non_tensor_fails_closed_without_expected_device() -> None:
    """OCR Medium #2: non-tensor inputs raise CollectiveContractError, not AttributeError."""
    spec = build_ascend_tp_sum_spec("s", world_size=2, wire_dtype="bf16")
    for bad in (None, 3, "tensor"):
        with pytest.raises(CollectiveContractError, match=r"tensor\[0\] must be a torch.Tensor"):
            spec.validate_tensors(bad)  # type: ignore[arg-type]
    valid = torch.zeros(2, dtype=torch.bfloat16)
    with pytest.raises(CollectiveContractError, match=r"tensor\[1\] must be a torch.Tensor"):
        spec.validate_tensors(valid, None)  # type: ignore[arg-type]


def test_merge_spec_and_compatibility_enforce_min_gather_workspace() -> None:
    """OCR Medium #3: MERGE rejects workspace budgets below the gather floor."""
    min_ws = min_gather_workspace_bytes(2, "bf16")
    assert min_ws == 4
    merge_kwargs: dict[str, Any] = {
        "site": "layers.0.self_attn.cp_merge",
        "group": "cp",
        "kind": "merge",
        "world_size": 2,
        "wire_dtype": "bf16",
        "acc_dtype": "fp32",
        "order": "global_block_index",
        "downcast_at": "final_write",
        "profile": "ascend-cp-attn-online_softmax_lse-bf16-v1",
    }
    with pytest.raises(CollectiveContractError, match="minimum feasible gather workspace"):
        CollectiveSpec(**merge_kwargs, max_workspace_bytes=min_ws - 1)
    accepted = CollectiveSpec(**merge_kwargs, max_workspace_bytes=min_ws)
    assert accepted.max_workspace_bytes == min_ws
    with pytest.raises(CollectiveContractError, match="minimum feasible gather workspace"):
        build_ascend_cp_attention_merge_spec(
            "layers.0.self_attn.cp_merge",
            cp_world_size=2,
            wire_dtype="bf16",
            max_workspace_bytes=min_ws - 1,
        )
    built_merge = build_ascend_cp_attention_merge_spec(
        "layers.0.self_attn.cp_merge",
        cp_world_size=2,
        wire_dtype="bf16",
        max_workspace_bytes=min_ws,
    )
    assert built_merge.max_workspace_bytes == min_ws

    tiny_merge_cap = CollectiveBackendCapability(
        backend_id="tiny_merge_cap",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.MERGE,),
        supported_orders=(CollectiveOrder.GLOBAL_BLOCK_INDEX,),
        supported_wire_dtypes=("bf16", "fp32"),
        max_message_bytes=1024 * 1024,
        max_workspace_bytes=min_ws - 1,
        supports_chunked_gather_fold=True,
    )
    merge_spec = build_ascend_cp_attention_merge_spec(
        "layers.0.self_attn.cp_merge", cp_world_size=2, wire_dtype="bf16"
    )
    ok, reasons = tiny_merge_cap.check_compatibility(merge_spec, message_bytes=32)
    assert not ok
    assert any("minimum feasible gather workspace" in reason for reason in reasons)

    ok_explicit, explicit_reasons = tiny_merge_cap.check_compatibility(
        CollectiveSpec(**merge_kwargs, max_workspace_bytes=min_ws), message_bytes=32
    )
    assert not ok_explicit
    assert any("minimum feasible gather workspace" in reason for reason in explicit_reasons)

    sufficient_cap = CollectiveBackendCapability(
        backend_id="sufficient_merge_cap",
        platform="ascend",
        supported_world_sizes=(1, 2, 4, 8),
        supported_kinds=(CollectiveKind.MERGE,),
        supported_orders=(CollectiveOrder.GLOBAL_BLOCK_INDEX,),
        supported_wire_dtypes=("bf16", "fp32"),
        max_message_bytes=1024 * 1024,
        max_workspace_bytes=min_ws,
        supports_chunked_gather_fold=True,
    )
    ok_sufficient, sufficient_reasons = sufficient_cap.check_compatibility(
        CollectiveSpec(**merge_kwargs, max_workspace_bytes=min_ws), message_bytes=32
    )
    assert ok_sufficient, sufficient_reasons


@pytest.mark.parametrize(
    "import_stmt",
    [
        (
            "import rl_engine.distributed.transports.hccl as h; "
            "import rl_engine.distributed.algorithms.collectives as c; "
            "assert c.AscendDeterministicCollective is h.AscendDeterministicCollective; "
            "assert c.fixed_tree_reduce is h.fixed_tree_reduce"
        ),
        (
            "import rl_engine.distributed.algorithms.collectives as c; "
            "import rl_engine.distributed.transports.hccl as h; "
            "assert c.AscendDeterministicCollective is h.AscendDeterministicCollective; "
            "assert c.fixed_tree_reduce is h.fixed_tree_reduce"
        ),
    ],
)
def test_hccl_and_algorithms_collectives_import_orders_subprocess(
    import_stmt: str,
) -> None:
    """Round-2 OCR P1: both import orders succeed in a fresh interpreter without cycles."""
    env = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    result = subprocess.run(
        [sys.executable, "-c", import_stmt],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"import order failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_cuda_validate_output_does_not_import_hccl_or_change_semantics() -> None:
    """Round-3 OCR High: CUDA _validate_output/_validate_sharded_output never imports hccl."""
    script = (
        "import sys, torch\n"
        "import rl_engine.distributed.algorithms.collectives as c\n"
        "sys.modules.pop('rl_engine.distributed.transports.hccl', None)\n"
        "obj = object.__new__(c.DeterministicCollective)\n"
        "obj._backend = 'cuda'\n"
        "inp = torch.ones((2, 4), dtype=torch.float32)\n"
        "leaf_out = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)\n"
        "obj._validate_output(leaf_out, inp)\n"
        "sharded_out = torch.zeros((4, 4), dtype=torch.float32, requires_grad=True)\n"
        "obj._validate_sharded_output(sharded_out, inp, (4, 4))\n"
        "assert 'rl_engine.distributed.transports.hccl' not in sys.modules\n"
    )
    env = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"CUDA output validation check failed (rc={result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_transfer_to_npu_prefers_ascend_while_preserving_explicit_cuda_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #1290 + #1130: transfer_to_npu routes default/NPU to Ascend and explicit CUDA to CUDA."""
    cuda_calls: list[dict[str, Any]] = []
    ascend_calls: list[dict[str, Any]] = []

    def fake_cuda(**kwargs: Any) -> Any:
        cuda_calls.append(kwargs)
        return SimpleNamespace(kind="cuda", max_size_bytes=kwargs["max_size_bytes"])

    def fake_ascend(**kwargs: Any) -> Any:
        ascend_calls.append(kwargs)
        return SimpleNamespace(kind="ascend", max_size_bytes=kwargs["max_size_bytes"])

    def forbid_cuda_current_device() -> int:
        raise AssertionError("CUDA current_device must not be called for NPU/default lookup")

    fake_dist = SimpleNamespace(get_rank=lambda group=None: 0, get_world_size=lambda group=None: 2)
    fake_npu = SimpleNamespace(current_device=lambda: 2)

    monkeypatch.setattr(collectives_mod, "_COLLECTIVES", {})
    monkeypatch.setattr(collectives_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(collectives_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        collectives_mod.torch.cuda, "current_device", forbid_cuda_current_device
    )
    monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
    monkeypatch.setattr(collectives_mod, "DeterministicCollective", fake_cuda)
    monkeypatch.setattr(collectives_mod, "AscendDeterministicCollective", fake_ascend)
    monkeypatch.setattr(collectives_mod, "dist", fake_dist)
    monkeypatch.setattr(collectives_mod.torch, "npu", fake_npu, raising=False)

    group = object()
    default_coll = collectives_mod.create_deterministic_collective(group=group, device=None)
    assert default_coll.kind == "ascend"
    assert len(ascend_calls) == 1
    assert cuda_calls == []

    explicit_cuda = collectives_mod.create_deterministic_collective(
        group=group, device="cuda:1", max_size_bytes=2048
    )
    assert explicit_cuda.kind == "cuda"
    assert len(cuda_calls) == 1
    assert cuda_calls[0]["device"] == "cuda:1"

    cached_npu = collectives_mod.collective_for_group(group, device=None)
    assert cached_npu.kind == "ascend"
    assert collectives_mod.collective_for_group(group, device=2) is cached_npu
    assert len(ascend_calls) == 2

    cached_cuda = collectives_mod.collective_for_group(group, device="cuda:1")
    assert cached_cuda.kind == "cuda"
    assert cached_cuda is not cached_npu
    assert len(cuda_calls) == 2
