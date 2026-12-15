# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 distributed ownership & comm-order trace (RFC #924 item 36)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.validation.distributed.k31_ownership_trace import (
    K31_NUM_ROUTED_EXPERTS,
    DistributedOwnershipError,
    DistributedOwnershipTracer,
    K31ParallelTopology,
    RankTraceEvent,
    compare_distributed_traces,
    ep_token_ownership_map,
    ep_token_ownership_map_ref,
    has_cuda_kernels,
    rank_slice_provenance_hash,
)

CUDA_AVAILABLE = torch.cuda.is_available() and has_cuda_kernels()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires K3.1 item 36 CUDA kernels")


def test_k31_topology_exact_coverage_and_fail_closed():
    # Valid 32xH200 topology: TP8 x PP2 x CP2 x DP1 = 32, EP32, SP=True
    topo = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=8,
        pp_size=2,
        ep_size=32,
        cp_size=2,
        sequence_parallel=True,
        mode="strict",
    )
    cov = topo.verify_full_coverage()
    assert all(cov.values())
    assert topo.pp_layer_range(0) == (0, 47)
    assert topo.pp_layer_range(1) == (47, 93)

    # Valid EP16 x TP4 x PP4 x CP2 = 32
    topo2 = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=4,
        pp_size=4,
        ep_size=16,
        cp_size=2,
        sequence_parallel=True,
        mode="strict",
    )
    assert all(topo2.verify_full_coverage().values())

    # Fail-closed unsupported topologies
    with pytest.raises(DistributedOwnershipError):
        # 896 not divisible by 12
        K31ParallelTopology(world_size=12, dp_size=3, tp_size=4, pp_size=1, ep_size=12, cp_size=1)
    with pytest.raises(DistributedOwnershipError):
        # 32 DSA indexer heads not divisible by TP=64
        K31ParallelTopology(world_size=64, dp_size=1, tp_size=64, pp_size=1, ep_size=32, cp_size=1)
    with pytest.raises(DistributedOwnershipError):
        # sequence_parallel with TP=1
        K31ParallelTopology(
            world_size=8,
            dp_size=8,
            tp_size=1,
            pp_size=1,
            ep_size=8,
            cp_size=1,
            sequence_parallel=True,
        )


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int32])
def test_rank_slice_provenance_hash_determinism_order_and_single_bit_sensitivity(dtype):
    torch.manual_seed(36)
    if dtype == torch.int32:
        t = torch.randint(-1000, 1000, (512, 7168), device="cuda", dtype=dtype)
    else:
        t = torch.randn((512, 7168), device="cuda", dtype=torch.float32).to(dtype).contiguous()

    d0, nf0 = rank_slice_provenance_hash(t, salt=0xABCDEF0123456789)
    assert nf0 == 0
    # 5-run determinism
    for _ in range(5):
        d1, nf1 = rank_slice_provenance_hash(t, salt=0xABCDEF0123456789)
        assert d1 == d0 and nf1 == 0

    # Different salt (rank/layer) must change digest
    d_salt, _ = rank_slice_provenance_hash(t, salt=0xABCDEF012345678A)
    assert d_salt != d0

    # Single-bit flip must change digest
    t_flip = t.clone()
    raw = t_flip.view(torch.uint8).reshape(-1)
    raw[12345] = raw[12345] ^ 0x01
    d_flip, _ = rank_slice_provenance_hash(t_flip, salt=0xABCDEF0123456789)
    assert d_flip != d0

    # Order sensitivity: swapping two 16-byte chunks must change digest
    t_swap = t.clone()
    r0 = t_swap[0].clone()
    t_swap[0] = t_swap[1]
    t_swap[1] = r0
    d_swap, _ = rank_slice_provenance_hash(t_swap, salt=0xABCDEF0123456789)
    assert d_swap != d0

    # Non-finite detection (NaN & Inf) on floating dtypes
    if dtype != torch.int32:
        t_nf = t.clone()
        t_nf[10, 7] = float("nan")
        t_nf[20, 19] = float("inf")
        t_nf[511, 7167] = float("-inf")
        _, nf_cnt = rank_slice_provenance_hash(t_nf, salt=1)
        assert nf_cnt == 3


@requires_cuda
def test_rank_slice_hash_unaligned_tail_bytes():
    t = torch.randn((7, 13), device="cuda", dtype=torch.bfloat16).contiguous()
    d0, nf0 = rank_slice_provenance_hash(t, salt=42)
    assert nf0 == 0
    t_mod = t.clone()
    t_mod[6, 12] = float("nan")
    d1, nf1 = rank_slice_provenance_hash(t_mod, salt=42)
    assert d1 != d0
    assert nf1 == 1


@requires_cuda
@pytest.mark.parametrize("ep_world", [4, 8, 16, 32])
def test_ep_token_ownership_map_matches_ref_bit_exact(ep_world):
    torch.manual_seed(3600 + ep_world)
    topk_ids = torch.randint(
        0, K31_NUM_ROUTED_EXPERTS, (1024, 16), device="cuda", dtype=torch.int32
    )
    got = ep_token_ownership_map(topk_ids, K31_NUM_ROUTED_EXPERTS, ep_world, use_cuda_kernel=True)
    ref = ep_token_ownership_map_ref(topk_ids, K31_NUM_ROUTED_EXPERTS, ep_world)
    assert got.invalid_expert_count == 0
    assert torch.equal(got.owner_ranks, ref.owner_ranks)
    assert torch.equal(got.local_expert_ids, ref.local_expert_ids)
    assert torch.equal(got.rank_counts, ref.rank_counts)
    assert got.rank_digests_u64 == ref.rank_digests_u64

    # Out-of-range expert ID must fail closed
    bad = topk_ids.clone()
    bad[50, 3] = K31_NUM_ROUTED_EXPERTS
    with pytest.raises(DistributedOwnershipError):
        ep_token_ownership_map(bad, K31_NUM_ROUTED_EXPERTS, ep_world, fail_on_invalid=True)


@requires_cuda
def test_distributed_tracer_strict_fail_closed_and_comparator():
    topo = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=8,
        pp_size=2,
        ep_size=32,
        cp_size=2,
        sequence_parallel=True,
        mode="strict",
    )
    train_tracer = DistributedOwnershipTracer(topo, global_rank=3)
    rollout_tracer = DistributedOwnershipTracer(topo, global_rank=3)

    x = torch.randn((128, 7168), device="cuda", dtype=torch.bfloat16)
    train_tracer.record(
        step=0,
        layer_id=4,
        op_name="dsa_sparse_attn",
        tensor=x,
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa_fwd",
        fallback_used=False,
    )
    rollout_tracer.record(
        step=0,
        layer_id=4,
        op_name="dsa_sparse_attn",
        tensor=x.clone(),
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="rlk_k31_dsa_fwd",
        fallback_used=False,
    )
    cmp_ok = compare_distributed_traces(train_tracer.events, rollout_tracer.events)
    assert cmp_ok["aligned"] is True

    # Strict mode fail-closed gates:
    # 1. Wrong PP layer ownership (rank 3 is pp_rank=0 -> layers 0..46)
    with pytest.raises(DistributedOwnershipError):
        train_tracer.record(
            step=0,
            layer_id=50,
            op_name="kda_scan",
            tensor=x,
            comm_order="local_only",
            kernel_id="rlk_k31_kda",
            fallback_used=False,
        )
    # 2. Unsupported non-canonical comm order
    with pytest.raises(DistributedOwnershipError):
        train_tracer.record(
            step=0,
            layer_id=4,
            op_name="tp_allreduce",
            tensor=x,
            comm_order="nccl_ring_nondet",
            kernel_id="rlk_k31_tp",
            fallback_used=False,
        )
    # 3. Fallback kernel rejected in strict mode
    with pytest.raises(DistributedOwnershipError):
        train_tracer.record(
            step=0,
            layer_id=4,
            op_name="moe_combine",
            tensor=x,
            comm_order="ep_fixed_expert_id_combine",
            kernel_id="rlk_k31_moe",
            fallback_used=True,
        )
    # 4. Non-finite tensor rejected in strict mode
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    with pytest.raises(DistributedOwnershipError):
        train_tracer.record(
            step=0,
            layer_id=4,
            op_name="moe_combine",
            tensor=x_nan,
            comm_order="ep_fixed_expert_id_combine",
            kernel_id="rlk_k31_moe",
            fallback_used=False,
        )

    # Audit mode allows recording fallback and comparator classifies drift accurately
    audit_topo = K31ParallelTopology(
        world_size=32,
        dp_size=1,
        tp_size=8,
        pp_size=2,
        ep_size=32,
        cp_size=2,
        sequence_parallel=True,
        mode="audit",
    )
    audit_rollout = DistributedOwnershipTracer(audit_topo, global_rank=3)
    audit_rollout.record(
        step=0,
        layer_id=4,
        op_name="dsa_sparse_attn",
        tensor=x.clone(),
        comm_order="fixed_tree_fp32_rank_asc",
        kernel_id="torch_eager_fallback",
        fallback_used=True,
    )
    cmp_drift = compare_distributed_traces(train_tracer.events, audit_rollout.events)
    assert cmp_drift["aligned"] is False
    assert cmp_drift["mismatch_kind"] == "kernel_or_fallback_drift"


@requires_cuda
def test_misaligned_slice_hash_matches_aligned_and_counts_nonfinite():
    view = torch.arange(257, dtype=torch.float32, device="cuda")[1:]
    view[127] = torch.inf
    result = rank_slice_provenance_hash(view)
    assert result == rank_slice_provenance_hash(view.clone())
    assert result[1] == 1
    with pytest.raises(RuntimeError, match="Unsupported floating dtype"):
        rank_slice_provenance_hash(view.double())


def test_matching_digest_does_not_hide_trace_drift():
    ev = RankTraceEvent(0, 1, "kda", {}, "sum", "cuda", False, 5, 0, (8,), "float32")
    for other in (replace(ev, step=256), replace(ev, layer_id=2), replace(ev, op_name="dsa"),
                  replace(ev, dtype="int32"), replace(ev, tensor_shape=(2, 4)),
                  replace(ev, non_finite_count=1)):
        assert not compare_distributed_traces([ev], [other])["aligned"]
