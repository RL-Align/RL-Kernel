# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 CP2/CP4/CP8 DSA global index mapping & KDA handoff (RFC #924 item 34)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.distributed.k31_cp_dsa import (
    CPDSAContractError,
    cp_exact_topk_merge,
    cp_exact_topk_merge_ref,
    cp_kda_state_handoff,
    cp_kda_state_handoff_ref,
    cp_zigzag_index_map,
    cp_zigzag_index_map_ref,
    has_cuda_kernels,
    simulate_cp_dsa_topk_equivalence,
)

CUDA_AVAILABLE = torch.cuda.is_available() and has_cuda_kernels()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires K3.1 item 34 CUDA kernels")


def test_fail_closed_validation_cpu():
    cu = torch.tensor([0, 16, 40], dtype=torch.int64)
    with pytest.raises(CPDSAContractError):
        cp_zigzag_index_map(cu, cp_world=2, cp_rank=2)
    with pytest.raises(CPDSAContractError):
        cp_zigzag_index_map(torch.tensor([1, 16], dtype=torch.int64), cp_world=2, cp_rank=0)
    with pytest.raises(CPDSAContractError):
        cp_exact_topk_merge(torch.zeros((2, 8)), torch.zeros((2, 8), dtype=torch.int64), top_k=2049)


@requires_cuda
@pytest.mark.parametrize("cp_world", [1, 2, 4, 8])
def test_cp_zigzag_index_map_matches_canonical_cp_ref(cp_world):
    # Varlen packed sequences including unaligned non-multiples of 2*cp_world
    cu = torch.tensor([0, 37, 2500, 3111, 5600], dtype=torch.int64, device="cuda")
    total_tokens = int(cu[-1].item())
    payload = torch.arange(total_tokens * 4, device="cuda", dtype=torch.float32).view(
        total_tokens, 4
    )

    sharded_rows = []
    gather_idx_ref = None
    for r in range(cp_world):
        got = cp_zigzag_index_map(cu, cp_world, r, use_cuda_kernel=True)
        ref = cp_zigzag_index_map_ref(cu, cp_world, r)
        assert torch.equal(got.global_token_ids, ref.global_token_ids)
        assert torch.equal(got.seq_ids, ref.seq_ids)
        assert torch.equal(got.pos_in_seq, ref.pos_in_seq)
        assert torch.equal(got.canonical_gather_idx, ref.canonical_gather_idx)
        gather_idx_ref = got.canonical_gather_idx

        valid = got.global_token_ids >= 0
        safe_g = got.global_token_ids.clamp(min=0)
        shard = payload.index_select(0, safe_g).masked_fill(~valid.unsqueeze(-1), -999.0)
        sharded_rows.append(shard)

    # Concatenate rank-major shards and gather back to canonical packed order -> 0 bit diff
    rank_major = torch.cat(sharded_rows, dim=0)
    restored = rank_major.index_select(0, gather_idx_ref)
    assert torch.equal(restored, payload)


@requires_cuda
@pytest.mark.parametrize("num_cands,top_k", [(512, 64), (4096, 2048), (8192, 2048), (10000, 2048)])
def test_cp_exact_topk_merge_bit_exact_with_ties_and_masks(num_cands, top_k):
    torch.manual_seed(202634 + num_cands)
    q_cnt = 8
    # Quantized discrete scores force dense exact ties to test (score desc, global_id asc)
    scores = torch.randint(-6, 7, (q_cnt, num_cands), device="cuda", dtype=torch.int32).float()
    # Inject -inf and NaN invalid entries
    scores[:, ::97] = float("-inf")
    scores[:, ::193] = float("nan")
    # Shuffled unique global IDs per row, with negative invalid IDs
    g_ids = torch.stack(
        [torch.randperm(num_cands, device="cuda", dtype=torch.int64) for _ in range(q_cnt)], dim=0
    )
    g_ids[:, ::89] = -1

    lo = torch.tensor([0, 10, 50, 0, 100, 0, 5, 0], device="cuda", dtype=torch.int64)
    hi = torch.tensor(
        [num_cands - 1, num_cands - 20, 2200, 128, num_cands - 1, 3000, 2048, 64],
        device="cuda",
        dtype=torch.int64,
    )

    got_s, got_i = cp_exact_topk_merge(scores, g_ids, top_k, lo, hi, use_cuda_kernel=True)
    ref_s, ref_i = cp_exact_topk_merge_ref(scores, g_ids, top_k, lo, hi)
    assert torch.equal(got_i, ref_i)
    assert torch.equal(got_s.view(torch.int32), ref_s.view(torch.int32))


@requires_cuda
def test_cp1_vs_cp2_cp4_cp8_dsa_top2048_equivalence_over_2048_history():
    """Verify single sequences > 2048 valid keys match bit-for-bit across CP1/CP2/CP4/CP8."""
    torch.manual_seed(777)
    # Test directly with simulate_cp_dsa_topk_equivalence on a 2560-token sequence (>2048!)
    seq_len = 2560
    cu_long = torch.tensor([0, seq_len], dtype=torch.int64, device="cuda")
    scores_long = (
        torch.randint(-10, 11, (seq_len, seq_len), device="cuda", dtype=torch.int32).float() * 0.5
    )
    # Check full [2560, 2560] for CP1 vs CP2 vs CP4 vs CP8 (tail queries have >2048 valid keys)
    s_cp1, i_cp1 = simulate_cp_dsa_topk_equivalence(scores_long, cu_long, cp_world=1, top_k=2048)
    for cp_world in (2, 4, 8):
        s_cp, i_cp = simulate_cp_dsa_topk_equivalence(
            scores_long, cu_long, cp_world=cp_world, top_k=2048
        )
        assert torch.equal(i_cp, i_cp1), f"CP{cp_world} top-2048 IDs diverged from CP1"
        assert torch.equal(
            s_cp.view(torch.int32), s_cp1.view(torch.int32)
        ), f"CP{cp_world} top-2048 scores diverged from CP1"


@requires_cuda
@pytest.mark.parametrize("cp_world", [2, 4, 8, 3])
@pytest.mark.parametrize("dv", [128, 73])
def test_cp_kda_state_handoff_bit_exact_and_associative(cp_world, dv):
    torch.manual_seed(3400 + cp_world + dv)
    b_sz, heads, dk = 1, 96, 128
    decay = torch.sigmoid(
        torch.randn((cp_world, b_sz, heads, dk), device="cuda", dtype=torch.float32)
    )
    delta = torch.randn((cp_world, b_sz, heads, dk, dv), device="cuda", dtype=torch.float32) * 0.1
    init = torch.randn((b_sz, heads, dk, dv), device="cuda", dtype=torch.float32) * 0.1

    got_inits, got_final = cp_kda_state_handoff(decay, delta, init, use_cuda_kernel=True)
    ref_inits, ref_final = cp_kda_state_handoff_ref(decay, delta, init)
    assert torch.equal(got_inits.view(torch.int32), ref_inits.view(torch.int32))
    assert torch.equal(got_final.view(torch.int32), ref_final.view(torch.int32))

    # Multi-run determinism
    for _ in range(5):
        g2_inits, g2_final = cp_kda_state_handoff(decay, delta, init, use_cuda_kernel=True)
        assert torch.equal(g2_inits.view(torch.int32), got_inits.view(torch.int32))
        assert torch.equal(g2_final.view(torch.int32), got_final.view(torch.int32))


@requires_cuda
def test_signed_zero_ties():
    scores = torch.tensor([[0.0, -0.0]], device="cuda")
    ids = torch.tensor([[1, 0]], device="cuda")
    values, indices = cp_exact_topk_merge(scores, ids, 2, use_cuda_kernel=True)
    assert indices.tolist() == [[0, 1]]
    assert values.view(torch.int32).tolist() == [[0, 0]]


@requires_cuda
def test_large_generic_handoff():
    decay = torch.ones(2, 8, 64, 128, device="cuda")
    delta = torch.ones(2, 8, 64, 128, 3, device="cuda")
    initial = torch.zeros_like(delta[0])
    _, final = cp_kda_state_handoff(decay, delta, initial, use_cuda_kernel=True)
    _, ref = cp_kda_state_handoff_ref(decay, delta, initial)
    assert torch.equal(final, ref)
