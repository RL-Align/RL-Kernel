# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 LoRA sync & staleness ablation (RFC #924 item 50)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.ablation.k31_lora_sync import (
    LoRASliceIntegrityError,
    delta_diff_stats,
    golden_delta_diff_stats,
    golden_pack_expert_slice,
    pack_expert_slice,
    run_lora_sync_ablation_matrix,
    unpack_verify_expert_slice,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("d_in,d_out,rank", [(256, 256, 16), (3584, 3072, 16), (19, 13, 4)])
def test_pack_unpack_cuda_vs_golden_zero_bit_diff(d_in: int, d_out: int, rank: int) -> None:
    num_experts = 12
    g = torch.Generator(device="cuda").manual_seed(d_in + d_out + rank)
    src_a = torch.randn((num_experts, rank, d_in), generator=g, device="cuda", dtype=torch.bfloat16)
    src_b = torch.randn(
        (num_experts, d_out, rank), generator=g, device="cuda", dtype=torch.bfloat16
    )
    eids = torch.tensor([11, 2, 7, 0, 5], dtype=torch.int32, device="cuda")

    packed_c, dig_c = pack_expert_slice(src_a, src_b, eids, seed=92450)
    packed_g, dig_g = golden_pack_expert_slice(src_a, src_b, eids, seed=92450)

    assert torch.equal(packed_c.cpu().view(torch.int16), packed_g.view(torch.int16))
    assert torch.equal(dig_c.cpu(), dig_g)

    # Verified unpack into rollout pools
    dst_a = torch.zeros_like(src_a)
    dst_b = torch.zeros_like(src_b)
    mismatch, actual = unpack_verify_expert_slice(
        packed_c, dig_c, eids, dst_a, dst_b, seed=92450, fail_closed=True
    )
    assert int(mismatch.sum().item()) == 0
    assert torch.equal(actual, dig_c)
    for eid in eids.tolist():
        assert torch.equal(dst_a[eid].view(torch.int16), src_a[eid].view(torch.int16))
        assert torch.equal(dst_b[eid].view(torch.int16), src_b[eid].view(torch.int16))

    # Inject 1-bit corruption on slice 2 (expert 7) -> fail closed, rollout untouched!
    corrupt_packed = packed_c.clone()
    corrupt_packed.view(torch.int16)[2, 3] ^= 1
    dst_a_guard = torch.full_like(src_a, 3.0)
    dst_b_guard = torch.full_like(src_b, 3.0)
    with pytest.raises(LoRASliceIntegrityError, match="7"):
        unpack_verify_expert_slice(
            corrupt_packed, dig_c, eids, dst_a_guard, dst_b_guard, seed=92450, fail_closed=True
        )
    # Non-failing diagnostic mode confirms corrupted slice was NOT written to rollout pool
    dst_a_diag = torch.full_like(src_a, 3.0)
    dst_b_diag = torch.full_like(src_b, 3.0)
    mm2, _ = unpack_verify_expert_slice(
        corrupt_packed, dig_c, eids, dst_a_diag, dst_b_diag, seed=92450, fail_closed=False
    )
    assert mm2.cpu().tolist() == [0, 0, 1, 0, 0]
    assert torch.all(dst_a_diag[7] == 3.0)
    assert torch.equal(dst_a_diag[11].view(torch.int16), src_a[11].view(torch.int16))


@requires_cuda
@pytest.mark.parametrize("cols", [1, 7, 16, 257, 7168])
def test_delta_diff_stats_cuda_vs_golden(cols: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(cols * 13)
    a = torch.randn((16, cols), generator=g, device="cuda", dtype=torch.bfloat16)
    b = a.clone()
    # Perturb specific rows only
    b[3, 0] = (b[3, 0].float() + 0.5).to(torch.bfloat16)
    b[11, cols - 1] = (b[11, cols - 1].float() - 1.25).to(torch.bfloat16)

    bm_c, max_c, sum_c = delta_diff_stats(a, b)
    bm_g, max_g, sum_g = golden_delta_diff_stats(a, b)
    assert torch.equal(bm_c.cpu(), bm_g)
    assert torch.allclose(max_c.cpu(), max_g, atol=0.0, rtol=0.0)
    assert torch.allclose(sum_c.cpu(), sum_g, atol=1e-5, rtol=1e-5)

    # Identical tensors -> exact 0 mismatches, 0.0 diff
    bm0, max0, sum0 = delta_diff_stats(a, a)
    assert int(bm0.sum().item()) == 0
    assert float(max0.max().item()) == 0.0
    assert float(sum0.sum().item()) == 0.0


@requires_cuda
def test_full_lora_sync_ablation_matrix_896_experts() -> None:
    """Verify full 896-expert pre/post-update ablation isolates lag vs kernel mismatch."""
    arms = run_lora_sync_ablation_matrix(
        num_tokens=24,
        num_experts=896,
        top_k=16,
        d_in=128,
        d_out=128,
        rank=16,
        chunk_size=128,
        num_updates=3,
    )
    by_name = {a.arm_name: a for a in arms}

    # Pre-update and all 3 post-update same-version strict arms: 0 bit diff!
    for name in (
        "pre_update_same_version_strict",
        "post_update_step1_same_version_strict",
        "post_update_step2_same_version_strict",
        "post_update_step3_same_version_strict",
    ):
        arm = by_name[name]
        assert arm.root_cause == "aligned"
        assert arm.bit_mismatches == 0
        assert arm.max_abs_diff == 0.0
        assert arm.sync_verified
        assert arm.version_delta == 0

    # Stale lag-1 and lag-3: pure sync_lag (kernel component == 0.0, lag component > 0.0)
    for lag_name in ("post_update_stale_lag1", "post_update_stale_lag3"):
        arm = by_name[lag_name]
        assert arm.root_cause == "sync_lag"
        assert arm.bit_mismatches > 0
        assert arm.lag_component_max_abs_diff > 0.0
        assert arm.kernel_component_max_abs_diff == 0.0

    # Partial 896-expert slice sync: partial_slice_lag (kernel component == 0.0)
    p_arm = by_name["post_update_partial_expert_slice"]
    assert p_arm.root_cause == "partial_slice_lag"
    assert p_arm.lag_component_max_abs_diff > 0.0
    assert p_arm.kernel_component_max_abs_diff == 0.0

    # Corrupted slice in transit: slice_corruption localized to expert 895
    c_arm = by_name["post_update_corrupted_slice"]
    assert c_arm.root_cause == "slice_corruption"
    assert c_arm.corrupted_experts == (895,)
    assert not c_arm.sync_verified

    # Pure kernel mismatch on synced post-update weights: lag component == 0.0, kernel > 0.0
    k_arm = by_name["post_update_kernel_mismatch_only"]
    assert k_arm.root_cause == "kernel_mismatch"
    assert k_arm.sync_verified
    assert k_arm.lag_component_max_abs_diff == 0.0
    assert k_arm.kernel_component_max_abs_diff > 0.0

    # Combined stale lag + kernel mismatch: both components nonzero & separated!
    comb = by_name["post_update_combined_lag_and_kernel"]
    assert comb.root_cause == "combined_lag_and_kernel"
    assert comb.lag_component_max_abs_diff > 0.0
    assert comb.kernel_component_max_abs_diff > 0.0


@requires_cuda
@pytest.mark.parametrize("bad", [-1, 2])
def test_invalid_expert_ids_rejected_before_scatter(bad):
    a = torch.ones(2, 4, 8, dtype=torch.bfloat16, device="cuda")
    b = torch.ones(2, 8, 4, dtype=torch.bfloat16, device="cuda")
    ids = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    packed, digests = pack_expert_slice(a, b, ids)
    ids[1] = bad
    with pytest.raises(RuntimeError, match="expert_ids out of range"):
        pack_expert_slice(a, b, ids)
    a.zero_()
    b.zero_()
    with pytest.raises(RuntimeError, match="expert_ids out of range"):
        unpack_verify_expert_slice(packed, digests, ids, a, b)
    assert not a.any() and not b.any()
