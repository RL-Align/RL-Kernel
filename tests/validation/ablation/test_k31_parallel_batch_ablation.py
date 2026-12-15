# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Kimi-K3.1 parallel & batch schedule ablation (RFC #924 item 52)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.ablation.k31_parallel_batch import (
    PARALLEL_BATCH_MATRIX,
    SCHEDULE_BF16_RING,
    SCHEDULE_FIXED_TREE,
    SCHEDULE_LINEAR_LEFT,
    SCHEDULE_LINEAR_REVERSE,
    ParallelBatchContractError,
    build_cp_zigzag_maps,
    build_pack_unpack_maps,
    det_fixed_order_reduce,
    det_fixed_order_reduce_ref,
    has_cuda_kernels,
    pack_unpack_reorder,
    pack_unpack_reorder_ref,
    parallel_batch_ablation_manifest,
    parallel_schedule_diff,
    parallel_schedule_diff_ref,
    run_parallel_batch_ablation_suite,
)

CUDA_AVAILABLE = torch.cuda.is_available() and has_cuda_kernels()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires K3.1 item 52 CUDA kernels")


def test_manifest_extends_a0_a7_c0_c2():
    manifest = parallel_batch_ablation_manifest()
    assert manifest["cartesian_product"] is False
    assert manifest["method"] == "fixed_replay_one_at_a_time"
    assert "A0" in manifest["base_attention_rows"]
    assert "C0" in manifest["base_attention_rows"]
    assert "C2" in manifest["base_attention_rows"]
    row_ids = [r["id"] for r in manifest["k31_parallel_batch_rows"]]
    assert row_ids[0] == "P0"
    for ctrl in ("PC0", "PC1", "PC2", "PC3", "PC4", "PC5"):
        assert ctrl in row_ids
    for probe in ("PA1", "PA2", "PA3", "PA4", "PA5", "PA6"):
        assert probe in row_ids
    assert len(row_ids) == len(PARALLEL_BATCH_MATRIX)


def test_fail_closed_validation_cpu():
    x = torch.randn((4, 16), dtype=torch.float32)
    with pytest.raises(ParallelBatchContractError):
        det_fixed_order_reduce(x, torch.tensor([0, 0, 1, 2], dtype=torch.int64))
    with pytest.raises(ParallelBatchContractError):
        build_pack_unpack_maps([10, 5], max_seq_len=8, device=torch.device("cpu"))
    with pytest.raises(ParallelBatchContractError):
        build_cp_zigzag_maps(seq_len=14, cp_world=4, device=torch.device("cpu"))


@requires_cuda
@pytest.mark.parametrize("ranks", [2, 4, 8, 16, 32, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "mode",
    [SCHEDULE_FIXED_TREE, SCHEDULE_LINEAR_LEFT, SCHEDULE_LINEAR_REVERSE, SCHEDULE_BF16_RING],
)
def test_det_fixed_order_reduce_bit_exact_vs_ref(ranks, dtype, mode):
    torch.manual_seed(100 + ranks + mode)
    # Include aligned (7168) and unaligned (333) column widths
    for cols in (7168, 333):
        partials = (torch.randn((ranks, 16, cols), device="cuda") * 0.4).to(dtype).contiguous()
        order = torch.randperm(ranks, device="cuda", dtype=torch.int64)
        got = det_fixed_order_reduce(partials, order, mode, use_cuda_kernel=True)
        ref = det_fixed_order_reduce_ref(partials, order, mode)
        diff = parallel_schedule_diff(got, ref)
        assert diff.is_bit_exact, f"ranks={ranks}, dtype={dtype}, mode={mode}, cols={cols}: {diff}"


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cols", [7168, 1536, 73])
def test_pack_unpack_reorder_bit_exact_vs_ref(dtype, cols):
    torch.manual_seed(42)
    src = torch.randn((96, cols), device="cuda", dtype=torch.float32).to(dtype).contiguous()
    # Mix valid indices, duplicates, and negative zero-padding sentinels
    row_map = torch.randint(-8, 96, (128,), device="cuda", dtype=torch.int64)
    got = pack_unpack_reorder(src, row_map, use_cuda_kernel=True)
    ref = pack_unpack_reorder_ref(src, row_map)
    diff = parallel_schedule_diff(got, ref)
    assert diff.is_bit_exact


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cols", [7168, 517])
def test_parallel_schedule_diff_bit_exact_vs_ref(dtype, cols):
    torch.manual_seed(77)
    a = torch.randn((64, cols), device="cuda", dtype=torch.float32).to(dtype).contiguous()
    b = a.clone()

    # Identical fast path
    got_zero = parallel_schedule_diff(a, b, use_cuda_kernel=True)
    ref_zero = parallel_schedule_diff_ref(a, b)
    assert got_zero == ref_zero
    assert got_zero.is_bit_exact

    # Inject controlled mismatches at deterministic coordinates
    b[17, 13] = (a[17, 13].float() + 0.25).to(dtype)
    b[41, cols - 1] = (a[41, cols - 1].float() - 1.5).to(dtype)
    got = parallel_schedule_diff(a, b, use_cuda_kernel=True)
    ref = parallel_schedule_diff_ref(a, b)
    assert got.bitwise_mismatch_count == ref.bitwise_mismatch_count == 2
    assert got.first_bad_row == ref.first_bad_row == 17
    assert got.first_bad_col == ref.first_bad_col == 13
    assert got.max_ulp_diff == ref.max_ulp_diff
    assert got.mismatched_rows == ref.mismatched_rows == 2
    assert abs(got.max_abs_diff - ref.max_abs_diff) < 1e-6


@requires_cuda
def test_full_ablation_suite_bf16_and_fp32():
    for dtype in (torch.bfloat16, torch.float32):
        results = run_parallel_batch_ablation_suite(
            tokens=256, hidden=7168, dtype=dtype, device="cuda"
        )
        by_id = {r.row_id: r for r in results}
        assert by_id["P0"].status == "pass" and by_id["P0"].diff.is_bit_exact
        for ctrl in ("PC0", "PC1", "PC2", "PC3", "PC4", "PC5"):
            assert by_id[ctrl].status == "pass", f"{ctrl} failed: {by_id[ctrl]}"
            assert by_id[ctrl].diff.is_bit_exact
        # Diagnostic probes must detect real numeric drift (especially in FP32 and BF16)
        assert by_id["PA5"].status == "pass"
        assert by_id["PA6"].status == "pass" and by_id["PA6"].rejection_reason is not None
        if dtype == torch.float32:
            for probe in ("PA1", "PA2", "PA3", "PA4"):
                assert by_id[probe].status == "pass", f"{probe} failed in FP32: {by_id[probe]}"


@requires_cuda
def test_multi_run_determinism_10x():
    torch.manual_seed(999)
    partials = torch.randn((32, 128, 7168), device="cuda", dtype=torch.bfloat16)
    first = det_fixed_order_reduce(partials, None, SCHEDULE_FIXED_TREE)
    for _ in range(10):
        cur = det_fixed_order_reduce(partials, None, SCHEDULE_FIXED_TREE)
        assert parallel_schedule_diff(first, cur).is_bit_exact


@requires_cuda
@pytest.mark.parametrize("cols", [3, 8])
def test_large_reorder(cols):
    src = torch.randn(17, cols, device="cuda")
    mapping = torch.arange(65537, device="cuda") % 17
    got = pack_unpack_reorder(src, mapping, use_cuda_kernel=True)
    assert torch.equal(got, src[mapping])


@requires_cuda
def test_raw_invalid_rank_order():
    import rl_engine._C as ext

    x = torch.randn(2, 16, device="cuda")
    with pytest.raises(RuntimeError, match="permutation"):
        ext.k31_det_fixed_order_reduce(x, torch.tensor([1, 1], device="cuda"), SCHEDULE_FIXED_TREE)
