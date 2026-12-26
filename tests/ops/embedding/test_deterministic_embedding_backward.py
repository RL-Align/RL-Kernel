# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Regression tests for deterministic embedding backward (#1085, #1257)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.autograd.embedding import (
    _TRITON_AVAILABLE,
    _can_use_triton_segment_kernel,
    _deterministic_embedding_grad_weight,
    _reduce_sorted_segments_portable,
)

# Elementwise BF16 gradient tolerances from the WS1 contract (issue #1257).
_BF16_GRAD_ATOL = 2.0e-2
_BF16_GRAD_RTOL = 1.6e-2


def _scalar_left_fold_reference(
    ids: torch.Tensor,
    grad_rows: torch.Tensor,
    *,
    vocab_size: int,
    weight_dtype: torch.dtype,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference ascending-order left-fold per unique token id on CPU."""
    ids_cpu = ids.reshape(-1).cpu().to(torch.long)
    rows_cpu = grad_rows.reshape(ids_cpu.numel(), -1).cpu()
    hidden = rows_cpu.size(1)
    if acc_dtype is None:
        acc_dtype = (
            torch.float64
            if rows_cpu.dtype == torch.float64 or weight_dtype == torch.float64
            else torch.float32
        )
    out = torch.zeros((vocab_size, hidden), dtype=weight_dtype)
    seen: dict[int, torch.Tensor] = {}
    for pos in range(ids_cpu.numel()):
        tok = int(ids_cpu[pos].item())
        if tok < 0 or tok >= vocab_size:
            continue
        row = rows_cpu[pos].to(acc_dtype)
        if tok not in seen:
            seen[tok] = row
        else:
            seen[tok] = seen[tok] + row
    for tok, acc in seen.items():
        out[tok] = acc.to(weight_dtype)
    return out


def test_issue1257_bf16_high_multiplicity_matches_fp64_reference_cpu() -> None:
    """Issue #1257: 63/64 duplicate BF16 rows must stay within FP64 gradient tolerance."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    ids = torch.zeros(64, dtype=torch.long)
    ids[-1] = 1
    grad_rows = torch.randn((64, 64), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    got = _deterministic_embedding_grad_weight(
        ids,
        grad_rows,
        weight_shape=(8, 64),
        weight_dtype=torch.bfloat16,
    )
    ref_fp64 = _scalar_left_fold_reference(
        ids,
        grad_rows,
        vocab_size=8,
        weight_dtype=torch.float64,
        acc_dtype=torch.float64,
    )
    ref_fp32_left_fold = _scalar_left_fold_reference(
        ids,
        grad_rows,
        vocab_size=8,
        weight_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
    )

    assert got.dtype == torch.bfloat16
    assert torch.allclose(
        got.double(),
        ref_fp64,
        atol=_BF16_GRAD_ATOL,
        rtol=_BF16_GRAD_RTOL,
    )
    assert torch.equal(got, ref_fp32_left_fold)


def test_portable_chunking_and_heavy_hitter_path_match_left_fold_bitwise() -> None:
    """Tiny chunk budget forces singleton, chunked-dup, and streaming heavy-hitter paths."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    # Budget = 2000B (~26 rows at 76B/row) packs tokens 5 (count=2), 6 (count=3), and
    # 3 (count=4) into ONE multi-segment padded chunk (3 * 4 * 76B = 912B <= 2000B) so
    # the `torch.where(active, ...)` masking across mixed multiplicities genuinely runs,
    # while token 0 (count=27, 27 * 76B = 2052B > 2000B) hits the O(hidden) streaming path.
    ids = torch.tensor(
        [0, 3, 5, 6, 0, 1, 0, 3, -1, 6, 0, 2, 5, 0, 99, 3, 6, 0, 4, 3] + [0] * 21,
        dtype=torch.long,
    )
    hidden = 19
    grad_rows = torch.randn((ids.numel(), hidden), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )

    valid = (ids >= 0) & (ids < 12)
    v_ids = ids[valid]
    v_rows = grad_rows[valid]
    order = torch.argsort(v_ids, stable=True)
    sorted_ids = v_ids.index_select(0, order)
    sorted_rows = v_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts

    got = torch.zeros((12, hidden), dtype=torch.bfloat16)
    _reduce_sorted_segments_portable(
        unique_ids,
        starts,
        counts,
        sorted_rows,
        got,
        acc_dtype=torch.float32,
        chunk_budget_bytes=2000,
    )
    expected = _scalar_left_fold_reference(
        ids,
        grad_rows,
        vocab_size=12,
        weight_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
    )
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    ("rows_dtype", "weight_dtype"),
    [
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
def test_mixed_rows_and_weight_dtype_pairs_cpu(
    rows_dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    """Exercise real call-path dtype pairs (e.g. FP32 rows -> BF16/FP16 weight)."""
    gen = torch.Generator(device="cpu").manual_seed(404)
    ids = torch.tensor([0, 2, 0, 1, 2, 2, 0, 3, -1, 8], dtype=torch.long)
    rows = torch.randn((ids.numel(), 32), generator=gen, dtype=torch.float32).to(rows_dtype)

    got = _deterministic_embedding_grad_weight(
        ids,
        rows,
        weight_shape=(6, 32),
        weight_dtype=weight_dtype,
    )
    expected = _scalar_left_fold_reference(
        ids,
        rows,
        vocab_size=6,
        weight_dtype=weight_dtype,
        acc_dtype=torch.float32,
    )
    bit_dtype = torch.int32 if weight_dtype == torch.float32 else torch.int16
    assert got.dtype == weight_dtype
    assert torch.equal(got.view(bit_dtype), expected.view(bit_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_signed_zero_and_subnormal_raw_bits_preserved_cpu(dtype: torch.dtype) -> None:
    """Batch-independent signed-zero contract: -0.0 is preserved across singleton & short dup."""
    neg_zero = torch.tensor(-0.0, dtype=dtype)
    subnormal = torch.tensor(1e-40 if dtype != torch.float16 else 1e-6, dtype=dtype)
    # Token 0: singleton -0.0; Token 1: short dup (count=2) of -0.0 alongside max_count=4;
    # Token 2: count=4 of subnormal; Token 3: mixed -0.0 + +0.0 -> +0.0.
    ids = torch.tensor([0, 1, 1, 2, 2, 2, 2, 3, 3], dtype=torch.long)
    rows = torch.stack(
        [
            torch.full((16,), neg_zero, dtype=dtype),
            torch.full((16,), neg_zero, dtype=dtype),
            torch.full((16,), neg_zero, dtype=dtype),
            torch.full((16,), subnormal, dtype=dtype),
            torch.full((16,), subnormal, dtype=dtype),
            torch.full((16,), subnormal, dtype=dtype),
            torch.full((16,), subnormal, dtype=dtype),
            torch.full((16,), neg_zero, dtype=dtype),
            torch.zeros(16, dtype=dtype),
        ]
    )

    got = _deterministic_embedding_grad_weight(
        ids,
        rows,
        weight_shape=(5, 16),
        weight_dtype=dtype,
    )
    expected = _scalar_left_fold_reference(
        ids,
        rows,
        vocab_size=5,
        weight_dtype=dtype,
        acc_dtype=torch.float32,
    )
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(got.view(bit_dtype), expected.view(bit_dtype))
    # Verify exact -0.0 sign bit on singleton (row 0) and short-dup (row 1), +0.0 on mixed (row 3).
    neg_zero_bits = torch.full((16,), neg_zero, dtype=dtype).view(bit_dtype)
    pos_zero_bits = torch.zeros(16, dtype=dtype).view(bit_dtype)
    assert torch.equal(got[0].view(bit_dtype), neg_zero_bits)
    assert torch.equal(got[1].view(bit_dtype), neg_zero_bits)
    assert torch.equal(got[3].view(bit_dtype), pos_zero_bits)


def test_fp64_duplicate_rows_preserve_fp64_accumulation_precision() -> None:
    """Valid duplicate FP64 rows must accumulate in FP64 (not truncated to FP32)."""
    # 1.0 + 1e-12 + 1e-12 is lost in FP32 (eps ~ 1.19e-7) but preserved in FP64.
    ids = torch.tensor([0, 0, 0, 2, 0], dtype=torch.long)
    grad_rows = torch.tensor(
        [
            [1.0, -1.0],
            [1.0e-12, 2.0e-12],
            [1.0e-12, 3.0e-12],
            [5.0, -7.0],
            [1.0e-12, 4.0e-12],
        ],
        dtype=torch.float64,
    )
    got = _deterministic_embedding_grad_weight(
        ids,
        grad_rows,
        weight_shape=(4, 2),
        weight_dtype=torch.float64,
    )
    expected = _scalar_left_fold_reference(
        ids,
        grad_rows,
        vocab_size=4,
        weight_dtype=torch.float64,
        acc_dtype=torch.float64,
    )
    assert got.dtype == torch.float64
    assert torch.equal(got.view(torch.int64), expected.view(torch.int64))
    assert float(got[0, 0].item() - 1.0) == pytest.approx(3.0e-12, rel=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_edge_cases_empty_and_all_invalid_ids_cpu(dtype: torch.dtype) -> None:
    empty = _deterministic_embedding_grad_weight(
        torch.empty((0,), dtype=torch.long),
        torch.empty((0, 8), dtype=dtype),
        weight_shape=(4, 8),
        weight_dtype=dtype,
    )
    assert empty.shape == (4, 8)
    assert empty.dtype == dtype
    assert torch.equal(empty, torch.zeros((4, 8), dtype=dtype))

    invalid = _deterministic_embedding_grad_weight(
        torch.tensor([-3, 4, 10], dtype=torch.long),
        torch.ones((3, 8), dtype=dtype),
        weight_shape=(4, 8),
        weight_dtype=dtype,
    )
    assert torch.equal(invalid, torch.zeros((4, 8), dtype=dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_triton_and_portable_paths_are_bitwise_identical(dtype: torch.dtype) -> None:
    """CUDA Triton sorted-segment kernel must match CPU/CUDA portable path bit-for-bit."""
    if not _TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    vocab_size, hidden = 64, 300  # non-multiple of BLOCK_H=256 to exercise tail mask
    ids_cpu = torch.cat(
        [
            torch.zeros(63, dtype=torch.long),
            torch.tensor([1, 2, 2, 5, 5, 5, 63, -1, 64], dtype=torch.long),
            torch.randint(0, vocab_size, (50,), generator=gen, dtype=torch.long),
        ]
    )
    rows_cpu = torch.randn((ids_cpu.numel(), hidden), generator=gen, dtype=torch.float32).to(dtype)
    rows_cuda = rows_cpu.to(device)
    assert _can_use_triton_segment_kernel(rows_cuda, dtype, torch.float32)

    got_cuda = _deterministic_embedding_grad_weight(
        ids_cpu.to(device),
        rows_cuda,
        weight_shape=(vocab_size, hidden),
        weight_dtype=dtype,
    )
    got_cpu = _deterministic_embedding_grad_weight(
        ids_cpu,
        rows_cpu,
        weight_shape=(vocab_size, hidden),
        weight_dtype=dtype,
    )
    expected = _scalar_left_fold_reference(
        ids_cpu,
        rows_cpu,
        vocab_size=vocab_size,
        weight_dtype=dtype,
        acc_dtype=torch.float32,
    )

    # Check both tensor equality and raw bit patterns (including signed zero).
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(got_cuda.cpu().view(bit_dtype), got_cpu.view(bit_dtype))
    assert torch.equal(got_cuda.cpu().view(bit_dtype), expected.view(bit_dtype))

    # Repeatability check across repeated launches on CUDA.
    got_cuda_2 = _deterministic_embedding_grad_weight(
        ids_cpu.to(device),
        rows_cuda,
        weight_shape=(vocab_size, hidden),
        weight_dtype=dtype,
    )
    assert torch.equal(got_cuda.view(bit_dtype), got_cuda_2.view(bit_dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_issue1257_bf16_high_multiplicity_matches_fp64_reference_cuda() -> None:
    """Issue #1257 exact CUDA repro: 63/64 duplicates in BF16 vs FP64 reference."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(123)
    ids = torch.zeros(64, dtype=torch.long, device=device)
    ids[-1] = 1
    grad_rows = torch.randn((64, 64), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )

    got = _deterministic_embedding_grad_weight(
        ids,
        grad_rows,
        weight_shape=(8, 64),
        weight_dtype=torch.bfloat16,
    )
    ref_fp64 = _scalar_left_fold_reference(
        ids,
        grad_rows,
        vocab_size=8,
        weight_dtype=torch.float64,
        acc_dtype=torch.float64,
    )
    assert torch.allclose(
        got.cpu().double(),
        ref_fp64,
        atol=_BF16_GRAD_ATOL,
        rtol=_BF16_GRAD_RTOL,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_issue1085_highly_duplicated_ids_do_not_oom_on_cuda() -> None:
    """Issue #1085 exact repro: 2048 copies of id 0 + ids 1..2048 at [2049, 4096] BF16.

    Previously allocated (2049, 2048, 4096) BF16 (~32 GiB) and OOMed.
    """
    device = torch.device("cuda")
    vocab_size, hidden = 2049, 4096
    ids = torch.cat(
        [
            torch.zeros(2048, dtype=torch.long, device=device),
            torch.arange(1, vocab_size, dtype=torch.long, device=device),
        ]
    )
    gen = torch.Generator(device="cpu").manual_seed(1085)
    grad_rows = torch.randn((ids.numel(), hidden), generator=gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )

    torch.cuda.synchronize(device)
    base_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    got = _deterministic_embedding_grad_weight(
        ids,
        grad_rows,
        weight_shape=(vocab_size, hidden),
        weight_dtype=torch.bfloat16,
    )
    torch.cuda.synchronize(device)
    peak_delta_mb = (torch.cuda.max_memory_allocated(device) - base_bytes) / (1024 * 1024)

    # Output [2049, 4096] BF16 is ~16 MiB. The indirect Triton kernel avoids
    # materializing any [T, H] sorted-rows copy (< 64 MiB), while the portable
    # fallback caps chunked workspace at 32 MiB (< 256 MiB vs 32,784 MiB OOM).
    uses_triton = _can_use_triton_segment_kernel(grad_rows, torch.bfloat16, torch.float32)
    peak_bound_mb = 64.0 if uses_triton else 256.0
    assert peak_delta_mb < peak_bound_mb, f"unexpected peak delta: {peak_delta_mb:.1f} MiB"

    # Spot-check row 0 (sum of 2048 rows) and singleton rows against FP32 left-fold.
    expected_row0 = torch.zeros(hidden, dtype=torch.float32)
    grad_rows_cpu = grad_rows[:2048].cpu()
    for pos in range(2048):
        expected_row0 = expected_row0 + grad_rows_cpu[pos].float()
    assert torch.equal(got[0].cpu(), expected_row0.to(torch.bfloat16))
    assert torch.equal(got[1:], grad_rows[2048:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_triton_sentinel_invalid_ids_int32_and_heavy_hitter_hidden() -> None:
    """Verify sentinel invalid-id skipping, int32 ids, and low-unique BLOCK_H=128 path on CUDA."""
    if not _TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    device = torch.device("cuda")
    vocab_size, hidden = 16, 1024  # hidden >= 1024 + num_unique < 64 exercises BLOCK_H=128

    # All-invalid ids on CUDA must return exact zeros without crashing.
    all_invalid = _deterministic_embedding_grad_weight(
        torch.tensor([-5, vocab_size, vocab_size + 100], dtype=torch.int32, device=device),
        torch.ones((3, hidden), dtype=torch.bfloat16, device=device),
        weight_shape=(vocab_size, hidden),
        weight_dtype=torch.bfloat16,
    )
    assert torch.equal(all_invalid.cpu(), torch.zeros((vocab_size, hidden), dtype=torch.bfloat16))

    # Mixed int32 valid + invalid ids with heavy-hitter duplicates must match CPU bit-for-bit.
    gen = torch.Generator(device="cpu").manual_seed(999)
    ids_cpu = torch.cat(
        [
            torch.zeros(128, dtype=torch.int32),
            torch.tensor([-1, 3, vocab_size, 3, 15, 999], dtype=torch.int32),
        ]
    )
    rows_cpu = torch.randn((ids_cpu.numel(), hidden), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    got_cuda = _deterministic_embedding_grad_weight(
        ids_cpu.to(device),
        rows_cpu.to(device),
        weight_shape=(vocab_size, hidden),
        weight_dtype=torch.bfloat16,
    )
    expected = _scalar_left_fold_reference(
        ids_cpu,
        rows_cpu,
        vocab_size=vocab_size,
        weight_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
    )
    assert torch.equal(got_cuda.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows_dtype", "weight_dtype"),
    [
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
def test_cuda_triton_mixed_dtype_pairs_and_signed_zero_raw_bits(
    rows_dtype: torch.dtype, weight_dtype: torch.dtype
) -> None:
    """CUDA Triton path matches CPU bit-for-bit on mixed dtypes, -0.0, and subnormals."""
    if not _TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    device = torch.device("cuda")
    neg_zero = torch.tensor(-0.0, dtype=rows_dtype)
    subnormal = torch.tensor(1e-40 if rows_dtype != torch.float16 else 1e-6, dtype=rows_dtype)
    gen = torch.Generator(device="cpu").manual_seed(707)
    rand_rows = torch.randn((5, 300), generator=gen, dtype=torch.float32).to(rows_dtype)
    ids_cpu = torch.tensor([0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5], dtype=torch.long)
    rows_cpu = torch.cat(
        [
            torch.full((1, 300), neg_zero, dtype=rows_dtype),
            torch.full((2, 300), neg_zero, dtype=rows_dtype),
            torch.full((4, 300), subnormal, dtype=rows_dtype),
            torch.full((1, 300), neg_zero, dtype=rows_dtype),
            torch.zeros((1, 300), dtype=rows_dtype),
            rand_rows,
        ],
        dim=0,
    )

    got_triton = _deterministic_embedding_grad_weight(
        ids_cpu.to(device),
        rows_cpu.to(device),
        weight_shape=(8, 300),
        weight_dtype=weight_dtype,
        allow_triton=True,
    )
    got_portable = _deterministic_embedding_grad_weight(
        ids_cpu.to(device),
        rows_cpu.to(device),
        weight_shape=(8, 300),
        weight_dtype=weight_dtype,
        allow_triton=False,
    )
    expected = _scalar_left_fold_reference(
        ids_cpu,
        rows_cpu,
        vocab_size=8,
        weight_dtype=weight_dtype,
        acc_dtype=torch.float32,
    )
    bit_dtype = torch.int32 if weight_dtype == torch.float32 else torch.int16
    assert torch.equal(got_triton.cpu().view(bit_dtype), expected.view(bit_dtype))
    assert torch.equal(got_portable.cpu().view(bit_dtype), expected.view(bit_dtype))
    # Explicit -0.0 sign bit preservation on singleton (row 0) and short dup (row 1).
    neg_zero_out = torch.full((300,), -0.0, dtype=weight_dtype).view(bit_dtype)
    assert torch.equal(got_triton[0].cpu().view(bit_dtype), neg_zero_out)
    assert torch.equal(got_triton[1].cpu().view(bit_dtype), neg_zero_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_allow_triton_false_skips_triton_for_cuda_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """family='cuda' callers pass allow_triton=False and must never launch Triton."""
    import rl_engine.ops.autograd.embedding as emb_mod

    def _forbid(*args, **kwargs):
        raise AssertionError("Triton kernel must not be called when allow_triton=False")

    monkeypatch.setattr(emb_mod, "_reduce_sorted_segments_triton", _forbid)
    device = torch.device("cuda")
    ids = torch.tensor([0, 2, 0, 1, 2], dtype=torch.long, device=device)
    rows = torch.randn((5, 64), dtype=torch.bfloat16, device=device)

    got = _deterministic_embedding_grad_weight(
        ids,
        rows,
        weight_shape=(4, 64),
        weight_dtype=torch.bfloat16,
        allow_triton=False,
    )
    expected = _scalar_left_fold_reference(
        ids,
        rows,
        vocab_size=4,
        weight_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
    )
    assert torch.equal(got.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 CUDA GPUs")
def test_cuda_triton_launches_on_non_default_device_cuda_1() -> None:
    """Launching Triton on cuda:1 while current device is cuda:0 must succeed and match CPU."""
    if not _TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    gen = torch.Generator(device="cpu").manual_seed(1303)
    ids_cpu = torch.tensor([0, 3, 0, 0, 2, 5, 3, -1, 8], dtype=torch.long)
    rows_cpu = torch.randn((ids_cpu.numel(), 128), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )

    got_dev1 = _deterministic_embedding_grad_weight(
        ids_cpu.to(dev1),
        rows_cpu.to(dev1),
        weight_shape=(8, 128),
        weight_dtype=torch.bfloat16,
    )
    assert got_dev1.device == dev1
    assert torch.cuda.current_device() == 0
    expected = _scalar_left_fold_reference(
        ids_cpu,
        rows_cpu,
        vocab_size=8,
        weight_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
    )
    assert torch.equal(got_dev1.cpu().view(torch.int16), expected.view(torch.int16))


def test_canonical_embedding_preserves_fp64_grad_precision() -> None:
    """canonical_embedding must not narrow FP64 gradient rows to FP32 before reduction."""
    from rl_engine.ops.embedding.canonical_embedding import _reduce_embedding_grad_weight

    ids = torch.tensor([0, 0], dtype=torch.long)
    # 1.0 + 1e-12 loses 1e-12 completely if narrowed to FP32 before accumulation.
    grad_rows = torch.tensor([[1.0, -1.0], [1e-12, 1e-12]], dtype=torch.float64)

    for family in ("cuda", "pytorch"):
        got = _reduce_embedding_grad_weight(
            ids,
            grad_rows,
            weight_shape=(2, 2),
            weight_dtype=torch.float64,
            family=family,
        )
        expected = torch.tensor([[1.0 + 1e-12, -1.0 + 1e-12], [0.0, 0.0]], dtype=torch.float64)
        assert got.dtype == torch.float64
        assert torch.equal(got, expected)
