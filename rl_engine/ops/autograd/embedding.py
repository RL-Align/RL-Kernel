# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic embedding parameter-gradient reduction.

Accumulates duplicate token rows in ascending occurrence order in widened
precision (FP32 for FP16/BF16/FP32 inputs; FP64 for FP64 inputs) without
materializing an ``O(num_unique * max_count * hidden)`` padded tensor.

Signed-zero contract:
- Every unique token segment initializes its accumulator from its first
  occurrence (rather than adding trailing ``+0.0`` padding slots), so IEEE-754
  ``-0.0`` is preserved on singleton and all-``-0.0`` duplicate segments
  independently of the batch's maximum duplicate count.

Execution paths:
- On CUDA/ROCm accelerators with Triton available and ``allow_triton=True``, a
  dedicated atomic-free sorted-segment Triton kernel reduces each unique token
  segment directly into ``grad_weight`` with zero padded workspace.
- On ``family="cuda"`` SM90 callers (which pass ``allow_triton=False`` to keep
  the CUDA backend family off Triton), CPU, Ascend NPU, FP64, double-backward,
  or environments without Triton, a bounded-memory pure-PyTorch fallback
  executes the exact same ascending-order FP32/FP64 left-fold, preserving
  bitwise equivalence for finite inputs across devices.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_TRITON_SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
# ROCm also reports device.type == "cuda" in PyTorch.
_TRITON_ACCELERATOR_DEVICES = frozenset({"cuda"})
_TRITON_BLOCK_H = 256
_TRITON_HEAVY_HITTER_BLOCK_H = 128
_TRITON_HEAVY_HITTER_MAX_UNIQUE = 64
# Cap portable padded chunk workspace at 32 MiB so extreme duplicate counts
# (e.g. one token repeated thousands of times alongside thousands of unique ids)
# never OOM while preserving exact ascending-order FP32/FP64 accumulation.
_PORTABLE_CHUNK_BUDGET_BYTES = 32 * 1024 * 1024


if _TRITON_AVAILABLE:

    @triton.jit
    def _sorted_segment_embedding_bwd_kernel(
        unique_ids_ptr,
        starts_ptr,
        counts_ptr,
        order_ptr,
        grad_rows_ptr,
        grad_weight_ptr,
        row_stride,
        grad_weight_stride,
        vocab_size,
        hidden_size,
        BLOCK_H: tl.constexpr,
        EVEN_H: tl.constexpr,
    ):
        seg_idx = tl.program_id(0)
        uid = tl.load(unique_ids_ptr + seg_idx).to(tl.int64)
        # Out-of-range token ids are clamped to sentinel ``vocab_size`` on device
        # without a host-synchronizing boolean-mask gather.
        if uid >= vocab_size:
            return

        h_block = tl.program_id(1)
        cols = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        cols_i64 = cols.to(tl.int64)

        start = tl.load(starts_ptr + seg_idx).to(tl.int64)
        count = tl.load(counts_ptr + seg_idx).to(tl.int64)
        row_stride_i64 = tl.cast(row_stride, tl.int64)
        gw_stride_i64 = tl.cast(grad_weight_stride, tl.int64)

        src0 = tl.load(order_ptr + start).to(tl.int64)
        if EVEN_H:
            acc = tl.load(grad_rows_ptr + src0 * row_stride_i64 + cols_i64).to(tl.float32)
            for offset in range(1, count):
                src = tl.load(order_ptr + start + offset).to(tl.int64)
                row_vals = tl.load(grad_rows_ptr + src * row_stride_i64 + cols_i64).to(tl.float32)
                acc = acc + row_vals
            tl.store(
                grad_weight_ptr + uid * gw_stride_i64 + cols_i64,
                acc.to(grad_weight_ptr.dtype.element_ty),
            )
        else:
            mask = cols < hidden_size
            acc = tl.load(
                grad_rows_ptr + src0 * row_stride_i64 + cols_i64,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            for offset in range(1, count):
                src = tl.load(order_ptr + start + offset).to(tl.int64)
                row_vals = tl.load(
                    grad_rows_ptr + src * row_stride_i64 + cols_i64,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc = acc + row_vals
            tl.store(
                grad_weight_ptr + uid * gw_stride_i64 + cols_i64,
                acc.to(grad_weight_ptr.dtype.element_ty),
                mask=mask,
            )


def _accumulation_dtype(grad_dtype: torch.dtype, weight_dtype: torch.dtype) -> torch.dtype:
    if grad_dtype == torch.float64 or weight_dtype == torch.float64:
        return torch.float64
    return torch.float32


def _can_use_triton_segment_kernel(
    sorted_rows: torch.Tensor,
    weight_dtype: torch.dtype,
    acc_dtype: torch.dtype,
) -> bool:
    return (
        _TRITON_AVAILABLE
        and sorted_rows.device.type in _TRITON_ACCELERATOR_DEVICES
        and acc_dtype == torch.float32
        and sorted_rows.dtype in _TRITON_SUPPORTED_DTYPES
        and weight_dtype in _TRITON_SUPPORTED_DTYPES
        and not (torch.is_grad_enabled() and sorted_rows.requires_grad)
    )


def _reduce_sorted_segments_triton(
    unique_ids: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    order: torch.Tensor,
    grad_rows: torch.Tensor,
    grad_weight: torch.Tensor,
    *,
    vocab_size: int,
) -> None:
    num_unique = int(unique_ids.numel())
    hidden_size = int(grad_rows.size(1))
    if num_unique == 0 or hidden_size == 0:
        return
    rows_contig = grad_rows if grad_rows.stride(1) == 1 else grad_rows.contiguous()
    # Fan out hidden-dimension CTAs on low-unique heavy-hitter batches while
    # preserving identical per-column ascending FP32 left-fold order.
    if num_unique < _TRITON_HEAVY_HITTER_MAX_UNIQUE and hidden_size >= 1024:
        block_h = _TRITON_HEAVY_HITTER_BLOCK_H
    else:
        block_h = _TRITON_BLOCK_H
    grid = (num_unique, triton.cdiv(hidden_size, block_h))
    with torch.cuda.device(rows_contig.device):
        _sorted_segment_embedding_bwd_kernel[grid](
            unique_ids.contiguous(),
            starts.contiguous(),
            counts.contiguous(),
            order.contiguous(),
            rows_contig,
            grad_weight,
            rows_contig.stride(0),
            grad_weight.stride(0),
            vocab_size,
            hidden_size,
            BLOCK_H=block_h,
            EVEN_H=(hidden_size % block_h == 0),
            num_warps=4,
        )


def _reduce_sorted_segments_portable(
    unique_ids: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    sorted_rows: torch.Tensor,
    grad_weight: torch.Tensor,
    *,
    acc_dtype: torch.dtype,
    chunk_budget_bytes: int = _PORTABLE_CHUNK_BUDGET_BYTES,
) -> None:
    """Bounded-memory pure-PyTorch ascending-order segment reduction."""
    hidden_size = int(sorted_rows.size(1))
    if unique_ids.numel() == 0 or hidden_size == 0:
        return

    weight_dtype = grad_weight.dtype

    # Fast-path singleton segments (no accumulation needed, zero padded allocation).
    single_mask = counts == 1
    if bool(single_mask.any().item()):
        single_uids = unique_ids[single_mask]
        single_starts = starts[single_mask]
        grad_weight[single_uids] = (
            sorted_rows.index_select(0, single_starts).to(acc_dtype).to(weight_dtype)
        )

    dup_mask = ~single_mask
    if not bool(dup_mask.any().item()):
        return

    dup_uids = unique_ids[dup_mask]
    dup_starts = starts[dup_mask]
    dup_counts = counts[dup_mask]

    # Group duplicate segments by multiplicity so short segments are never padded
    # to the length of a single heavy-hitter token id. Segment ordering across
    # distinct unique_ids does not affect per-row arithmetic; within each segment
    # rows are still summed in strict ascending order.
    count_order = torch.argsort(dup_counts, stable=True)
    dup_uids = dup_uids.index_select(0, count_order)
    dup_starts = dup_starts.index_select(0, count_order)
    dup_counts = dup_counts.index_select(0, count_order)

    elem_bytes = torch.empty((), dtype=acc_dtype).element_size()
    row_bytes = max(hidden_size * elem_bytes, 1)
    budget = max(int(chunk_budget_bytes), row_bytes)
    dup_counts_list = dup_counts.tolist()
    dup_starts_list = dup_starts.tolist()
    num_dup = len(dup_counts_list)
    device = sorted_rows.device

    lo = 0
    while lo < num_dup:
        first_count = int(dup_counts_list[lo])
        if first_count * row_bytes > budget:
            # Heavy-hitter segment: stream sequentially in O(hidden) memory.
            seg_start = int(dup_starts_list[lo])
            acc = sorted_rows[seg_start].to(acc_dtype)
            for pos in range(seg_start + 1, seg_start + first_count):
                acc = acc + sorted_rows[pos].to(acc_dtype)
            grad_weight[dup_uids[lo]] = acc.to(weight_dtype)
            lo += 1
            continue

        # Greedily grow [lo, hi) while (hi - lo) * max_count * row_bytes <= budget.
        hi = lo + 1
        chunk_max_count = first_count
        while hi < num_dup:
            cand_max = int(dup_counts_list[hi])
            if (hi - lo + 1) * cand_max * row_bytes > budget:
                break
            chunk_max_count = cand_max
            hi += 1

        chunk_u = hi - lo
        chunk_uids = dup_uids[lo:hi]
        chunk_starts = dup_starts[lo:hi]
        chunk_counts = dup_counts[lo:hi]
        chunk_total = int(chunk_counts.sum().item())

        seg_idx = torch.arange(chunk_u, device=device, dtype=torch.long).repeat_interleave(
            chunk_counts
        )
        local_offsets = torch.cumsum(chunk_counts, dim=0) - chunk_counts
        slot_idx = torch.arange(
            chunk_total, device=device, dtype=torch.long
        ) - local_offsets.repeat_interleave(chunk_counts)
        row_idx = chunk_starts.repeat_interleave(chunk_counts) + slot_idx

        padded = torch.zeros(
            (chunk_u, chunk_max_count, hidden_size),
            device=device,
            dtype=acc_dtype,
        )
        padded[seg_idx, slot_idx] = sorted_rows.index_select(0, row_idx).to(acc_dtype)

        acc = padded[:, 0]
        for slot in range(1, chunk_max_count):
            active = (slot < chunk_counts).unsqueeze(1)
            acc = torch.where(active, acc + padded[:, slot], acc)

        grad_weight[chunk_uids] = acc.to(weight_dtype)
        lo = hi


def _deterministic_embedding_grad_weight(
    ids: torch.Tensor,
    grad_rows: torch.Tensor,
    *,
    weight_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
    allow_triton: bool = True,
) -> torch.Tensor:
    vocab_size = int(weight_shape[0])
    grad_weight = torch.zeros(
        weight_shape,
        device=grad_rows.device,
        dtype=weight_dtype,
    )
    if ids.numel() == 0:
        return grad_weight

    acc_dtype = _accumulation_dtype(grad_rows.dtype, weight_dtype)
    if allow_triton and _can_use_triton_segment_kernel(grad_rows, weight_dtype, acc_dtype):
        # Zero-copy indirect path: clamp out-of-range ids to sentinel vocab_size
        # (avoiding boolean-mask nonzero sync and two full [T, H] row copies),
        # sort ids stably, and gather grad_rows directly inside the Triton kernel.
        ids_i64 = ids if ids.dtype == torch.int64 else ids.to(torch.int64)
        clamped_ids = torch.where((ids_i64 >= 0) & (ids_i64 < vocab_size), ids_i64, vocab_size)
        sorted_ids, order = torch.sort(clamped_ids, stable=True)
        unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        starts = torch.cumsum(counts, dim=0) - counts
        _reduce_sorted_segments_triton(
            unique_ids,
            starts,
            counts,
            order,
            grad_rows,
            grad_weight,
            vocab_size=vocab_size,
        )
        return grad_weight

    valid = (ids >= 0) & (ids < vocab_size)
    ids = ids[valid]
    grad_rows = grad_rows[valid]
    if ids.numel() == 0:
        return grad_weight

    order = torch.argsort(ids, stable=True)
    sorted_ids = ids.index_select(0, order)
    sorted_rows = grad_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts

    _reduce_sorted_segments_portable(
        unique_ids,
        starts,
        counts,
        sorted_rows,
        grad_weight,
        acc_dtype=acc_dtype,
    )
    return grad_weight


deterministic_embedding_grad_weight = _deterministic_embedding_grad_weight

__all__ = [
    "_deterministic_embedding_grad_weight",
    "deterministic_embedding_grad_weight",
]
