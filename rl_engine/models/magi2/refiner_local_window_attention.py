# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Refiner window planner and local-window attention for MAGI-2 (RFC #1114 row 43).

Contract ``magi2-refiner-local-window-attention-v1`` matches pinned SandAI
``MAGI-2-preview`` commit ``073c84f2102ec3c9287623113a103c14402770ad``
(``inference/model/magi2_refiner.py`` and
``inference/pipeline/refiner_data_proxy.py``):

- Window planning:
  - ``build_video_block_ranges`` & ``build_block_order`` handle arbitrary latent
    ``patch_nums = (T, H, W)`` and ``block_sizes = (bt, bh, bw)``, including
    unequal boundary blocks when ``patch_nums`` is not divisible by
    ``block_sizes``.
  - ``build_refiner_window_plan`` supports all three released modes:
    1. ``level="block", block_mode="grid"`` (3D ``BlockGridLocalAttn`` radius
       ``[-rt..rt] × [-rh..rh] × [-rw..rw]``).
    2. ``level="block", block_mode="scan"`` (1D ``BlockLocalAttn`` sliding
       window with ``left_width = window_width // 2`` and exact backward ranges).
    3. ``level="frame"`` (per-frame ``[i - r, i + r + 1)`` clamped to ``[0, T)``).
  - Appends dense context tail ranges (``video -> tail``, ``tail -> video``,
    ``tail -> tail``) when ``tail_tokens > 0`` and handles empty tails or empty
    video grids cleanly.
- Range splitting & LSE combination:
  - ``split_q_ranges_non_overlapping`` validates range bounds, drops empty
    ranges (``start == end``), and partitions overlapping query ranges into
    sorted disjoint intervals each paired with its ordered non-empty key ranges.
  - ``combine_multi_range_attention_lse`` performs numerically stable FP32
    log-sum-exp combination (safe for all-``-inf`` empty slices in both forward
    and backward).
- Execution backend:
  - ``refiner_local_window_attention`` dispatches each disjoint query interval's
    key ranges to Row 13's deterministic zero-atomic
    ``varlen_sink_attention`` (``sink=None, causal=False, softcap=0.0``) with
    FP32 intermediate outputs, combines multi-range outputs in canonical range
    order in FP32, and casts once to ``out_dtype``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

CONTRACT = "magi2-refiner-local-window-attention-v1"
BACKEND_ID = "cuda.magi2.refiner_local_window_attention"


def _require_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _max_range_len(ranges: torch.Tensor) -> int:
    if ranges.numel() == 0:
        return 0
    lengths = ranges[:, 1].to(torch.int64) - ranges[:, 0].to(torch.int64)
    return int(lengths.max().item())


def _cat_ranges(*ranges: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    valid = [r for r in ranges if r is not None and r.numel() > 0]
    if valid:
        return torch.cat(valid, dim=0).to(dtype=torch.int32).contiguous()
    return torch.empty((0, 2), device=device, dtype=torch.int32)


def _dim_block_sizes(dim_size: int, block_size: int, device: torch.device) -> torch.Tensor:
    _require_positive_int(dim_size, "dim_size")
    _require_positive_int(block_size, "block_size")
    num_blocks = math.ceil(dim_size / block_size)
    sizes = torch.full((num_blocks,), block_size, device=device, dtype=torch.int32)
    sizes[-1] = dim_size - block_size * (num_blocks - 1)
    return sizes


def build_video_block_ranges(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build contiguous ``[start, end)`` token ranges for each 3D video block.

    Matches ``Magi2RefinerDataProxy._build_video_block_ranges`` including
    unequal boundary blocks when ``patch_nums`` is not divisible by ``block_sizes``.
    """
    if len(patch_nums) != 3 or len(block_sizes) != 3:
        raise ValueError(
            f"patch_nums and block_sizes must be 3-tuples, got {patch_nums} and {block_sizes}"
        )
    dev = torch.device(device)
    t_num, h_num, w_num = (_require_non_negative_int(x, "patch_num") for x in patch_nums)
    bs_t, bs_h, bs_w = (_require_positive_int(x, "block_size") for x in block_sizes)
    if t_num == 0 or h_num == 0 or w_num == 0:
        return torch.empty((0, 2), device=dev, dtype=torch.int32)

    t_sizes = _dim_block_sizes(t_num, bs_t, dev)
    h_sizes = _dim_block_sizes(h_num, bs_h, dev)
    w_sizes = _dim_block_sizes(w_num, bs_w, dev)
    block_sizes_tensor = (
        t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]
    ).flatten()
    ends = torch.cumsum(block_sizes_tensor, dim=0)
    starts = ends - block_sizes_tensor
    return torch.stack([starts, ends], dim=1).to(torch.int32).contiguous()


def build_block_order(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    valid_token_num: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int]]:
    """Build block-grouped token permutation and inverse restore mapping.

    Returns ``(token_order, token_restore_order, video_block_ranges, block_grid_shape)``.
    """
    if len(patch_nums) != 3 or len(block_sizes) != 3:
        raise ValueError(
            f"patch_nums and block_sizes must be 3-tuples, got {patch_nums} and {block_sizes}"
        )
    dev = torch.device(device)
    p_nums = tuple(_require_non_negative_int(x, "patch_num") for x in patch_nums)
    b_sizes = tuple(_require_positive_int(x, "block_size") for x in block_sizes)
    valid_n = _require_non_negative_int(valid_token_num, "valid_token_num")
    video_token_num = math.prod(p_nums)
    if valid_n < video_token_num:
        raise ValueError(
            f"valid_token_num ({valid_n}) must be >= prod(patch_nums) ({video_token_num})"
        )

    if video_token_num == 0:
        token_order = torch.arange(valid_n, device=dev, dtype=torch.int32)
        restore = token_order.clone()
        empty_ranges = torch.empty((0, 2), device=dev, dtype=torch.int32)
        return token_order, restore, empty_ranges, (0, 0, 0)

    bs_t, bs_h, bs_w = b_sizes
    video_token_indices = torch.arange(video_token_num, device=dev, dtype=torch.int32).view(*p_nums)
    padded_nums = tuple(math.ceil(pn / bs) * bs for pn, bs in zip(p_nums, b_sizes, strict=True))
    padded = torch.full(padded_nums, -1, dtype=torch.int32, device=dev)
    padded[: p_nums[0], : p_nums[1], : p_nums[2]] = video_token_indices
    padded = (
        padded.view(
            padded_nums[0] // bs_t,
            bs_t,
            padded_nums[1] // bs_h,
            bs_h,
            padded_nums[2] // bs_w,
            bs_w,
        )
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(-1)
    )
    video_order = padded[padded >= 0]
    tail_indices = torch.arange(video_token_num, valid_n, device=dev, dtype=torch.int32)
    token_order = torch.cat([video_order, tail_indices], dim=0)
    token_restore_order = torch.empty_like(token_order)
    token_restore_order[token_order.long()] = torch.arange(
        token_order.numel(), device=dev, dtype=torch.int32
    )
    block_grid_shape = (
        math.ceil(p_nums[0] / bs_t),
        math.ceil(p_nums[1] / bs_h),
        math.ceil(p_nums[2] / bs_w),
    )
    video_block_ranges = build_video_block_ranges(p_nums, b_sizes, dev)
    return token_order, token_restore_order, video_block_ranges, block_grid_shape


def _dense_context_q_ranges(
    q_range: tuple[int, int], block_size: int, device: torch.device
) -> torch.Tensor:
    q_start, q_end = q_range
    if q_end <= q_start:
        return torch.empty((0, 2), device=device, dtype=torch.int32)
    step = max(1, int(block_size))
    q_starts = torch.arange(q_start, q_end, step, device=device, dtype=torch.int32)
    q_ends = torch.clamp(q_starts + step, max=q_end)
    return torch.stack((q_starts, q_ends), dim=1).contiguous()


def _build_scan_ranges(
    block_ranges: torch.Tensor, win_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    num_blocks = int(block_ranges.shape[0])
    dev = block_ranges.device
    if num_blocks == 0:
        empty = torch.empty((0, 2), device=dev, dtype=torch.int32)
        return empty, empty, empty, empty, 0
    window_width = min(num_blocks, max(1, int(win_size)))
    q_block = torch.arange(num_blocks, device=dev, dtype=torch.int32)
    left_width = window_width // 2
    window_start = (q_block - left_width).clamp(min=0, max=num_blocks - window_width)
    window_end = window_start + window_width
    q_ranges = block_ranges[q_block.long()].contiguous()
    k_ranges = torch.stack(
        [block_ranges[window_start.long(), 0], block_ranges[(window_end - 1).long(), 1]], dim=1
    ).contiguous()

    k_block = torch.arange(num_blocks, device=dev, dtype=torch.int32)
    first_q_block = torch.searchsorted(window_end, k_block, right=True, out_int32=True)
    last_q_block = torch.searchsorted(window_start, k_block, right=True, out_int32=True) - 1
    bwd_q_ranges = torch.stack(
        [block_ranges[first_q_block.long(), 0], block_ranges[last_q_block.long(), 1]], dim=1
    ).contiguous()
    bwd_k_ranges = block_ranges[k_block.long()].contiguous()
    return q_ranges, k_ranges, bwd_q_ranges, bwd_k_ranges, _max_range_len(q_ranges)


def _build_grid_ranges(
    block_ranges: torch.Tensor,
    block_grid_shape: tuple[int, int, int],
    radius: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    num_blocks = int(block_ranges.shape[0])
    dev = block_ranges.device
    if num_blocks == 0:
        empty = torch.empty((0, 2), device=dev, dtype=torch.int32)
        return empty, empty, empty, empty, 0
    nt, nh, nw = block_grid_shape
    if nt * nh * nw != num_blocks:
        raise ValueError(f"block_grid_shape product ({nt * nh * nw}) != num_blocks ({num_blocks})")
    rt, rh, rw = (_require_non_negative_int(r, "radius") for r in radius)
    q_block = torch.arange(num_blocks, device=dev, dtype=torch.int64)
    q_t = q_block // (nh * nw)
    q_h = (q_block // nw) % nh
    q_w = q_block % nw
    q_parts: list[torch.Tensor] = []
    k_parts: list[torch.Tensor] = []
    for dt in range(-rt, rt + 1):
        kt = q_t + dt
        valid_t = (kt >= 0) & (kt < nt)
        if not bool(valid_t.any()):
            continue
        for dh in range(-rh, rh + 1):
            kh = q_h + dh
            valid_th = valid_t & (kh >= 0) & (kh < nh)
            if not bool(valid_th.any()):
                continue
            for dw in range(-rw, rw + 1):
                kw = q_w + dw
                valid = valid_th & (kw >= 0) & (kw < nw)
                if not bool(valid.any()):
                    continue
                idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
                k_block = kt * (nh * nw) + kh * nw + kw
                q_parts.append(block_ranges[idx])
                k_parts.append(block_ranges[k_block[idx]])
    if not q_parts:
        empty = torch.empty((0, 2), device=dev, dtype=torch.int32)
        return empty, empty, empty, empty, 0
    q_ranges = torch.cat(q_parts, dim=0).to(torch.int32).contiguous()
    k_ranges = torch.cat(k_parts, dim=0).to(torch.int32).contiguous()
    return q_ranges, k_ranges, q_ranges, k_ranges, _max_range_len(q_ranges)


@dataclass(frozen=True)
class RefinerWindowPlan:
    """Complete query/key range plan and token permutation for MAGI-2 refiner attention."""

    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    bwd_q_ranges: torch.Tensor
    bwd_k_ranges: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    token_order: torch.Tensor
    token_restore_order: torch.Tensor
    block_grid_shape: tuple[int, int, int]
    video_block_ranges: torch.Tensor
    level: str
    block_mode: str | None
    total_tokens: int


def build_refiner_window_plan(
    patch_nums: tuple[int, int, int],
    *,
    tail_tokens: int = 0,
    level: str = "block",
    block_mode: str = "grid",
    block_sizes: tuple[int, int, int] = (1, 1, 1),
    radius: tuple[int, int, int] = (1, 1, 1),
    win_size: int = 1,
    frame_receptive_field: int = 1,
    device: torch.device | str = "cpu",
) -> RefinerWindowPlan:
    """Build refiner local-window attention ranges matching SandAI ``Magi2RefinerDataProxy``."""
    if len(patch_nums) != 3 or len(block_sizes) != 3 or len(radius) != 3:
        raise ValueError("patch_nums, block_sizes, and radius must all be 3-tuples")
    lvl = str(level).lower()
    if lvl not in {"block", "frame"}:
        raise ValueError(f"Unsupported window attention level: {level!r}")
    mode: str | None = str(block_mode).lower() if lvl == "block" else None
    if lvl == "block" and mode not in {"grid", "scan"}:
        raise ValueError(f"Unsupported block window mode: {block_mode!r}")

    p_nums = tuple(_require_non_negative_int(x, "patch_num") for x in patch_nums)
    tail_n = _require_non_negative_int(tail_tokens, "tail_tokens")
    b_sizes = tuple(_require_positive_int(x, "block_size") for x in block_sizes)
    rad = tuple(_require_non_negative_int(x, "radius") for x in radius)
    _require_positive_int(win_size, "win_size")
    _require_non_negative_int(frame_receptive_field, "frame_receptive_field")

    dev = torch.device(device)
    video_tokens = math.prod(p_nums)
    total_tokens = video_tokens + tail_n
    video_range = (0, video_tokens)
    tail_range = (video_tokens, total_tokens)

    if lvl == "block":
        token_order, token_restore_order, video_block_ranges, block_grid_shape = build_block_order(
            patch_nums=p_nums,
            block_sizes=b_sizes,
            valid_token_num=total_tokens,
            device=dev,
        )
        if mode == "grid":
            fwd_q, fwd_k, bwd_q, bwd_k, max_q = _build_grid_ranges(
                video_block_ranges, block_grid_shape, rad
            )
        else:
            fwd_q, fwd_k, bwd_q, bwd_k, max_q = _build_scan_ranges(video_block_ranges, win_size)
        video_dense_q = video_block_ranges
        dense_ctx_step = max(b_sizes[0] * b_sizes[1] * b_sizes[2], 1)
    else:
        token_order = torch.arange(total_tokens, device=dev, dtype=torch.int32)
        token_restore_order = token_order.clone()
        t_num, h_num, w_num = p_nums
        token_per_frame = h_num * w_num
        if t_num == 0 or token_per_frame == 0:
            empty = torch.empty((0, 2), device=dev, dtype=torch.int32)
            frame_ranges = empty
            fwd_q = fwd_k = bwd_q = bwd_k = empty
            max_q = 0
            block_grid_shape = (0, 0, 0)
        else:
            frame_idx = torch.arange(t_num, device=dev, dtype=torch.int32)
            frame_ranges = torch.stack(
                (frame_idx * token_per_frame, (frame_idx + 1) * token_per_frame), dim=1
            ).contiguous()
            fwd_start = (frame_idx - frame_receptive_field).clamp(min=0)
            fwd_end = (frame_idx + frame_receptive_field + 1).clamp(max=t_num)
            fwd_k = torch.stack(
                (fwd_start * token_per_frame, fwd_end * token_per_frame), dim=1
            ).contiguous()
            fwd_q = frame_ranges
            bwd_q = fwd_k
            bwd_k = frame_ranges
            max_q = token_per_frame
            block_grid_shape = (t_num, 1, 1)
        video_block_ranges = frame_ranges
        video_dense_q = frame_ranges
        dense_ctx_step = max(token_per_frame, 1)

    dense_q = torch.empty((0, 2), device=dev, dtype=torch.int32)
    dense_k = torch.empty((0, 2), device=dev, dtype=torch.int32)
    if tail_range[0] < tail_range[1]:
        tail_ctx_q = _dense_context_q_ranges(tail_range, dense_ctx_step, dev)
        q_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        if video_dense_q.numel() > 0:
            q_parts.append(video_dense_q)
            k_parts.append(
                torch.tensor(tail_range, device=dev, dtype=torch.int32)
                .view(1, 2)
                .expand(video_dense_q.shape[0], 2)
            )
            q_parts.append(tail_ctx_q)
            k_parts.append(
                torch.tensor(video_range, device=dev, dtype=torch.int32)
                .view(1, 2)
                .expand(tail_ctx_q.shape[0], 2)
            )
        q_parts.append(tail_ctx_q)
        k_parts.append(
            torch.tensor(tail_range, device=dev, dtype=torch.int32)
            .view(1, 2)
            .expand(tail_ctx_q.shape[0], 2)
        )
        dense_q = torch.cat(q_parts, dim=0).contiguous()
        dense_k = torch.cat(k_parts, dim=0).contiguous()

    q_ranges = _cat_ranges(dense_q, fwd_q, device=dev)
    k_ranges = _cat_ranges(dense_k, fwd_k, device=dev)
    bwd_q_ranges = _cat_ranges(dense_q, bwd_q, device=dev)
    bwd_k_ranges = _cat_ranges(dense_k, bwd_k, device=dev)
    return RefinerWindowPlan(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        bwd_q_ranges=bwd_q_ranges,
        bwd_k_ranges=bwd_k_ranges,
        max_seqlen_q=max(_max_range_len(q_ranges), max_q),
        max_seqlen_k=total_tokens,
        token_order=token_order,
        token_restore_order=token_restore_order,
        block_grid_shape=block_grid_shape,
        video_block_ranges=video_block_ranges,
        level=lvl,
        block_mode=mode,
        total_tokens=total_tokens,
    )


def split_q_ranges_non_overlapping(
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    *,
    total_q: int | None = None,
    total_k: int | None = None,
) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]:
    """Split potentially overlapping ``q_ranges`` into sorted disjoint query intervals.

    Matches SandAI ``_split_q_range_with_no_overlap`` while also validating range
    bounds and discarding empty query or key intervals (``start == end``).
    """
    if q_ranges.ndim != 2 or q_ranges.shape[1] != 2:
        raise ValueError(f"q_ranges must have shape (R, 2), got {tuple(q_ranges.shape)}")
    if k_ranges.ndim != 2 or k_ranges.shape[1] != 2:
        raise ValueError(f"k_ranges must have shape (R, 2), got {tuple(k_ranges.shape)}")
    if q_ranges.shape[0] != k_ranges.shape[0]:
        raise ValueError(
            f"q_ranges and k_ranges row counts differ: {q_ranges.shape[0]} vs {k_ranges.shape[0]}"
        )
    if q_ranges.shape[0] == 0:
        return [], []

    q_list = q_ranges.detach().cpu().to(torch.int64).tolist()
    k_list = k_ranges.detach().cpu().to(torch.int64).tolist()
    valid_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    boundaries: set[int] = set()
    for (q0, q1), (k0, k1) in zip(q_list, k_list, strict=True):
        if q0 < 0 or q1 < q0 or (total_q is not None and q1 > total_q):
            raise ValueError(f"invalid q_range [{q0}, {q1}) for total_q={total_q}")
        if k0 < 0 or k1 < k0 or (total_k is not None and k1 > total_k):
            raise ValueError(f"invalid k_range [{k0}, {k1}) for total_k={total_k}")
        if q0 == q1 or k0 == k1:
            continue
        valid_pairs.append(((q0, q1), (k0, k1)))
        boundaries.add(q0)
        boundaries.add(q1)

    if not valid_pairs:
        return [], []

    sorted_b = sorted(boundaries)
    disjoint_q: list[tuple[int, int]] = []
    grouped_k: list[list[tuple[int, int]]] = []
    for c0, c1 in zip(sorted_b[:-1], sorted_b[1:], strict=True):
        ks = [kr for (q0, q1), kr in valid_pairs if q0 <= c0 and c1 <= q1]
        if ks:
            disjoint_q.append((c0, c1))
            grouped_k.append(ks)
    return disjoint_q, grouped_k


def combine_multi_range_attention_lse(
    outs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine multiple attention sub-range outputs using FP32 log-sum-exp.

    Args:
        outs: Non-empty sequence of tensors shaped ``(q_len, H_q, D)``.
        lses: Matching sequence of natural-log LSE tensors shaped ``(H_q, q_len)``.

    Returns:
        ``(out_fp32, lse_fp32)`` with shapes ``(q_len, H_q, D)`` and ``(H_q, q_len)``.
        Safe when one or all sub-ranges have ``-inf`` LSE in both forward and backward.
    """
    if len(outs) == 0 or len(outs) != len(lses):
        raise ValueError(
            f"combine_multi_range_attention_lse requires non-empty equal sequences, "
            f"got {len(outs)} and {len(lses)}"
        )
    acc_out = outs[0].float()
    acc_lse = torch.where(
        lses[0].float() == torch.inf,
        torch.full_like(lses[0].float(), -torch.inf),
        lses[0].float(),
    )
    for out_i, lse_i in zip(outs[1:], lses[1:], strict=True):
        o_f = out_i.float()
        l_f = lse_i.float()
        l_f = torch.where(l_f == torch.inf, torch.full_like(l_f, -torch.inf), l_f)
        max_lse = torch.maximum(acc_lse, l_f)
        finite_max = torch.isfinite(max_lse)
        max_safe = torch.where(finite_max, max_lse, torch.zeros_like(max_lse))
        se_a = torch.where(finite_max, torch.exp(acc_lse - max_safe), torch.zeros_like(acc_lse))
        se_b = torch.where(finite_max, torch.exp(l_f - max_safe), torch.zeros_like(l_f))
        sum_se = se_a + se_b
        denom_safe = torch.where(finite_max, sum_se, torch.ones_like(sum_se))
        w_a = (se_a / denom_safe).transpose(0, 1).unsqueeze(-1)
        w_b = (se_b / denom_safe).transpose(0, 1).unsqueeze(-1)
        acc_out = acc_out * w_a + o_f * w_b
        acc_lse = torch.where(
            finite_max,
            torch.log(denom_safe) + max_safe,
            torch.full_like(max_lse, -torch.inf),
        )
    return acc_out, acc_lse


def refiner_local_window_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    *,
    scale: float | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 masked-attention reference oracle for arbitrary ``(q_ranges, k_ranges)``."""
    total_q, h_q, head_dim = q.shape
    total_k, h_kv, _ = k.shape
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads_q ({h_q}) must be divisible by num_heads_kv ({h_kv})")
    resolved_scale = (head_dim**-0.5) if scale is None else float(scale)
    resolved_out = q.dtype if out_dtype is None else out_dtype

    mask = torch.zeros((total_q, total_k), device=q.device, dtype=torch.bool)
    q_list = q_ranges.detach().cpu().to(torch.int64).tolist()
    k_list = k_ranges.detach().cpu().to(torch.int64).tolist()
    for (q0, q1), (k0, k1) in zip(q_list, k_list, strict=True):
        if q1 > q0 and k1 > k0:
            mask[q0:q1, k0:k1] = True

    qf = q.float().transpose(0, 1)  # (H_q, S_q, D)
    rep = h_q // h_kv
    kf = k.float().repeat_interleave(rep, dim=1).transpose(0, 1)  # (H_q, S_k, D)
    vf = v.float().repeat_interleave(rep, dim=1).transpose(0, 1)  # (H_q, S_k, D)

    scores = torch.matmul(qf, kf.transpose(-1, -2)) * resolved_scale
    scores = scores.masked_fill(~mask.unsqueeze(0), -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)  # (H_q, S_q)
    has_key = mask.any(dim=-1)  # (S_q,)
    scores_safe = torch.where(has_key.view(1, total_q, 1), scores, torch.zeros_like(scores))
    probs = torch.softmax(scores_safe, dim=-1)
    probs = torch.where(has_key.view(1, total_q, 1), probs, torch.zeros_like(probs))
    out = torch.matmul(probs, vf).transpose(0, 1).to(resolved_out)
    lse = torch.where(has_key.unsqueeze(0), lse, torch.full_like(lse, -torch.inf))
    return out, lse


@dataclass(frozen=True)
class RefinerLocalWindowAttentionResult:
    """Output, natural-log LSE, and execution metadata for refiner local-window attention."""

    out: torch.Tensor
    lse: torch.Tensor
    num_disjoint_q_groups: int
    max_k_ranges_per_q: int
    contract: str = CONTRACT
    backend_id: str = BACKEND_ID


class _MultiRangeRefinerAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        disjoint_q: list[tuple[int, int]],
        grouped_k: list[list[tuple[int, int]]],
        scale: float,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rl_engine.backends.shared.triton.model_specific.magi2 import (
            varlen_sink_attention as triton_ops,
        )

        q_c = q.detach().contiguous()
        k_c = k.detach().contiguous()
        v_c = v.detach().contiguous()
        total_q, h_q, head_dim = q_c.shape

        out_fp32 = torch.zeros((total_q, h_q, head_dim), device=q_c.device, dtype=torch.float32)
        lse = torch.full((h_q, total_q), -torch.inf, device=q_c.device, dtype=torch.float32)
        for (q0, q1), kr_list in zip(disjoint_q, grouped_k, strict=True):
            q_len = q1 - q0
            q_slice = q_c[q0:q1]
            cu_q = torch.tensor([0, q_len], device=q_c.device, dtype=torch.int32)
            sub_outs: list[torch.Tensor] = []
            sub_lses: list[torch.Tensor] = []
            for k0, k1 in kr_list:
                k_len = k1 - k0
                cu_k = torch.tensor([0, k_len], device=q_c.device, dtype=torch.int32)
                sub_o, sub_l = triton_ops.varlen_sink_attn_fwd(
                    q_slice,
                    k_c[k0:k1],
                    v_c[k0:k1],
                    cu_q,
                    cu_k,
                    max_seqlen_q=q_len,
                    sink_2d=None,
                    scale=scale,
                    softcap=0.0,
                    causal=False,
                    out_dtype=torch.float32,
                )
                sub_outs.append(sub_o)
                sub_lses.append(sub_l)
            comb_o, comb_l = combine_multi_range_attention_lse(sub_outs, sub_lses)
            out_fp32[q0:q1] = comb_o
            lse[:, q0:q1] = comb_l

        ctx.save_for_backward(q_c, k_c, v_c, out_fp32, lse)
        ctx.disjoint_q = disjoint_q
        ctx.grouped_k = grouped_k
        ctx.scale = scale
        ctx.mark_non_differentiable(lse)
        return out_fp32.to(out_dtype), lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
        del grad_lse
        from rl_engine.backends.shared.triton.model_specific.magi2 import (
            varlen_sink_attention as triton_ops,
        )

        q_c, k_c, v_c, out_fp32, lse = ctx.saved_tensors
        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_dkdv = need_dk or need_dv

        go_c = grad_out.detach().to(q_c.dtype).contiguous()
        dq_fp32 = (
            torch.zeros(q_c.shape, device=q_c.device, dtype=torch.float32) if need_dq else None
        )
        dk_fp32 = (
            torch.zeros(k_c.shape, device=k_c.device, dtype=torch.float32) if need_dk else None
        )
        dv_fp32 = (
            torch.zeros(v_c.shape, device=v_c.device, dtype=torch.float32) if need_dv else None
        )

        for (q0, q1), kr_list in zip(ctx.disjoint_q, ctx.grouped_k, strict=True):
            q_len = q1 - q0
            q_slice = q_c[q0:q1]
            go_slice = go_c[q0:q1]
            o_slice = out_fp32[q0:q1]
            l_slice = lse[:, q0:q1].contiguous()
            cu_q = torch.tensor([0, q_len], device=q_c.device, dtype=torch.int32)
            # Use the GLOBAL combined (out_fp32, lse) so delta = <dO, O_total>
            # and P_i = exp(QK_i^T - LSE_total) yield exact multi-range gradients.
            for k0, k1 in kr_list:
                k_len = k1 - k0
                cu_k = torch.tensor([0, k_len], device=q_c.device, dtype=torch.int32)
                dq_i, dk_i, dv_i, _ = triton_ops.varlen_sink_attn_bwd(
                    go_slice,
                    q_slice,
                    k_c[k0:k1],
                    v_c[k0:k1],
                    o_slice,
                    l_slice,
                    cu_q,
                    cu_k,
                    max_seqlen_q=q_len,
                    max_seqlen_k=k_len,
                    sink_2d=None,
                    scale=ctx.scale,
                    softcap=0.0,
                    causal=False,
                    need_dq=need_dq,
                    need_dkdv=need_dkdv,
                    need_dsink=False,
                )
                if dq_fp32 is not None and dq_i is not None:
                    dq_fp32[q0:q1] = dq_fp32[q0:q1] + dq_i.float()
                if dk_fp32 is not None and dk_i is not None:
                    dk_fp32[k0:k1] = dk_fp32[k0:k1] + dk_i.float()
                if dv_fp32 is not None and dv_i is not None:
                    dv_fp32[k0:k1] = dv_fp32[k0:k1] + dv_i.float()

        return (
            dq_fp32.to(q_c.dtype) if dq_fp32 is not None else None,
            dk_fp32.to(k_c.dtype) if dk_fp32 is not None else None,
            dv_fp32.to(v_c.dtype) if dv_fp32 is not None else None,
            None,
            None,
            None,
            None,
        )


def refiner_local_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    *,
    scale: float | None = None,
    out_dtype: torch.dtype | None = None,
) -> RefinerLocalWindowAttentionResult:
    """Execute deterministic CUDA refiner local-window attention using Row 13 varlen kernel.

    Splits overlapping ``q_ranges`` into sorted disjoint query intervals, runs
    ``varlen_sink_attn_fwd`` (``sink=None, causal=False, softcap=0.0``) with
    FP32 intermediate outputs for each key range in canonical order, combines
    multi-range outputs via ``combine_multi_range_attention_lse`` in FP32, and
    casts once to ``out_dtype``. Backward passes the global combined ``(out, lse)``
    into ``varlen_sink_attn_bwd`` so multi-range softmax Jacobian gradients are exact.
    """
    if not q.is_cuda:
        raise ValueError(f"refiner_local_window_attention requires CUDA tensors, got {q.device}")

    total_q, h_q, head_dim = q.shape
    total_k = k.shape[0]
    resolved_scale = (head_dim**-0.5) if scale is None else float(scale)
    resolved_out = q.dtype if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")

    disjoint_q, grouped_k = split_q_ranges_non_overlapping(
        q_ranges, k_ranges, total_q=total_q, total_k=total_k
    )
    if not disjoint_q:
        return RefinerLocalWindowAttentionResult(
            out=torch.zeros((total_q, h_q, head_dim), device=q.device, dtype=resolved_out),
            lse=torch.full((h_q, total_q), -torch.inf, device=q.device, dtype=torch.float32),
            num_disjoint_q_groups=0,
            max_k_ranges_per_q=0,
        )

    max_kr = max(len(kr) for kr in grouped_k)
    out, lse = _MultiRangeRefinerAttnFn.apply(
        q, k, v, disjoint_q, grouped_k, resolved_scale, resolved_out
    )
    return RefinerLocalWindowAttentionResult(
        out=out,
        lse=lse,
        num_disjoint_q_groups=len(disjoint_q),
        max_k_ranges_per_q=max_kr,
    )


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "RefinerLocalWindowAttentionResult",
    "RefinerWindowPlan",
    "build_block_order",
    "build_refiner_window_plan",
    "build_video_block_ranges",
    "combine_multi_range_attention_lse",
    "refiner_local_window_attention",
    "refiner_local_window_attention_reference",
    "split_q_ranges_non_overlapping",
]
