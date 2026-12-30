# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA W4A8 linear of the Vidu S3 Pro backbones, dense and grouped (RFC #1015 row 21).

Byte-equal to :mod:`rl_engine.reference.vidu_s3.w4a8`, which defines the stored format and the
arithmetic (``csrc/cuda/moe/vidu_w4a8_gemm.cu``). This is the released **performance / audit**
profile: a strict BF16 pass must not select it, and its output is not the BF16 output.

The bytes cannot depend on the batch: a row's scale reads that row only, the int32 sum is exact in
any order, and the fp32 epilogue is elementwise. The LoRA term follows an fp32 order fixed per row.

Routing (grouped form) is a plan sorted by expert: ``expert_offsets [E + 1]`` int32 with
``offsets[0] = 0`` and ``offsets[E] = rows``, and ``row_index[i]``, the token routed row ``i``
reads. The values are trusted, because checking them needs a host sync. Everything else that is
unsupported (dtype, shape, stride, device, missing extension) raises; there is no fallback.
Inputs must be finite.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.reference.vidu_s3.w4a8 import (
    ACT_DTYPES,
    K_BLOCK,
    LowRank,
    W4A8Weight,
    check_weight,
    padded_width,
)

IMPL_ID = (
    "cuda:vidu_w4a8_gemm:v1(a8=rint(x*inv_smooth/s),w8=int8(nibble*g16),s32-full-k,"
    "y=round((acc*s)*channel_scale),lora=round(base32+scale*low32))"
)


def _extension():
    try:
        import rl_engine._C as ext
    except ImportError as exc:
        raise RuntimeError("the Vidu S3 W4A8 GEMM needs the CUDA extension rl_engine._C") from exc
    if not hasattr(ext, "vidu_w4a8_gemm"):
        raise RuntimeError("rl_engine._C was built without vidu_w4a8_gemm; rebuild the extension")
    return ext


def _forward_only(*tensors: Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("the W4A8 linear is a forward-only performance path (no gradient)")


def _check_activation(x: Tensor, dtype: torch.dtype) -> None:
    if not x.is_cuda or x.dtype not in ACT_DTYPES:
        raise ValueError(f"x must be a CUDA fp16, bf16 or fp32 tensor, got {x.dtype} on {x.device}")
    if x.dim() != 2 or x.shape[1] < 1 or (x.shape[1] > 1 and x.stride(1) != 1):
        raise ValueError(f"x must be [M, K] with unit column stride, got {tuple(x.shape)}")
    if dtype not in ACT_DTYPES:
        raise ValueError(f"output dtype must be fp16, bf16 or fp32, got {dtype}")


def _check_device(device: torch.device, **tensors: Tensor) -> None:
    for name, t in tensors.items():
        if t.device != device:
            raise ValueError(f"{name} must be on {device}, got {t.device}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _check_lora(lora: LowRank, lead: tuple[int, ...], n: int, k: int, device) -> int:
    r = lora.a.shape[-2] if lora.a.dim() == len(lead) + 2 else 0
    if r < 1 or lora.a.shape != (*lead, r, k) or lora.b.shape != (*lead, n, r):
        raise ValueError(
            f"LoRA must be A {[*lead, 'r', k]} and B {[*lead, n, 'r']}, "
            f"got {list(lora.a.shape)} and {list(lora.b.shape)}"
        )
    if lora.a.dtype != torch.bfloat16 or lora.b.dtype != torch.bfloat16:
        raise ValueError(f"LoRA factors must be bf16, got {lora.a.dtype} and {lora.b.dtype}")
    _check_device(device, lora_a=lora.a, lora_b=lora.b)
    return r


def _expert_of_row(offsets: Tensor, rows: int) -> Tensor:
    index = torch.arange(rows, device=offsets.device, dtype=torch.int32)
    return torch.searchsorted(offsets[1:].contiguous(), index, right=True, out_int32=True)


def _row_blocks(offsets: Tensor, rows: int, tile: int) -> tuple[Tensor, Tensor]:
    """Expert and first row of each row block of one expert (int32).

    The number of blocks is a bound, so nothing syncs with the host. Blocks past the last expert
    start at or after its last row and compute nothing; an empty expert owns no block.
    """
    experts = offsets.numel() - 1
    bound = min(rows, (rows + tile - 1) // tile + experts - 1)
    blocks = (offsets.diff() + (tile - 1)) // tile
    last = blocks.cumsum(0, dtype=torch.int32)
    index = torch.arange(bound, device=offsets.device, dtype=torch.int32)
    expert = torch.searchsorted(last, index, right=True, out_int32=True).clamp_(max=experts - 1)
    return expert, offsets[expert] + (index - (last - blocks)[expert]) * tile


class RowPlan(NamedTuple):
    """Row bookkeeping of one routing; built by :func:`plan_rows`, shared by fc1 and fc2."""

    offsets: Tensor
    expert_of_row: Tensor
    block_expert: Tensor
    block_start: Tensor


def plan_rows(expert_offsets: Tensor, rows: int, *, check_range: bool = True) -> RowPlan:
    """Plan of ``rows`` routed rows sorted by expert; ``expert_offsets`` is int32 ``[E + 1]``.

    The kernels index with the offsets, so they must ascend from 0 to ``rows``. Checking that
    syncs with the host; ``check_range=False`` skips it and the caller then guarantees it.
    """
    if not expert_offsets.is_cuda or expert_offsets.dtype != torch.int32:
        raise ValueError(f"expert_offsets must be CUDA int32, got {expert_offsets.dtype}")
    if expert_offsets.dim() != 1 or expert_offsets.numel() < 2 or rows < 0:
        raise ValueError(f"expert_offsets must be [E + 1], got {list(expert_offsets.shape)}")
    if check_range:
        # compare neighbours: an int32 difference can wrap and look ascending
        falls = (expert_offsets[1:] < expert_offsets[:-1]).any().int()
        first, last, falling = torch.stack((expert_offsets[0], expert_offsets[-1], falls)).tolist()
        if first != 0 or last != rows or falling:
            raise ValueError(f"expert_offsets must ascend from 0 to {rows}, got {first} to {last}")
    if not rows:
        none = expert_offsets.new_empty(0)
        return RowPlan(expert_offsets, none, none, none)
    blocks = _row_blocks(expert_offsets, rows, _extension().vidu_w4a8_tile_rows())
    return RowPlan(expert_offsets, _expert_of_row(expert_offsets, rows), *blocks)


def _quantize(ext, x, row_index, ids, inv_smooth, rows: int, kp: int) -> tuple[Tensor, Tensor]:
    q = torch.empty((rows, kp), device=x.device, dtype=torch.int8)
    row_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    ext.vidu_w4a8_quantize(x, row_index, ids, inv_smooth, q, row_scale)
    return q, row_scale


def _lora_down(ext, x, row_index, ids, lora: LowRank, rows: int, r: int) -> Tensor:
    z = torch.empty((rows, r), device=x.device, dtype=torch.float32)
    ext.vidu_w4a8_lora_down(x, row_index, ids, lora.a, z)
    return z


def _gemm(
    ext,
    q: Tensor,
    row_scale: Tensor,
    w: W4A8Weight,
    n: int,
    dtype: torch.dtype,
    plan: RowPlan | None = None,
    z: Tensor | None = None,
    lora: LowRank | None = None,
) -> Tensor:
    rows = q.shape[0]
    y = torch.empty((rows, n), device=q.device, dtype=dtype)
    if rows:
        ext.vidu_w4a8_gemm(
            q,
            row_scale,
            w.weight,
            w.group_scale,
            w.channel_scale,
            y,
            None if plan is None else plan.block_expert,
            None if plan is None else plan.block_start,
            None if plan is None else plan.offsets,
            z,
            None if lora is None else lora.b,
            0.0 if lora is None else float(lora.scale),
        )
    return y


def quantize_rows(x: Tensor, inv_smooth: Tensor) -> tuple[Tensor, Tensor]:
    """Int8 rows ``[M, Kp]`` and fp32 row scales ``[M]`` of ``x [M, K]`` (dense form).

    Column-parallel ranks share ``inv_smooth``, so a rank may quantize its rows, gather the int8
    rows and scales, and call :func:`w4a8_linear_prequantized`: same bytes as :func:`w4a8_linear`.
    """
    _forward_only(x, inv_smooth)
    _check_activation(x, torch.float32)
    kp = padded_width(x.shape[1])
    if inv_smooth.shape != (kp,) or inv_smooth.dtype != torch.float32:
        raise ValueError(f"inv_smooth must be fp32 [{kp}], got {list(inv_smooth.shape)}")
    _check_device(x.device, inv_smooth=inv_smooth)
    return _quantize(_extension(), x, None, None, inv_smooth, x.shape[0], kp)


def w4a8_linear_prequantized(
    q: Tensor, row_scale: Tensor, w: W4A8Weight, *, dtype: torch.dtype
) -> Tensor:
    """The GEMM on rows already quantized with this weight's ``inv_smooth``."""
    _forward_only(row_scale, w.channel_scale)
    if not q.is_cuda or q.dtype != torch.int8 or q.dim() != 2 or q.shape[1] % K_BLOCK:
        raise ValueError("q must be a CUDA int8 [M, Kp] tensor with Kp a multiple of 128")
    if row_scale.shape != (q.shape[0],) or row_scale.dtype != torch.float32:
        raise ValueError(f"row_scale must be fp32 [{q.shape[0]}], got {list(row_scale.shape)}")
    if dtype not in ACT_DTYPES:
        raise ValueError(f"output dtype must be fp16, bf16 or fp32, got {dtype}")
    n, _ = check_weight(w, q.shape[1])
    _check_device(q.device, q=q, row_scale=row_scale, **w._asdict())
    return _gemm(_extension(), q, row_scale, w, n, dtype)


def w4a8_linear(
    x: Tensor, w: W4A8Weight, *, lora: LowRank | None = None, dtype: torch.dtype | None = None
) -> Tensor:
    """Dense W4A8 projection of ``x [M, K]``; ``[M, N]`` in ``dtype`` (default ``x.dtype``)."""
    _forward_only(x, w.inv_smooth, w.channel_scale, *(lora[:2] if lora else ()))
    dtype = x.dtype if dtype is None else dtype
    _check_activation(x, dtype)
    rows, k = x.shape
    n, kp = check_weight(w, k)
    _check_device(x.device, **w._asdict())
    r = 0 if lora is None else _check_lora(lora, (), n, k, x.device)
    ext = _extension()
    q, row_scale = _quantize(ext, x, None, None, w.inv_smooth, rows, kp)
    z = None if lora is None else _lora_down(ext, x, None, None, lora, rows, r)
    return _gemm(ext, q, row_scale, w, n, dtype, z=z, lora=lora)


def grouped_w4a8_linear(
    x: Tensor,
    w: W4A8Weight,
    routes: Tensor | RowPlan,
    *,
    row_index: Tensor | None = None,
    lora: LowRank | None = None,
    dtype: torch.dtype | None = None,
    check_range: bool = True,
) -> Tensor:
    """Grouped W4A8 projection; ``[rows, N]`` in routed-row order.

    ``routes`` is the int32 ``[E + 1]`` expert offsets of the routed rows, or a :func:`plan_rows`
    result when several projections share one routing. With ``row_index`` routed row ``i`` reads
    ``x[row_index[i]]`` (fc1); without it ``x`` already holds one row per route (fc2).
    ``check_range=False`` skips the host syncs that refuse indices outside ``x`` and offsets that
    do not ascend from 0 to ``rows``; the caller then guarantees them.
    """
    _forward_only(x, w.inv_smooth, w.channel_scale, *(lora[:2] if lora else ()))
    dtype = x.dtype if dtype is None else dtype
    _check_activation(x, dtype)
    k = x.shape[1]
    n, kp = check_weight(w, k, grouped=True)
    experts = w.weight.shape[0]
    expert_offsets = routes.offsets if isinstance(routes, RowPlan) else routes
    _check_device(x.device, expert_offsets=expert_offsets, **w._asdict())
    if expert_offsets.dtype != torch.int32 or expert_offsets.shape != (experts + 1,):
        raise ValueError(
            f"expert_offsets must be int32 [{experts + 1}], "
            f"got {expert_offsets.dtype}{list(expert_offsets.shape)}"
        )
    rows = x.shape[0]
    if row_index is not None:
        if row_index.dtype != torch.int32 or row_index.dim() != 1:
            raise ValueError(f"row_index must be int32 [rows], got {row_index.dtype}")
        _check_device(x.device, row_index=row_index)
        rows = row_index.shape[0]
        if check_range and rows:
            lo, hi = torch.stack(row_index.aminmax()).tolist()
            if lo < 0 or hi >= x.shape[0]:
                raise ValueError(f"row_index [{lo}, {hi}] is outside the {x.shape[0]} rows of x")
    r = 0 if lora is None else _check_lora(lora, (experts,), n, k, x.device)
    ext = _extension()
    plan = (
        routes
        if isinstance(routes, RowPlan)
        else plan_rows(expert_offsets, rows, check_range=check_range)
    )
    if plan.expert_of_row.shape != (rows,):
        raise ValueError(f"the plan covers {plan.expert_of_row.shape[0]} rows, not {rows}")
    ids = plan.expert_of_row
    q, row_scale = _quantize(ext, x, row_index, ids, w.inv_smooth, rows, kp)
    z = None if lora is None else _lora_down(ext, x, row_index, ids, lora, rows, r)
    return _gemm(ext, q, row_scale, w, n, dtype, plan=plan, z=z, lora=lora)
