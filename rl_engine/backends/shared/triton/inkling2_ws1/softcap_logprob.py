# SPDX-License-Identifier: Apache-2.0
"""INK-32 / INK-40 selected logprob with the logit softcap fused in.

``cap * tanh(raw / cap)`` is evaluated inside the logprob kernels instead of as
separate eager kernels, so the capped ``[tokens, vocab]`` FP32 tensor is never
materialized or saved for backward. The softcap is written with explicitly
rounded operations that reproduce PyTorch's CUDA arithmetic:

* ``raw / cap`` with a Python scalar runs as ``raw * (1 / cap)`` in PyTorch
  (reciprocal of a CPU scalar), so the kernel multiplies by the FP32
  reciprocal with ``mul_rn``;
* ``tanh`` is libdevice ``tanhf``, the same routine as ``torch.tanh``;
* backward is ``((g * cap) * fma(-y, y, 1)) * (1 / cap)``, the nvcc-contracted
  ``tanh_backward`` between the two scalar multiplies.

The logprob parts (online LSE for INK-32, per-tile ``(max, sumexp)`` for
INK-40, and both backward formulas) are copied from
``triton/logprob/batch_invariant_logp.py`` and
``triton/logprob/vocab_parallel_logp.py`` with the same block sizes, warps
and compiler options, so results equal the unfused path bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KERNEL_ID_LOCAL = "rl_engine.triton.inkling2_ws1.softcap_logp[online-lse,BLOCK_V=1024]"
KERNEL_ID_VOCAB = "rl_engine.triton.inkling2_ws1.softcap_vocab_logp[tile-stats,BLOCK_V=1024]"
_BLOCK_V = 1024
_VOCAB_NUM_WARPS = 4


@triton.jit
def _softcap(raw, cap, inv_cap):
    return libdevice.mul_rn(cap, libdevice.tanh(libdevice.mul_rn(raw, inv_cap)))


@triton.jit
def _softcap_grad(grad, raw, cap, inv_cap):
    y = libdevice.tanh(libdevice.mul_rn(raw, inv_cap))
    return libdevice.mul_rn(
        libdevice.mul_rn(libdevice.mul_rn(grad, cap), libdevice.fma(-y, y, 1.0)), inv_cap
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _softcap_logp_fwd_kernel(
    logits_ptr,
    target_ptr,
    output_ptr,
    lse_ptr,
    num_tokens,
    vocab_size,
    stride_row,
    cap,
    inv_cap,
    ignore_index: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row_id = tl.program_id(0)
    if row_id >= num_tokens:
        return
    target_id = tl.load(target_ptr + row_id)
    is_ignored = target_id == ignore_index
    safe_target = tl.where(is_ignored, 0, target_id)
    m = tl.full((), float("-inf"), dtype=tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    z_target = tl.zeros((), dtype=tl.float32)
    row_base = row_id.to(tl.int64) * stride_row
    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(logits_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        tile = tl.where(mask, _softcap(raw, cap, inv_cap), float("-inf"))
        is_target = (cols == safe_target) & mask
        z_target += tl.sum(tl.where(is_target, tile, 0.0))
        tile_max = tl.max(tile)
        new_m = tl.maximum(m, tile_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(tile - new_m))
        m = new_m
    lse = m + tl.log(s)
    result = z_target - lse
    result = tl.where(is_ignored, 0.0, result)
    tl.store(output_ptr + row_id, result)
    tl.store(lse_ptr + row_id, lse)


@triton.jit(do_not_specialize=["num_tokens"])
def _softcap_logp_bwd_kernel(
    logits_ptr,
    target_ptr,
    lse_ptr,
    grad_out_ptr,
    grad_logits_ptr,
    num_tokens,
    vocab_size,
    stride_row,
    cap,
    inv_cap,
    ignore_index: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    cols = tile_id * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < vocab_size
    target = tl.load(target_ptr + row_id)
    ignored = target == ignore_index
    row_base = row_id.to(tl.int64) * stride_row
    raw = tl.load(logits_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    logits = _softcap(raw, cap, inv_cap)
    lse = tl.load(lse_ptr + row_id)
    grad_out = tl.load(grad_out_ptr + row_id).to(tl.float32)
    soft = tl.exp(logits - lse)
    onehot = tl.where(cols == target, 1.0, 0.0)
    grad = grad_out * (onehot - soft)
    grad = tl.where(ignored, 0.0, grad)
    grad = _softcap_grad(grad, raw, cap, inv_cap)
    tl.store(grad_logits_ptr + row_base + cols, grad, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _softcap_tile_stats_kernel(
    logits_ptr,
    max_ptr,
    sum_ptr,
    rows,
    local_vocab,
    vocab_start,
    real_vocab,
    tile_size,
    local_tiles,
    stride_row,
    cap,
    inv_cap,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col_begin = tile * tile_size
    col_end = tl.minimum(col_begin + tile_size, local_vocab)
    real_end = tl.minimum(col_end, tl.maximum(real_vocab - vocab_start, 0))
    row_base = row.to(tl.int64) * stride_row
    tile_max = tl.full((), float("-inf"), dtype=tl.float32)
    for start in range(col_begin, col_end, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        real = cols < real_end
        raw = tl.load(logits_ptr + row_base + cols, mask=real, other=0.0).to(tl.float32)
        values = tl.where(real, _softcap(raw, cap, inv_cap), float("-inf"))
        tile_max = tl.maximum(tile_max, tl.max(values))
    empty = tile_max == float("-inf")
    max_safe = tl.where(empty, 0.0, tile_max)
    tile_sum = tl.zeros((), dtype=tl.float32)
    for start in range(col_begin, col_end, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        real = cols < real_end
        raw = tl.load(logits_ptr + row_base + cols, mask=real, other=0.0).to(tl.float32)
        values = tl.where(real, _softcap(raw, cap, inv_cap), float("-inf"))
        tile_sum += tl.sum(tl.exp(values - max_safe))
    tile_sum = tl.where(empty, 0.0, tile_sum)
    out = row.to(tl.int64) * local_tiles + tile
    tl.store(max_ptr + out, tile_max)
    tl.store(sum_ptr + out, tile_sum)


@triton.jit(do_not_specialize=["rows"])
def _softcap_vocab_bwd_kernel(
    logits_ptr,
    lse_ptr,
    coef_logp_ptr,
    coef_lse_ptr,
    target_ptr,
    grad_ptr,
    rows,
    local_vocab,
    vocab_start,
    real_vocab,
    stride_row,
    cap,
    inv_cap,
    HAS_LSE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < local_vocab
    real_end = tl.minimum(local_vocab, tl.maximum(real_vocab - vocab_start, 0))
    real = cols < real_end
    row_base = row.to(tl.int64) * stride_row
    lse = tl.load(lse_ptr + row)
    finite = (lse == lse) & (lse != float("inf")) & (lse != float("-inf"))
    lse_safe = tl.where(finite, lse, 0.0)
    g_logp = tl.load(coef_logp_ptr + row)
    hit = tl.load(target_ptr + row)
    # Padding columns enter the unfused path as softcap(0) = 0.
    raw = tl.load(logits_ptr + row_base + cols, mask=mask & real, other=0.0).to(tl.float32)
    values = _softcap(raw, cap, inv_cap)
    p = tl.where(finite, tl.exp(values - lse_safe), 0.0)
    onehot = tl.where(cols == hit, 1.0, 0.0)
    grad = g_logp * (onehot - p)
    if HAS_LSE_GRAD:
        g_lse = tl.load(coef_lse_ptr + row)
        grad = grad + g_lse * p
    grad = tl.where(real, grad, 0.0)
    grad = tl.where(real, _softcap_grad(grad, raw, cap, inv_cap), 0.0)
    tl.store(grad_ptr + row_base + cols, grad.to(grad_ptr.dtype.element_ty), mask=mask)


def _inv(cap: float) -> float:
    # PyTorch forms the FP32 reciprocal of the CPU scalar; float32 rounding happens at launch.
    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(cap, dtype=torch.float32))


def softcap_logp_forward(
    raw: torch.Tensor, targets: torch.Tensor, cap: float, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, vocab = raw.shape
    out = torch.empty(rows, device=raw.device, dtype=torch.float32)
    lse = torch.empty(rows, device=raw.device, dtype=torch.float32)
    if rows:
        _softcap_logp_fwd_kernel[(rows,)](
            raw,
            targets,
            out,
            lse,
            rows,
            vocab,
            raw.stride(0),
            cap,
            _inv(cap),
            ignore_index=ignore_index,
            BLOCK_V=_BLOCK_V,
        )
    return out, lse


def softcap_logp_backward(
    raw: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    cap: float,
    ignore_index: int,
) -> torch.Tensor:
    rows, vocab = raw.shape
    grad = torch.empty_like(raw)
    if rows:
        _softcap_logp_bwd_kernel[(rows, triton.cdiv(vocab, _BLOCK_V))](
            raw,
            targets,
            lse,
            grad_out,
            grad,
            rows,
            vocab,
            raw.stride(0),
            cap,
            _inv(cap),
            ignore_index=ignore_index,
            BLOCK_V=_BLOCK_V,
        )
    return grad


def softcap_tile_stats(
    raw: torch.Tensor, vocab_start: int, real_vocab: int, num_tiles: int, cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, local_vocab = raw.shape
    if local_vocab <= 0 or local_vocab % num_tiles:
        raise ValueError("local_vocab must be divisible by num_tiles")
    tile_max = torch.empty(rows, num_tiles, device=raw.device, dtype=torch.float32)
    tile_sum = torch.empty(rows, num_tiles, device=raw.device, dtype=torch.float32)
    if rows:
        _softcap_tile_stats_kernel[(rows, num_tiles)](
            raw,
            tile_max,
            tile_sum,
            rows,
            local_vocab,
            int(vocab_start),
            int(real_vocab),
            local_vocab // num_tiles,
            num_tiles,
            raw.stride(0),
            cap,
            _inv(cap),
            BLOCK_V=_BLOCK_V,
            num_warps=_VOCAB_NUM_WARPS,
        )
    return tile_max, tile_sum


def softcap_vocab_backward(
    raw: torch.Tensor,
    lse: torch.Tensor,
    coef_logp: torch.Tensor,
    coef_lse: torch.Tensor,
    target_local: torch.Tensor,
    vocab_start: int,
    real_vocab: int,
    has_lse_grad: bool,
    cap: float,
) -> torch.Tensor:
    rows, local_vocab = raw.shape
    grad = torch.empty_like(raw)
    if rows and local_vocab:
        _softcap_vocab_bwd_kernel[(rows, triton.cdiv(local_vocab, _BLOCK_V))](
            raw,
            lse,
            coef_logp,
            coef_lse,
            target_local,
            grad,
            rows,
            local_vocab,
            int(vocab_start),
            int(real_vocab),
            raw.stride(0),
            cap,
            _inv(cap),
            HAS_LSE_GRAD=bool(has_lse_grad),
            BLOCK_V=_BLOCK_V,
            num_warps=_VOCAB_NUM_WARPS,
        )
    return grad


def softcap_reference(raw: torch.Tensor, cap: float) -> torch.Tensor:
    """The eager expression the kernels reproduce."""
    return cap * torch.tanh(raw / cap)


__all__ = [
    "KERNEL_ID_LOCAL",
    "KERNEL_ID_VOCAB",
    "softcap_logp_backward",
    "softcap_logp_forward",
    "softcap_reference",
    "softcap_tile_stats",
    "softcap_vocab_backward",
]
