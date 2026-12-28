# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Product of tokens with one of a few modulation rows, and its gradients.

``rows`` is ``[B, H]`` without a mask, or ``[B + 1, H]`` with one: tokens with True
read the row of their sample, tokens with False the last row.

The gradient of a row is an FP32 sum over its tokens with one rounding at the end.
The order is fixed and part of the result: ``INNER_TREE`` over chunks of
``CHUNK`` = 64 tokens from token 0, padded with +0; a left fold over the chunks; for
the last row a left fold over the samples. :func:`row_sums_reference` is the same
order in PyTorch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_engine.reference.reduction import ordered as reference

try:
    import triton
    import triton.language as tl

    from rl_engine.backends.shared.triton.reduction import ordered

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

CHUNK = 64  # changes the bits of the row gradients
BLOCK_H = 64  # does not change bits
_OPTIONS = {"num_warps": 4, "enable_fp_fusion": False}

if HAS_TRITON:

    @triton.jit
    def _forward_kernel(
        x_ptr,
        y_ptr,
        rows_ptr,
        mask_ptr,
        out_ptr,
        S,
        H,
        last,
        r_b,
        RESIDUAL: tl.constexpr,
        MASKED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        s = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
        h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        b = tl.program_id(2).to(tl.int64)
        s_in, h_in = s < S, h < H
        inside = s_in[:, None] & h_in[None, :]
        at = (b * S + s[:, None]) * H + h[None, :]
        y = tl.load(y_ptr + at, mask=inside, other=0.0)
        row = tl.load(rows_ptr + b * r_b + h, mask=h_in, other=0.0)[None, :]
        if MASKED:
            keep = tl.load(mask_ptr + s, mask=s_in, other=0) != 0
            zero = tl.load(rows_ptr + (b * 0 + last) * r_b + h, mask=h_in, other=0.0)[None, :]
            row = tl.where(keep[:, None], row, zero)
        out = (y.to(tl.float32) * row.to(tl.float32)).to(tl.bfloat16)
        if RESIDUAL:
            x = tl.load(x_ptr + at, mask=inside, other=0.0)
            out = (x.to(tl.float32) + out.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + at, out, mask=inside)

    @triton.jit
    def _backward_kernel(
        g_ptr,
        y_ptr,
        rows_ptr,
        mask_ptr,
        out_ptr,
        part_ptr,
        S,
        H,
        B,
        r_b,
        GRAD_Y: tl.constexpr,
        SUMS: tl.constexpr,
        MASKED: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        chunk = tl.program_id(0)
        s = chunk * CHUNK + tl.arange(0, CHUNK)
        h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        b = tl.program_id(2).to(tl.int64)
        s_in, h_in = s < S, h < H
        inside = s_in[:, None] & h_in[None, :]
        at = (b * S + s[:, None]) * H + h[None, :]
        g = tl.load(g_ptr + at, mask=inside, other=0.0).to(tl.float32)
        if MASKED:
            keep = (tl.load(mask_ptr + s, mask=s_in, other=0) != 0)[:, None]
        if GRAD_Y:
            row = tl.load(rows_ptr + b * r_b + h, mask=h_in, other=0.0)[None, :]
            if MASKED:
                zero = tl.load(rows_ptr + (b * 0 + B) * r_b + h, mask=h_in, other=0.0)[None, :]
                row = tl.where(keep, row, zero)
            out = (g * row.to(tl.float32)).to(tl.bfloat16)
            tl.store(out_ptr + at, out, mask=inside)
        if SUMS:
            y = tl.load(y_ptr + at, mask=inside, other=0.0).to(tl.float32)
            product = g * y
            part = part_ptr + (chunk.to(tl.int64) * B + b) * H + h
            if MASKED:
                real = ordered.sum(tl.where(keep, product, 0.0), 0)
                rest = ordered.sum(tl.where(keep, 0.0, product), 0)
                chunks = tl.num_programs(0).to(tl.int64)
                tl.store(part, real, mask=h_in)
                tl.store(part + chunks * B * H, rest, mask=h_in)
            else:
                tl.store(part, ordered.sum(product, 0), mask=h_in)

    @triton.jit
    def _fold_kernel(
        part_ptr,
        sums_ptr,
        chunks,
        B,
        H,
        BLOCK_H: tl.constexpr,
    ):
        """Row r < B: its chunks. Row B: the chunks of each sample, then the samples."""
        r = tl.program_id(0)
        h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        h_in = h < H
        last = r == B
        first = tl.where(last, 0, r)
        base = part_ptr + h + tl.where(last, chunks * B, 0).to(tl.int64) * H
        total = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for b in range(first, tl.where(last, B, r + 1)):
            acc = tl.load(base + b.to(tl.int64) * H, mask=h_in, other=0.0)
            for c in range(1, chunks):
                acc += tl.load(base + (c.to(tl.int64) * B + b) * H, mask=h_in, other=0.0)
            total = tl.where(b == first, acc, total + acc)
        tl.store(sums_ptr + r.to(tl.int64) * H + h, total.to(tl.bfloat16), mask=h_in)


def row_sums_reference(
    grad: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    """The row gradients in the order of the module docstring, FP32 before the rounding."""
    real, zero = [], None
    pad = -y.shape[1] % CHUNK

    def fold(terms):
        parts = reference.sum(F.pad(terms, (0, 0, 0, pad)).unflatten(0, (-1, CHUNK)), 1)
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    for sample_grad, sample_y in zip(grad, y):
        product = sample_grad.float() * sample_y.float()
        if mask is None:
            real.append(fold(product))
            continue
        keep = mask.unsqueeze(1)
        real.append(fold(torch.where(keep, product, 0.0)))
        rest = fold(torch.where(keep, 0.0, product))
        zero = rest if zero is None else zero + rest
    return torch.stack(real if zero is None else [*real, zero])


def _launch(kernel, grid, device, *args, **constants):
    """Triton launches on the current device; switching to it costs time, so only if needed."""
    if torch.cuda.current_device() == device.index:
        kernel[grid](*args, **constants, **_OPTIONS)
    else:
        with torch.cuda.device(device):
            kernel[grid](*args, **constants, **_OPTIONS)


def _mask_bytes(mask):
    return mask.contiguous().view(torch.uint8)


def forward(x, y, rows, mask):
    """``y * rows[token]``, plus ``x`` if given; each operation rounds to BF16."""
    B, S, H = y.shape
    y, rows = y.contiguous(), _packed_rows(rows)
    out = torch.empty((B, S, H), dtype=y.dtype, device=y.device)
    _launch(
        _forward_kernel,
        (-(-S // CHUNK), -(-H // BLOCK_H), B),
        y.device,
        y if x is None else x.contiguous(),
        y,
        rows,
        y if mask is None else _mask_bytes(mask),
        out,
        S,
        H,
        B,
        rows.stride(0),
        RESIDUAL=x is not None,
        MASKED=mask is not None,
        BLOCK_S=CHUNK,
        BLOCK_H=BLOCK_H,
    )
    return out


def _packed_rows(rows):
    """Rows of one block are a slice of a wider tensor, so only their width is packed."""
    return rows if rows.stride(1) == 1 else rows.contiguous()


def backward(grad, y, rows, mask, *, grad_y: bool, sums: bool):
    """Return ``(grad * rows[token], row gradients)``; None for one that is not asked for."""
    B, S, H = grad.shape
    grad, rows = grad.contiguous(), _packed_rows(rows)
    device, masked, chunks = grad.device, mask is not None, -(-S // CHUNK)
    out = torch.empty((B, S, H), dtype=grad.dtype, device=device) if grad_y else None
    parts = result = None
    if sums:
        parts = torch.empty((1 + masked, chunks, B, H), dtype=torch.float32, device=device)
        result = torch.empty((B + masked, H), dtype=rows.dtype, device=device)
    _launch(
        _backward_kernel,
        (chunks, -(-H // BLOCK_H), B),
        device,
        grad,
        y.contiguous() if sums else grad,
        rows,
        _mask_bytes(mask) if masked else grad,
        out if grad_y else grad,
        parts if sums else grad,
        S,
        H,
        B,
        rows.stride(0),
        GRAD_Y=grad_y,
        SUMS=sums,
        MASKED=masked,
        CHUNK=CHUNK,
        BLOCK_H=BLOCK_H,
    )
    if sums:
        grid = (B + masked, -(-H // 128))
        _launch(_fold_kernel, grid, device, parts, result, chunks, B, H, BLOCK_H=128)
    return out, result


__all__ = ["BLOCK_H", "CHUNK", "HAS_TRITON", "backward", "forward", "row_sums_reference"]
