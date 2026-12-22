# SPDX-License-Identifier: Apache-2.0
"""One-launch gather and scatter of SGLang's conv-state rows for the strict model.

Per visit and conv stream the strict cache reads the request rows of SGLang's
``[slots, taps, C]`` buffer, masks the first forward of a request to zeros, and later
writes the next state back. In eager PyTorch that is ``index_select`` + a zero fill +
``where`` for the read and one ``index_copy_`` for the write: four small kernels, 48
visits x 4 streams per decode step. Here the read is one kernel (copy, or zero for a
masked row) and the write is one kernel.

Both are plain copies: no arithmetic, so the result is bit-identical to the PyTorch
form in every dtype, and nothing reads the host, so they are CUDA-graph capturable.
CPU tensors, other dtypes and a ``value`` whose dtype differs from the buffer take the
PyTorch path (the cast then stays PyTorch's).
"""

import torch

try:  # Triton is part of the runtime image; CPU tests do not need it
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]

_BLOCK = 1024


if triton is not None:

    @triton.jit
    def _gather_kernel(
        buf_ptr,
        rows_ptr,
        keep_ptr,
        out_ptr,
        stride_s,
        stride_t,
        stride_c,
        TC,
        C,
        HAS_KEEP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        s = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        inside = offs < TC
        live = inside
        if HAS_KEEP:
            live = inside & (tl.load(keep_ptr + s) != 0)
        row = tl.load(rows_ptr + s)  # int64 slot
        src = buf_ptr + row * stride_s + (offs // C) * stride_t + (offs % C) * stride_c
        val = tl.load(src, mask=live, other=0)
        tl.store(out_ptr + s.to(tl.int64) * TC + offs, val, mask=inside)

    @triton.jit
    def _scatter_kernel(
        buf_ptr,
        rows_ptr,
        value_ptr,
        stride_s,
        stride_t,
        stride_c,
        TC,
        C,
        BLOCK: tl.constexpr,
    ):
        s = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        inside = offs < TC
        row = tl.load(rows_ptr + s)
        val = tl.load(value_ptr + s.to(tl.int64) * TC + offs, mask=inside)
        dst = buf_ptr + row * stride_s + (offs // C) * stride_t + (offs % C) * stride_c
        tl.store(dst, val, mask=inside)


def _fast(buf: torch.Tensor, rows: torch.Tensor) -> bool:
    return (
        triton is not None
        and buf.is_cuda
        and rows.is_cuda
        and rows.dtype == torch.int64
        and buf.dim() == 3
    )


def gather_conv_rows(
    buf: torch.Tensor, rows: torch.Tensor, keep: torch.Tensor | None
) -> torch.Tensor:
    """``buf[rows]`` as ``[S, taps, C]``, with zeros where ``keep`` (``[S]`` int32) is 0."""
    if not _fast(buf, rows) or (keep is not None and not keep.is_cuda):
        out = buf.index_select(0, rows)
        if keep is None:
            return out
        return torch.where(
            keep.view(-1, 1, 1) != 0,
            out,
            torch.zeros((), dtype=out.dtype, device=out.device),
        )
    s, (_, taps, c) = rows.numel(), buf.shape
    out = torch.empty((s, taps, c), dtype=buf.dtype, device=buf.device)
    if s == 0:
        return out
    tc = taps * c
    grid = (s, triton.cdiv(tc, _BLOCK))
    _gather_kernel[grid](
        buf,
        rows,
        keep if keep is not None else rows,  # unused without HAS_KEEP
        out,
        buf.stride(0),
        buf.stride(1),
        buf.stride(2),
        tc,
        c,
        HAS_KEEP=keep is not None,
        BLOCK=_BLOCK,
    )
    return out


def scatter_conv_rows(buf: torch.Tensor, rows: torch.Tensor, value: torch.Tensor) -> None:
    """``buf[rows] = value`` (``value`` viewed as ``[S, taps, C]``)."""
    value = value.view(-1, *buf.shape[1:])
    if not _fast(buf, rows) or value.dtype != buf.dtype or not value.is_cuda:
        buf.index_copy_(0, rows, value.to(buf.dtype))
        return
    s, (_, taps, c) = rows.numel(), buf.shape
    if s == 0:
        return
    value = value.contiguous()
    tc = taps * c
    grid = (s, triton.cdiv(tc, _BLOCK))
    _scatter_kernel[grid](
        buf,
        rows,
        value,
        buf.stride(0),
        buf.stride(1),
        buf.stride(2),
        tc,
        c,
        BLOCK=_BLOCK,
    )
