# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One-pass content checksum of a layer's frozen base tensors (plan 0.1 item 27 guard).

The values are exactly those of the reference definition (``weight_sums_reference``): per tensor,
the int64 sum of its int16 view and the int64 sum of its int32 view (an odd element count repeats
the int16 sum). Integer sums are exact and order independent, so the result does not depend on the
schedule. The reference costs four full passes per tensor (``sum(dtype=int64)`` first materializes
an int64 copy of each view: 156 ms of a 241 ms L16 fwd+bwd at 383 tokens); this kernel reads each
tensor once: every int32 word ``w`` adds ``w`` to the int32-view sum and its two sign-extended int16
halves to the int16-view sum, all tensors of the layer in one launch.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["weight_sums", "weight_sums_reference"]

_BLOCK = 4096
_PROGRAMS = 264  # per tensor: 2 per H100 SM; small tensors exit after their only block
_kernel = None
_PTR_CACHE: dict[tuple[int, ...], tuple[Tensor, Tensor]] = {}
_PTR_CACHE_MAX = 1024


def weight_sums_reference(named: list[tuple[str, Tensor]]) -> Tensor:
    """The definition (and the path for CPU, odd-sized or unaligned tensors)."""
    parts = []
    for _, t in named:
        flat = t.detach().reshape(-1)
        parts.append(flat.view(torch.int16).sum(dtype=torch.int64))
        parts.append(flat.view(torch.int32).sum(dtype=torch.int64) if flat.numel() % 2 == 0 else parts[-1])
    return torch.stack(parts)


def _build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _sums(ptrs, words, out, BLOCK: tl.constexpr, PROGRAMS: tl.constexpr):
        pid = tl.program_id(0)
        t = tl.program_id(1)
        base = tl.load(ptrs + t).to(tl.pointer_type(tl.int32))
        n = tl.load(words + t)
        offs = tl.arange(0, BLOCK).to(tl.int64)
        s16 = tl.zeros([BLOCK], dtype=tl.int64)
        s32 = tl.zeros([BLOCK], dtype=tl.int64)
        start = pid.to(tl.int64) * BLOCK
        step = PROGRAMS * BLOCK
        for lo in range(start, n, step):
            idx = lo + offs
            w = tl.load(base + idx, mask=idx < n, other=0)
            low = (w << 16) >> 16  # arithmetic shifts: the sign-extended low int16 half
            high = w >> 16  # the sign-extended high int16 half
            s16 += low.to(tl.int64) + high.to(tl.int64)
            s32 += w.to(tl.int64)
        tl.atomic_add(out + 2 * t, tl.sum(s16, axis=0))
        tl.atomic_add(out + 2 * t + 1, tl.sum(s32, axis=0))

    return _sums


def _eligible(tensors: list[Tensor]) -> bool:
    if not tensors:
        return False
    dev = tensors[0].device
    return all(
        t.is_cuda and t.device == dev and t.is_contiguous() and t.element_size() == 2
        and t.numel() % 2 == 0 and t.numel() > 0 and t.data_ptr() % 4 == 0
        for t in tensors
    )


def _tables(tensors: list[Tensor]) -> tuple[Tensor, Tensor]:
    key = tuple(t.data_ptr() for t in tensors) + tuple(t.numel() for t in tensors)
    hit = _PTR_CACHE.get(key)
    if hit is not None and hit[0].device == tensors[0].device:
        return hit
    dev = tensors[0].device
    ptrs = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=dev)
    words = torch.tensor([t.numel() // 2 for t in tensors], dtype=torch.int64, device=dev)
    if len(_PTR_CACHE) >= _PTR_CACHE_MAX:
        _PTR_CACHE.clear()
    _PTR_CACHE[key] = (ptrs, words)
    return ptrs, words


def weight_sums(named: list[tuple[str, Tensor]]) -> Tensor:
    """``[2 * len(named)]`` int64 on the tensors' device: (int16-view sum, int32-view sum) per tensor,
    bit-equal to :func:`weight_sums_reference`. No host sync."""
    global _kernel
    tensors = [t.detach() for _, t in named]
    if not _eligible(tensors):
        return weight_sums_reference(named)
    if _kernel is None:
        _kernel = _build_kernel()
    ptrs, words = _tables(tensors)
    out = torch.zeros(2 * len(tensors), dtype=torch.int64, device=tensors[0].device)
    with torch.cuda.device(tensors[0].device):
        _kernel[(_PROGRAMS, len(tensors))](ptrs, words, out, BLOCK=_BLOCK, PROGRAMS=_PROGRAMS)
    return out
