# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stochastic FP32 to BF16 rounding, Triton path.

The kernel picks between the two BF16 values that bracket the FP32 input with
probability proportional to their distance. This is exact stochastic rounding,
including exact representable values and the asymmetric spacing at powers of
two. It only decides which BF16 value stores an FP32 master update; no forward
or backward numerical contract changes.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


_BLOCK = 1024

if _TRITON_AVAILABLE:

    @triton.jit
    def _stochastic_round_bf16_kernel(
        src_ptr,
        dst_ptr,
        n_elements,
        seed,
        offset,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements

        w = tl.load(src_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        bits = w.to(tl.uint32, bitcast=True)
        sign = (bits >> 31) << 31
        magnitude_bits = bits & 0x7FFFFFFF
        finite = magnitude_bits < 0x7F800000

        # BF16 is the top 16 bits of FP32. Clearing the low 16 mantissa bits
        # gives the lower bracket; the next 16-bit step gives the upper one.
        lower_bits = (magnitude_bits >> 16) << 16
        upper_bits = tl.minimum(lower_bits + 0x00010000, 0x7F7F0000)
        magnitude_fraction = (magnitude_bits & 0xFFFF).to(tl.float32) / 65536.0

        # The fallback path consumes one uniform in signed order (upper value
        # first). For a negative input the upper signed neighbour is the lower
        # magnitude, so invert the probability and swap the candidates.
        fraction = tl.where(sign != 0, 1.0 - magnitude_fraction, magnitude_fraction)
        random = tl.rand(seed, idx + offset)
        choose_upper = random < fraction
        chosen_bits = tl.where(
            sign != 0,
            tl.where(choose_upper, lower_bits, upper_bits),
            tl.where(choose_upper, upper_bits, lower_bits),
        )
        rounded_bits = tl.where(finite, chosen_bits | sign, bits)
        rounded = rounded_bits.to(tl.float32, bitcast=True)

        tl.store(dst_ptr + idx, rounded.to(dst_ptr.dtype.element_ty), mask=mask)


def triton_stochastic_round_reason(
    dst: torch.Tensor, src: torch.Tensor, offset: int = 0
) -> tuple[bool, str]:
    """Whether the BF16 Triton kernel can write ``dst``; the reason when it cannot."""

    if dst.numel() == 0:
        return True, ""
    if not _TRITON_AVAILABLE:
        return False, "triton is not installed"
    if dst.dtype != torch.bfloat16:
        return False, f"destination dtype {dst.dtype} is not bfloat16"
    if dst.device.type != "cuda" or src.device != dst.device:
        return False, f"device pair ({dst.device}, {src.device}) is not a matching CUDA device"
    if dst.shape != src.shape:
        return False, f"shape mismatch {tuple(dst.shape)} vs {tuple(src.shape)}"
    if not dst.is_contiguous() or not src.is_contiguous():
        return False, "destination or source is not contiguous"
    n_elements = int(dst.numel())
    int_offset = int(offset)
    if int_offset < 0 or int_offset >= 0x80000000:
        return False, f"offset {int_offset} is outside the supported 31-bit range"
    # Kernel indices are (pid * BLOCK + arange(BLOCK)) + offset in int32; keep the
    # whole last block below 2**31 so its mask cannot wrap to a negative index.
    if n_elements > 0x7FFFFFFF - _BLOCK - int_offset:
        return False, "element count exceeds the int32 kernel index range"
    return True, ""


def triton_stochastic_round_(
    dst: torch.Tensor, src: torch.Tensor, seed: int, offset: int = 0
) -> bool:
    """Round BF16 ``src`` into ``dst`` in place. Returns False when Triton cannot run."""

    if dst.numel() == 0:
        return True
    ok, _ = triton_stochastic_round_reason(dst, src, offset)
    if not ok:
        return False
    n_elements = int(dst.numel())
    int32_offset = int(offset)
    int32_seed = int(seed) & 0x7FFFFFFF
    grid = (triton.cdiv(n_elements, _BLOCK),)
    _stochastic_round_bf16_kernel[grid](
        src.view(-1),
        dst.view(-1),
        n_elements,
        int32_seed,
        int32_offset,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    return True
