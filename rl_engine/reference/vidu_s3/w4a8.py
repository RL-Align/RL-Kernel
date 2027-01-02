# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden W4A8 linear of the released Vidu S3 Pro backbones (RFC #1015 row 21).

Eager PyTorch definition of the arithmetic, dense and grouped. It runs on CPU or GPU with the same
bytes: every step is an IEEE fp32 elementwise operation or an exact integer.

Stored tensors (``Kp`` is ``K`` rounded up to 128; the grouped form adds a leading expert axis)

=============  =======  ==============  ===========================================================
``weight``     uint8    ``[N, Kp/2]``   sign-magnitude nibbles (bit 3 sign, bits 0-2 magnitude);
                                        byte ``j`` of a 64-byte group holds column ``j`` of the K128
                                        block in its low nibble, column ``j + 64`` in its high one
``group_scale``  uint8  ``[N, Kp/16]``  integer multiplier of 16 consecutive columns
``channel_scale``  fp32  ``[N]``        output channel scale
``inv_smooth``  fp32    ``[Kp]``        inverse SmoothQuant factor of each input channel
=============  =======  ==============  ===========================================================

Arithmetic of one row ``x [K]`` (fp16, bf16 or fp32)

1. ``v = fp32(x) * inv_smooth[:K]``
2. ``s = max(max|v|, 1e-8) * fp32(1/127)``, one scale per row
3. ``q = clamp(rint(v / s), -127, 127)`` as int8 (IEEE division, round half to even), 0 for the
   padded columns, so stored padding bytes never matter
4. ``w = int8(+-magnitude * group_scale)``: the product is reduced modulo 2^8, as in the release
5. ``acc = sum_k q[k] * w[n, k]`` over all of ``Kp`` in int32, exact, hence independent of order
6. ``y = (fp32(acc) * s) * channel_scale[n]``, then one rounding to the output dtype

Step 5 is exact while ``127 * 128 * Kp < 2^31``; larger ``Kp`` is refused. Inputs must be finite:
a NaN gives NaN here, while the kernel and the release turn it into a finite value.

LoRA on the quantized base
--------------------------
The released engine has no LoRA path, so there is no released order to match for this part. The
order fixed here is the unmerged one of the BF16 base (row 29), with step 6 stopped before its
rounding: ``y = round(base32 + scale * low32)``, where ``base32`` is step 6 in fp32 and ``low32``
is ``(x A^T) B^T`` on the **raw** activation (not smoothed, not quantized). The adapter is never
folded into the 4-bit weight. :func:`low_rank` gives ``low32`` in a fixed fp32 order.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

K_BLOCK = 128  # storage block, also the TP padding unit
G_BLOCK = 16  # columns that share one integer scale
MAX_PADDED_K = (2**31 - 1) // (127 * 128) // K_BLOCK * K_BLOCK
LANES = 64  # lanes of the fixed-order low-rank sum
ACT_FLOOR = 1.0e-8
ACT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class W4A8Weight(NamedTuple):
    """One released W4A8 matrix, or ``E`` of them with a leading expert axis on every field."""

    weight: Tensor
    group_scale: Tensor
    channel_scale: Tensor
    inv_smooth: Tensor


class LowRank(NamedTuple):
    """Unmerged adapter: ``a [(E,) r, K]``, ``b [(E,) N, r]``, bf16, and an fp32 ``scale``."""

    a: Tensor
    b: Tensor
    scale: float


def padded_width(width: int) -> int:
    """``width`` rounded up to the K128 storage block."""
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    return -(-width // K_BLOCK) * K_BLOCK


def tp_local_width(width: int, tp_size: int) -> int:
    """FFN columns of one TP rank: ``width`` padded to ``tp_size * 128``, then split evenly."""
    if width <= 0 or tp_size <= 0:
        raise ValueError(f"width and tp_size must be positive, got {width} and {tp_size}")
    return -(-width // (tp_size * K_BLOCK)) * K_BLOCK


def check_weight(w: W4A8Weight, in_features: int, *, grouped: bool = False) -> tuple[int, int]:
    """``(N, Kp)`` of a well formed weight for ``in_features`` columns; anything else raises."""
    kp = padded_width(in_features)
    if kp > MAX_PADDED_K:
        raise ValueError(f"K = {kp} can overflow the int32 accumulator (limit {MAX_PADDED_K})")
    lead = 3 if grouped else 2
    if w.weight.dim() != lead or min(w.weight.shape) < 1:
        raise ValueError(f"W4A8 weight must be {lead}-D and nonempty, got {tuple(w.weight.shape)}")
    *experts, n, _ = w.weight.shape
    want = {
        "weight": ((*experts, n, kp // 2), torch.uint8),
        "group_scale": ((*experts, n, kp // G_BLOCK), torch.uint8),
        "channel_scale": ((*experts, n), torch.float32),
        "inv_smooth": ((*experts, kp), torch.float32),
    }
    for name, (shape, dtype) in want.items():
        t = getattr(w, name)
        if tuple(t.shape) != shape or t.dtype != dtype:
            raise ValueError(
                f"W4A8 {name} must be {dtype}{list(shape)} for K = {in_features}, "
                f"got {t.dtype}{list(t.shape)}"
            )
        if t.device != w.weight.device:
            raise ValueError(f"W4A8 {name} is on {t.device}, weight is on {w.weight.device}")
    return n, kp


def pack_nibbles(nibbles: Tensor) -> Tensor:
    """``[..., Kp]`` sign-magnitude codes (0..15) -> planar K128 bytes ``[..., Kp / 2]``."""
    if nibbles.shape[-1] % K_BLOCK:
        raise ValueError(f"the last dimension must be a multiple of {K_BLOCK}")
    blocks = nibbles.to(torch.uint8).unflatten(-1, (-1, 2, K_BLOCK // 2))
    return (blocks[..., 0, :] | (blocks[..., 1, :] << 4)).flatten(-2)


def unpack_nibbles(weight: Tensor) -> Tensor:
    """Inverse of :func:`pack_nibbles`."""
    halves = weight.unflatten(-1, (-1, K_BLOCK // 2))
    return torch.stack((halves & 15, halves >> 4), dim=-2).flatten(-3)


def effective_weight(w: W4A8Weight, *, wrap: bool = True) -> Tensor:
    """Step 4 as int8, or the product before the reduction as int16 (``wrap=False``)."""
    codes = unpack_nibbles(w.weight).to(torch.int16)
    scale = w.group_scale.to(torch.int16).repeat_interleave(G_BLOCK, dim=-1)
    value = (codes & 7) * scale
    value = torch.where((codes & 8) != 0, -value, value)
    return value.to(torch.int8) if wrap else value


def dequantized_weight(w: W4A8Weight) -> Tensor:
    """The fp32 matrix ``[..., N, Kp]`` the stored tensors stand for, smoothing undone."""
    scaled = effective_weight(w).float() * w.channel_scale[..., None]
    return scaled * w.inv_smooth[..., None, :]


def quantize_rows(x: Tensor, inv_smooth: Tensor) -> tuple[Tensor, Tensor]:
    """Steps 1-3: int8 ``[M, Kp]`` and fp32 ``[M]``; ``inv_smooth`` is ``[Kp]`` or ``[M, Kp]``."""
    k, kp = x.shape[-1], inv_smooth.shape[-1]
    v = x.float() * inv_smooth[..., :k]
    amax = v.abs().amax(dim=-1) if len(v) else v.new_empty(0)
    floor = torch.tensor(ACT_FLOOR, dtype=torch.float32, device=x.device)
    step = torch.tensor(1.0 / 127.0, dtype=torch.float32, device=x.device)
    s = torch.maximum(amax, floor) * step
    q = x.new_zeros((len(x), kp), dtype=torch.int8)
    q[:, :k] = (v / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, s


def int_matmul(q: Tensor, w: Tensor) -> Tensor:
    """Exact ``q [M, Kp] @ w [N, Kp]^T`` in int32 (fp64 holds every partial sum exactly)."""
    return (q.double() @ w.double().t()).to(torch.int32)


def dequantize(acc: Tensor, row_scale: Tensor, channel_scale: Tensor, dtype: torch.dtype) -> Tensor:
    """Step 6."""
    return ((acc.float() * row_scale[:, None]) * channel_scale).to(dtype)


def _check_x(x: Tensor, w: W4A8Weight) -> None:
    if x.dim() != 2 or x.dtype not in ACT_DTYPES:
        raise ValueError(f"x must be fp16, bf16 or fp32 [M, K], got {x.dtype}{list(x.shape)}")
    if x.device != w.weight.device:
        raise ValueError(f"x is on {x.device}, weight is on {w.weight.device}")


def w4a8_linear(
    x: Tensor, w: W4A8Weight, *, lora: LowRank | None = None, dtype: torch.dtype | None = None
) -> Tensor:
    """``x [M, K]`` through one matrix; ``[M, N]`` in ``dtype`` (default: the dtype of ``x``)."""
    _check_x(x, w)
    check_weight(w, x.shape[1])
    dtype = x.dtype if dtype is None else dtype
    q, s = quantize_rows(x, w.inv_smooth)
    acc = int_matmul(q, effective_weight(w))
    if lora is None:
        return dequantize(acc, s, w.channel_scale, dtype)
    base = dequantize(acc, s, w.channel_scale, torch.float32)
    return add_low_rank(base, low_rank(x, lora), lora.scale, dtype)


def grouped_w4a8_linear(
    x: Tensor,
    w: W4A8Weight,
    expert_ids: Tensor,
    *,
    row_index: Tensor | None = None,
    lora: LowRank | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Row ``i`` is ``x[row_index[i]]`` (default ``x[i]``) through expert ``expert_ids[i]``."""
    _check_x(x, w)
    n, _ = check_weight(w, x.shape[1], grouped=True)
    dtype = x.dtype if dtype is None else dtype
    rows = x if row_index is None else x[row_index.long()]
    if expert_ids.shape != (len(rows),):
        raise ValueError(f"expert_ids must be [{len(rows)}], got {tuple(expert_ids.shape)}")
    out = x.new_empty((len(rows), n), dtype=dtype)
    for e in expert_ids.unique().tolist():
        at = (expert_ids == e).nonzero().flatten()
        one = LowRank(lora.a[e], lora.b[e], lora.scale) if lora is not None else None
        out[at] = w4a8_linear(rows[at], W4A8Weight(*(t[e] for t in w)), lora=one, dtype=dtype)
    return out


def low_rank(x: Tensor, lora: LowRank) -> Tensor:
    """``(x A^T) B^T`` in fp32, in one fixed order (no scale applied).

    ``z``: 64 lanes, lane ``l`` adds ``x[k] * a[k]`` for ``k = l, l + 64, ...`` in ascending order,
    then the lanes are folded pairwise (neighbours first). ``z`` stays fp32. The output adds
    ``z[r] * b[r]`` in ascending ``r``, product and sum rounded separately.
    """
    k = x.shape[1]
    r = lora.a.shape[0]
    if lora.a.shape != (r, k) or lora.b.dim() != 2 or lora.b.shape[1] != r:
        raise ValueError(
            f"LoRA must be A [r, {k}] and B [N, r], got {list(lora.a.shape)} {list(lora.b.shape)}"
        )
    x32, a32, b32 = x.float(), lora.a.float(), lora.b.float()
    lanes = x32.new_zeros((len(x), r, LANES))
    for k0 in range(0, k, LANES):
        part = x32[:, None, k0 : k0 + LANES] * a32[None, :, k0 : k0 + LANES]
        lanes[..., : part.shape[-1]] += part
    while lanes.shape[-1] > 1:
        lanes = lanes[..., 0::2] + lanes[..., 1::2]
    z = lanes[..., 0]
    out = x32.new_zeros((len(x), lora.b.shape[0]))
    for i in range(r):
        out += z[:, i : i + 1] * b32[None, :, i]
    return out


def add_low_rank(base: Tensor, low: Tensor, scale: float, dtype: torch.dtype) -> Tensor:
    """``round(base32 + fp32(scale * low32))``: one rounding to ``dtype``."""
    if base.dtype != torch.float32 or low.dtype != torch.float32:
        raise ValueError("base and low-rank terms must be fp32 before their sum")
    return (base + low * torch.tensor(scale, dtype=torch.float32, device=low.device)).to(dtype)
