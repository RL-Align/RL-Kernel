# SPDX-License-Identifier: Apache-2.0
"""Qwen4 KV precision controls with a fixed sparse attention selection."""

import math
from collections.abc import Callable

import torch
from torch import Tensor

GROUP_SIZE = 16
SCALE_MIN = 2.0**-9
SCALE_MAX = 448.0
E4M3_NAN_BYTE = 0x7F


@torch.no_grad()
def nvfp4_quantize(value: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize [..., D] to packed E2M1 bytes and per-16 E4M3FN scales (vLLM Qwen4 layout)."""
    if value.ndim < 1 or value.shape[-1] == 0 or value.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"last dimension must be a positive multiple of {GROUP_SIZE}")
    if value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"unsupported input dtype {value.dtype}")
    lead_shape = value.shape[:-1]
    dim = value.shape[-1]
    x_f32 = value.float().reshape(*lead_shape, dim // GROUP_SIZE, GROUP_SIZE)
    abs_x = x_f32.abs()
    amax = abs_x.masked_fill(torch.isnan(abs_x), float("inf")).amax(dim=-1)

    clamped_fp8 = (amax * (1.0 / 6.0)).clamp(SCALE_MIN, SCALE_MAX).to(torch.float8_e4m3fn)
    scale_bytes = clamped_fp8.view(torch.uint8).masked_fill(~torch.isfinite(amax), E4M3_NAN_BYTE)
    scales = scale_bytes.view(torch.float8_e4m3fn).contiguous()

    # vLLM _store_qat_row uses 448 for non-finite groups but writes 0x7F for decode.
    # Comparing against the stored NaN would clear every E2M1 magnitude nibble.
    s = clamped_fp8.float().unsqueeze(-1)
    code = (
        (abs_x > 0.25 * s).to(torch.int32)
        + (abs_x >= 0.75 * s).to(torch.int32)
        + (abs_x > 1.25 * s).to(torch.int32)
        + (abs_x >= 1.75 * s).to(torch.int32)
        + (abs_x > 2.5 * s).to(torch.int32)
        + (abs_x >= 3.5 * s).to(torch.int32)
        + (abs_x > 5.0 * s).to(torch.int32)
    )
    sign = (x_f32.contiguous().view(torch.int32) >> 31) & 1
    nibbles = (code | (sign << 3)).reshape(*lead_shape, dim // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales


def _check_packed_layout(codes: Tensor, scales: Tensor) -> None:
    if codes.dtype != torch.uint8:
        raise ValueError("codes must be uint8")
    if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("scales must be float8_e4m3fn or uint8")
    if codes.ndim < 1 or scales.ndim != codes.ndim or codes.shape[:-1] != scales.shape[:-1]:
        raise ValueError("codes and scales leading shapes must match")
    if codes.shape[-1] == 0 or codes.shape[-1] != scales.shape[-1] * (GROUP_SIZE // 2):
        raise ValueError("codes last dimension must equal 8 * scales.shape[-1]")


@torch.no_grad()
def nvfp4_dequantize(
    codes: Tensor,
    scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize packed E2M1 bytes [..., D // 2] and E4M3FN scales [..., D // 16]."""
    _check_packed_layout(codes, scales)
    scales_fp8 = (
        scales.contiguous().view(torch.float8_e4m3fn) if scales.dtype == torch.uint8 else scales
    )
    lo = (codes & 0x0F).to(torch.int32)
    hi = (codes >> 4).to(torch.int32)
    nibbles = torch.stack((lo, hi), dim=-1).flatten(-2)
    exp = (nibbles >> 1) & 3
    mant = nibbles & 1
    twice_mag = torch.where(exp == 0, mant, (2 + mant) << (exp - 1).clamp_min(0))
    mag = twice_mag.to(torch.float32) * 0.5
    signed = torch.where((nibbles & 8) != 0, -mag, mag)
    s = scales_fp8.float().repeat_interleave(GROUP_SIZE, dim=-1)
    return (signed * s).to(out_dtype).contiguous()


def nvfp4_roundtrip(value: Tensor) -> Tensor:
    """Reference NVFP4 KV cache round-trip preserving input dtype."""
    codes, scales = nvfp4_quantize(value)
    return nvfp4_dequantize(codes, scales, out_dtype=value.dtype)


def fp8_roundtrip(value: Tensor, scale: float) -> Tensor:
    """Emulate a vLLM E4M3 KV cache with a frozen per-tensor scale."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("FP8 cache scale must be positive and finite")
    limit = torch.finfo(torch.float8_e4m3fn).max
    encoded = (value.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
    return (encoded.float() * scale).to(value.dtype)


def kv_variants(
    key: Tensor,
    value: Tensor,
    roundtrip: Callable[[Tensor], Tensor] = nvfp4_roundtrip,
    *,
    k_scale: float,
    v_scale: float,
) -> dict[str, tuple[Tensor, Tensor]]:
    key_fp4, value_fp4 = roundtrip(key), roundtrip(value)
    return {
        "bf16": (key, value),
        "nvfp4_k": (key_fp4, value),
        "nvfp4_v": (key, value_fp4),
        "nvfp4_kv": (key_fp4, value_fp4),
        "fp8_kv": (fp8_roundtrip(key, k_scale), fp8_roundtrip(value, v_scale)),
    }


def selected_gqa(
    query: Tensor, key: Tensor, value: Tensor, selection: Tensor
) -> tuple[Tensor, Tensor]:
    """FP32 GQA over ordered token indices, with negative entries masked.

    Q is [rows, Q heads, D], K/V are sliced to [logical tokens, KV heads, D], and selection
    is [rows, visible tokens including padding]. Return output and natural-log LSE.
    """
    if key.shape != value.shape:
        raise ValueError("key and value shapes must match")
    if selection.dtype not in (torch.int32, torch.int64):
        raise TypeError("selection must be int32 or int64")
    grouped_query = query.float().unflatten(1, (key.shape[1], -1))
    valid = selection >= 0
    if key.shape[0] == 0:
        if valid.any():
            raise IndexError("cannot select tokens from an empty KV cache")
        return (
            grouped_query.new_zeros(query.shape),
            grouped_query.new_full(query.shape[:2], float("-inf")),
        )
    if (selection >= key.shape[0]).any():
        raise IndexError("selected token exceeds the logical KV length")
    indices = selection.clamp_min(0).long()
    scores = torch.einsum("rkgd,rskd->rkgs", grouped_query, key[indices].float())
    scores = (scores * query.shape[-1] ** -0.5).masked_fill(~valid[:, None, None, :], float("-inf"))
    probabilities = scores.softmax(dim=-1).masked_fill(~valid[:, None, None, :], 0)
    selected_values = value[indices].float().masked_fill(~valid[:, :, None, None], 0)
    out = torch.einsum("rkgs,rskd->rkgd", probabilities, selected_values)
    return out.flatten(1, 2), scores.logsumexp(dim=-1).flatten(1, 2)


def packed_rows(codes: Tensor, scales: Tensor) -> Tensor:
    """Return vLLM's row bytes: packed E2M1 followed by E4M3 scale bytes."""
    _check_packed_layout(codes, scales)
    return torch.cat((codes, scales.contiguous().view(torch.uint8)), dim=-1)


def read_paged_rows(cache: Tensor, slots: Tensor, *, page_size: int) -> Tensor:
    """Read one K or V pool in [pages, page_size, heads, row_bytes] layout."""
    if cache.ndim != 4 or page_size <= 0 or cache.shape[1] != page_size:
        raise ValueError("expected one cache pool shaped [pages, page_size, heads, row_bytes]")
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("physical slots must be int32 or int64")
    if (slots < 0).any():
        raise ValueError("physical slots must be nonnegative")
    return cache[slots // page_size, slots % page_size]
