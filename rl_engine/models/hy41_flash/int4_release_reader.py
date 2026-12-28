# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Release reader & deterministic dequantization for Hy4.1-flash-INT4 (RFC #1408 row 39).

Resolves official ``Hy4.1-flash-INT4`` ``compressed-tensors`` quantization groups:
- **Exact ``ignore`` exclusions**: layer 0 dense layers (``layers.0.*``),
  ``lm_head``, vision/multimodal tower (``visual.*`` / ``vision_tower.*`` /
  ``multi_modal_projector.*``), ``embed_tokens``, norms, iHC/HyperHead, routers,
  and frozen Engram tables.
- **128x128 block FP8**: ``linear_gate``, ``o_proj``, ``q_b_proj`` (layers ``1..41``).
- **Group-128 INT4 + per-token FP8 experts**: routed & shared MoE experts
  (layers ``1..41``).

Provides strict LSB-first nibble packing/unpacking and Triton-backed CUDA
dequantization matching an independent FP32 reference bitwise (``torch.equal``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.int4_dequant import (
    _TRITON_AVAILABLE,
    hy41_block_fp8_128x128_dequant_triton,
    hy41_group128_int4_unpack_dequant_triton,
    hy41_per_token_fp8_dequant_triton,
)

CONTRACT = "hy41-int4-release-reader-v1"
HY41_INT4_REVISION = "2e1120e7a523a05f1092f066e565e0b55c6e887b"
HY41_FP8_BLOCK_SIZE = 128
HY41_INT4_GROUP_SIZE = 128

POLICY_IGNORED_BF16_FP32 = "ignored_unquantized"
POLICY_BLOCK128_FP8 = "fp8_block_128x128"
POLICY_GROUP128_INT4_FP8 = "int4_group128_per_token_fp8"

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_FP8_BLOCK_TARGETS = ("linear_gate", "o_proj", "q_b_proj")
_EXPERT_TARGETS = (
    "routed_expert_down_proj",
    "routed_expert_up_proj",
    "routed_expert_gate_proj",
    "gate_up_proj",
    "experts.",
    "shared_experts.",
)
_IGNORED_SUBSTRINGS = (
    "lm_head",
    "embed_tokens",
    "visual.",
    "vision_tower.",
    "multi_modal_projector.",
    "engram",
    "hyper_connection",
    "hyper_head",
    "ihc",
    "norm",
    "router",
    "mlp.gate.weight",
    "dfly",
)


@dataclass(frozen=True)
class Hy41Int4QuantConfig:
    """Resolved ``compressed-tensors`` policy configuration for Hy4.1-flash-INT4."""

    revision: str = HY41_INT4_REVISION
    quant_format: str = "compressed-tensors"
    fp8_block_size: int = HY41_FP8_BLOCK_SIZE
    int4_group_size: int = HY41_INT4_GROUP_SIZE
    nibble_order: str = "lsb"
    num_hidden_layers: int = 42


@dataclass(frozen=True)
class TensorInventoryEntry:
    """Metadata for a single tensor in a checkpoint inventory."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    is_quantized: bool
    quant_scheme: str | None = None
    scale_shape: tuple[int, ...] | None = None


def resolve_hy41_int4_tensor_policy(
    tensor_name: str,
    config: Hy41Int4QuantConfig | None = None,
) -> str:
    """Classify one tensor name under the Hy4.1-flash-INT4 quantization rules."""
    cfg = Hy41Int4QuantConfig() if config is None else config
    if cfg.quant_format != "compressed-tensors":
        raise ValueError(f"[unsupported_quant_format] Expected compressed-tensors, got {cfg}.")

    # Exact ignore exclusions always take precedence.
    lower = tensor_name.lower()
    if any(tok in lower for tok in _IGNORED_SUBSTRINGS):
        return POLICY_IGNORED_BF16_FP32

    m = _LAYER_IDX_RE.search(tensor_name)
    if m is not None and int(m.group(1)) == 0:
        return POLICY_IGNORED_BF16_FP32

    if any(tok in tensor_name for tok in _FP8_BLOCK_TARGETS):
        return POLICY_BLOCK128_FP8

    if any(tok in tensor_name for tok in _EXPERT_TARGETS):
        return POLICY_GROUP128_INT4_FP8

    return POLICY_IGNORED_BF16_FP32


def validate_int4_checkpoint_inventory(
    entries: Mapping[str, TensorInventoryEntry] | list[TensorInventoryEntry],
    config: Hy41Int4QuantConfig | None = None,
) -> dict[str, str]:
    """Fail-closed validation of tensor quantization policies and scale shapes."""
    cfg = Hy41Int4QuantConfig() if config is None else config
    items = list(entries.values()) if isinstance(entries, Mapping) else list(entries)
    resolved: dict[str, str] = {}
    for entry in items:
        policy = resolve_hy41_int4_tensor_policy(entry.name, cfg)
        resolved[entry.name] = policy
        if policy == POLICY_IGNORED_BF16_FP32:
            if entry.is_quantized:
                raise ValueError(
                    f"[quantized_excluded_layer] Tensor {entry.name!r} must remain "
                    "unquantized under Hy4.1-flash-INT4 ignore exclusions."
                )
        elif policy == POLICY_BLOCK128_FP8:
            if not entry.is_quantized or entry.quant_scheme != POLICY_BLOCK128_FP8:
                raise ValueError(
                    f"[wrong_quant_scheme] Tensor {entry.name!r} expected "
                    f"{POLICY_BLOCK128_FP8}, got scheme={entry.quant_scheme!r}."
                )
            if len(entry.shape) != 2:
                raise ValueError(
                    f"[invalid_tensor_rank] FP8 block tensor {entry.name!r} must be 2D."
                )
            exp_scale = (
                math.ceil(entry.shape[0] / cfg.fp8_block_size),
                math.ceil(entry.shape[1] / cfg.fp8_block_size),
            )
            if entry.scale_shape != exp_scale:
                raise ValueError(
                    f"[invalid_scale_shape] Tensor {entry.name!r} scale_shape="
                    f"{entry.scale_shape} != expected {exp_scale}."
                )
        elif policy == POLICY_GROUP128_INT4_FP8:
            if not entry.is_quantized or entry.quant_scheme != POLICY_GROUP128_INT4_FP8:
                raise ValueError(
                    f"[wrong_quant_scheme] Tensor {entry.name!r} expected "
                    f"{POLICY_GROUP128_INT4_FP8}, got scheme={entry.quant_scheme!r}."
                )
            if len(entry.shape) != 2:
                raise ValueError(
                    f"[invalid_tensor_rank] INT4 packed tensor {entry.name!r} must be 2D."
                )
            unpacked_k = entry.shape[1] * 8
            exp_scale = (entry.shape[0], math.ceil(unpacked_k / cfg.int4_group_size))
            if entry.scale_shape != exp_scale:
                raise ValueError(
                    f"[invalid_scale_shape] Tensor {entry.name!r} scale_shape="
                    f"{entry.scale_shape} != expected {exp_scale}."
                )
    return resolved


def pack_compressed_tensors_int4_lsb(q_uint4: Tensor) -> Tensor:
    """Pack ``[rows, K]`` unsigned INT4 values ``[0, 15]`` into ``int32`` LSB-first words."""
    if q_uint4.ndim != 2:
        raise ValueError(f"q_uint4 must be 2D [rows, K], got {tuple(q_uint4.shape)}.")
    rows, K = q_uint4.shape
    if K % 8 != 0:
        raise ValueError(f"K={K} must be divisible by 8 for int32 INT4 packing.")
    q_i32 = q_uint4.to(torch.int32)
    if (q_i32 < 0).any() or (q_i32 > 15).any():
        raise ValueError("[out_of_range_int4] Values must lie in [0, 15].")
    grouped = q_i32.view(rows, K // 8, 8)
    packed = torch.zeros((rows, K // 8), device=q_uint4.device, dtype=torch.int32)
    for i in range(8):
        packed = packed | (grouped[:, :, i] << (4 * i))
    return packed.contiguous()


def dequantize_group128_int4_ref(
    packed_int32: Tensor,
    group_scales: Tensor,
    zero_points: Tensor | None = None,
    *,
    group_size: int = HY41_INT4_GROUP_SIZE,
    nibble_order: str = "lsb",
) -> Tensor:
    """Independent FP32 reference for ``compressed-tensors`` group-128 INT4 dequantization."""
    if nibble_order != "lsb":
        raise ValueError(f"[wrong_nibble_order] Expected nibble_order='lsb', got {nibble_order!r}.")
    rows, packed_k = packed_int32.shape
    K = packed_k * 8
    exp_groups = math.ceil(K / group_size)
    if group_scales.shape != (rows, exp_groups):
        raise ValueError(
            f"[invalid_scale_shape] group_scales {tuple(group_scales.shape)} != "
            f"{(rows, exp_groups)}."
        )
    if zero_points is not None and zero_points.shape != (rows, exp_groups):
        raise ValueError(
            f"[invalid_scale_shape] zero_points {tuple(zero_points.shape)} != "
            f"{(rows, exp_groups)}."
        )
    p = packed_int32.to(torch.int32)
    shifts = torch.arange(8, device=p.device, dtype=torch.int32) * 4
    unpacked = ((p.unsqueeze(-1) >> shifts) & 0xF).reshape(rows, K).to(torch.float32)
    grp_idx = torch.arange(K, device=p.device, dtype=torch.long) // int(group_size)
    sc = group_scales.to(torch.float32)[:, grp_idx]
    zp = (
        torch.full_like(sc, 8.0)
        if zero_points is None
        else zero_points.to(torch.float32)[:, grp_idx]
    )
    return (unpacked - zp) * sc


def dequantize_group128_int4(
    packed_int32: Tensor,
    group_scales: Tensor,
    zero_points: Tensor | None = None,
    *,
    group_size: int = HY41_INT4_GROUP_SIZE,
    nibble_order: str = "lsb",
) -> Tensor:
    """Dequantize group-128 INT4 ``compressed-tensors`` weights to FP32."""
    if nibble_order != "lsb":
        raise ValueError(f"[wrong_nibble_order] Expected nibble_order='lsb', got {nibble_order!r}.")
    rows, packed_k = packed_int32.shape
    K = packed_k * 8
    exp_groups = math.ceil(K / group_size)
    if group_scales.shape != (rows, exp_groups):
        raise ValueError(
            f"[invalid_scale_shape] group_scales {tuple(group_scales.shape)} != "
            f"{(rows, exp_groups)}."
        )
    if zero_points is not None and zero_points.shape != (rows, exp_groups):
        raise ValueError(
            f"[invalid_scale_shape] zero_points {tuple(zero_points.shape)} != "
            f"{(rows, exp_groups)}."
        )
    if packed_int32.is_cuda and _TRITON_AVAILABLE:
        return hy41_group128_int4_unpack_dequant_triton(
            packed_int32, group_scales, zero_points, group_size=group_size
        )
    return dequantize_group128_int4_ref(
        packed_int32,
        group_scales,
        zero_points,
        group_size=group_size,
        nibble_order=nibble_order,
    )


def dequantize_block128_fp8_ref(
    q_weight: Tensor,
    block_scales: Tensor,
    *,
    block_size: int = HY41_FP8_BLOCK_SIZE,
) -> Tensor:
    """Independent FP32 reference for 128x128 block-scaled FP8 dequantization."""
    M, N = q_weight.shape
    exp_scale = (math.ceil(M / block_size), math.ceil(N / block_size))
    if block_scales.shape != exp_scale:
        raise ValueError(
            f"[invalid_scale_shape] block_scales {tuple(block_scales.shape)} != {exp_scale}."
        )
    r_idx = torch.arange(M, device=q_weight.device, dtype=torch.long) // int(block_size)
    c_idx = torch.arange(N, device=q_weight.device, dtype=torch.long) // int(block_size)
    sc = block_scales.to(torch.float32)[r_idx[:, None], c_idx[None, :]]
    return q_weight.to(torch.float32) * sc


def dequantize_block128_fp8(
    q_weight: Tensor,
    block_scales: Tensor,
    *,
    block_size: int = HY41_FP8_BLOCK_SIZE,
) -> Tensor:
    """Dequantize 128x128 block-scaled FP8 weights into FP32."""
    M, N = q_weight.shape
    exp_scale = (math.ceil(M / block_size), math.ceil(N / block_size))
    if block_scales.shape != exp_scale:
        raise ValueError(
            f"[invalid_scale_shape] block_scales {tuple(block_scales.shape)} != {exp_scale}."
        )
    if q_weight.is_cuda and _TRITON_AVAILABLE:
        return hy41_block_fp8_128x128_dequant_triton(q_weight, block_scales, block_size=block_size)
    return dequantize_block128_fp8_ref(q_weight, block_scales, block_size=block_size)


def dequantize_per_token_fp8(q_act: Tensor, row_scales: Tensor) -> Tensor:
    """Dequantize per-token FP8 activations/rows into FP32."""
    if q_act.ndim != 2 or row_scales.shape != (q_act.shape[0],):
        raise ValueError(
            f"[invalid_scale_shape] q_act {tuple(q_act.shape)} vs row_scales "
            f"{tuple(row_scales.shape)}."
        )
    if q_act.is_cuda and _TRITON_AVAILABLE:
        return hy41_per_token_fp8_dequant_triton(q_act, row_scales)
    return q_act.to(torch.float32) * row_scales.to(torch.float32).unsqueeze(-1)


__all__ = [
    "CONTRACT",
    "HY41_FP8_BLOCK_SIZE",
    "HY41_INT4_GROUP_SIZE",
    "HY41_INT4_REVISION",
    "POLICY_BLOCK128_FP8",
    "POLICY_GROUP128_INT4_FP8",
    "POLICY_IGNORED_BF16_FP32",
    "Hy41Int4QuantConfig",
    "TensorInventoryEntry",
    "dequantize_block128_fp8",
    "dequantize_block128_fp8_ref",
    "dequantize_group128_int4",
    "dequantize_group128_int4_ref",
    "dequantize_per_token_fp8",
    "pack_compressed_tensors_int4_lsb",
    "resolve_hy41_int4_tensor_policy",
    "validate_int4_checkpoint_inventory",
]
