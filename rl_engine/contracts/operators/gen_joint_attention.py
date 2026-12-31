# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Packed varlen input contract for BAGEL generation attention and cached prefill."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor


class JointAttentionInputs(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    cu_seqlens_q: Tensor
    cu_seqlens_k: Tensor


def validate_gen_joint_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    softmax_scale: float | None,
) -> tuple[list[int], list[int], float]:
    """Validate geometry and resolve offsets and scale for CUDA and reference callers."""
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("q/k/v must have shape [tokens, heads, dim] and k/v must match")
    if q.size(2) != 128 or k.size(2) != 128:
        raise ValueError("gen_joint_attention requires head dimension D=128")
    if not q.size(1) or not k.size(1) or q.size(1) % k.size(1):
        raise ValueError("Hq and Hkv must be positive and Hq must be divisible by Hkv")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q/k/v must be on the same device")

    q_offsets = _offsets(cu_seqlens_q, q.size(0), q.device, "cu_seqlens_q")
    k_offsets = _offsets(cu_seqlens_k, k.size(0), q.device, "cu_seqlens_k")
    if len(q_offsets) != len(k_offsets):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same branch count")
    for q0, q1, k0, k1 in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        if k1 - k0 < q1 - q0:
            raise ValueError("each branch must have Skv >= Sq")

    scale = q.size(2) ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    return q_offsets, k_offsets, scale


def _offsets(cu: Tensor, total: int, device: torch.device, name: str) -> list[int]:
    if cu.ndim != 1 or cu.dtype != torch.int32 or cu.numel() < 2:
        raise ValueError(f"{name} must be 1-D int32 with at least two elements")
    if cu.device.type != "cpu" and cu.device != device:
        raise ValueError(f"{name} must be on CPU or the q/k/v device")
    offsets = cu.tolist()
    if offsets[0] != 0 or offsets[-1] != total:
        raise ValueError(f"{name} must start at 0 and end at {total}")
    if any(start >= end for start, end in zip(offsets[:-1], offsets[1:], strict=True)):
        raise ValueError(f"{name} must increase strictly so every branch is nonempty")
    return offsets
