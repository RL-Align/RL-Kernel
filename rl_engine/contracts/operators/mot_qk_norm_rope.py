# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Input validation and the strict profile for BAGEL's routed Q/K norm + RoPE."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

HEAD_DIM = 128
BAGEL_QUERY_HEADS = 28
BAGEL_KEY_HEADS = 4
BAGEL_RMS_EPS = 1e-6
BAGEL_ROPE_THETA = 1_000_000.0


# Numerical rules are listed in csrc/cuda/rope/mot_qk_norm_rope.cu and
# docs/operators/mot-qk-norm-rope.md; changing any of them is a new profile id.
PROFILE_ID = "rlkernel.bagel.mot_qk_norm_rope.bf16_rope.v1"


@dataclass(frozen=True)
class MotQkNormRopeRoutes:
    und_indices: torch.Tensor
    gen_indices: torch.Tensor
    route: torch.Tensor  # uint8 [T]: 0 = und weights, 1 = gen weights
    positions: torch.Tensor  # int64 [T]


def validate_mot_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    und_query_weight: torch.Tensor,
    gen_query_weight: torch.Tensor,
    und_key_weight: torch.Tensor,
    gen_key_weight: torch.Tensor,
    positions: torch.Tensor,
    und_indices: torch.Tensor,
    gen_indices: torch.Tensor,
    eps: float,
    theta: float,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> MotQkNormRopeRoutes:
    """Check shapes, dtypes, devices and routing; fail closed on anything else."""
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("query and key must be [T, H, 128]")
    if query.shape[-1] != HEAD_DIM or key.shape[-1] != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}")
    if query.shape[0] != key.shape[0]:
        raise ValueError("query and key must have the same token count")
    if query.shape[1] <= 0 or key.shape[1] <= 0:
        raise ValueError("query and key need at least one head")
    weights = (und_query_weight, gen_query_weight, und_key_weight, gen_key_weight)
    for weight in weights:
        if weight.shape != (HEAD_DIM,):
            raise ValueError(f"every norm weight must have shape [{HEAD_DIM}]")
    for tensor in (query, key, *weights):
        if tensor.dtype not in allowed_dtypes:
            names = ", ".join(str(dtype) for dtype in allowed_dtypes)
            raise TypeError(f"query, key and norm weights must have dtype in {names}")
        if tensor.device != query.device:
            raise ValueError("all tensors must be on query.device")
    if not isinstance(eps, (float, int)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")
    if not isinstance(theta, (float, int)) or not math.isfinite(theta) or theta <= 1:
        raise ValueError("theta must be a finite number greater than 1")

    tokens = query.shape[0]
    if not isinstance(positions, torch.Tensor) or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("positions must be an int32 or int64 tensor")
    if positions.shape != (tokens,) or positions.device != query.device:
        raise ValueError("positions must be [T] on query.device")

    for name, indices in (("und_indices", und_indices), ("gen_indices", gen_indices)):
        if not isinstance(indices, torch.Tensor) or indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(f"{name} must be an int32 or int64 tensor")
        if indices.ndim != 1 or indices.device != query.device:
            raise ValueError(f"{name} must be 1-D and on query.device")
    if und_indices.numel() + gen_indices.numel() != tokens:
        raise ValueError("route lengths must add up to T")
    if tokens:
        # One device sync for every value check: each row must be routed exactly once.
        routes = torch.cat((und_indices.to(torch.int64), gen_indices.to(torch.int64)))
        in_range = (routes >= 0) & (routes < tokens)
        counts = torch.zeros(tokens, dtype=torch.int32, device=query.device)
        counts.scatter_add_(0, routes.clamp(0, tokens - 1), in_range.to(torch.int32))
        partitioned = in_range.all() & (counts == 1).all()
        checks = torch.stack((partitioned, (positions >= 0).all())).tolist()
        if not checks[0]:
            raise ValueError(
                "routes must partition [0, T) without duplicates or out-of-range indices"
            )
        if not checks[1]:
            raise ValueError("positions must be non-negative")

    route = torch.zeros(tokens, dtype=torch.uint8, device=query.device)
    route[gen_indices.to(torch.int64)] = 1
    return MotQkNormRopeRoutes(
        und_indices=und_indices.to(torch.int64),
        gen_indices=gen_indices.to(torch.int64),
        route=route,
        positions=positions.to(torch.int64),
    )


def validate_mot_qk_norm_rope_tables(
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    tokens: int,
    device: torch.device,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate caller-supplied precomputed RoPE cos/sin tables of shape [T, 64]."""
    if cos is None or sin is None:
        raise ValueError("cos and sin must be provided together")
    expected_shape = (tokens, HEAD_DIM // 2)
    for name, table in (("cos", cos), ("sin", sin)):
        if not isinstance(table, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if table.dtype not in allowed_dtypes:
            names = ", ".join(str(dtype) for dtype in allowed_dtypes)
            raise TypeError(f"{name} must have dtype in {names}")
        if table.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(table.shape)}")
        if table.device != device:
            raise ValueError(f"{name} must be on {device}")
    return cos, sin


@functools.lru_cache(maxsize=16)
def _inv_freq(theta: float, device: torch.device) -> torch.Tensor:
    exponent = torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM
    return (1.0 / (theta**exponent)).to(device=device)


def bagel_rope_tables(
    positions: torch.Tensor, theta: float, *, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token cos/sin [T, 64], built the way Qwen2RotaryEmbedding builds them.

    ``inv_freq`` is computed on the CPU in FP32 (BAGEL builds it at init with
    ``device=None``), the angle is one FP32 product, cos/sin run in FP32 on the
    activation device, and the result is cast to the activation dtype.
    """
    freqs = positions.to(torch.float32).unsqueeze(-1) * _inv_freq(float(theta), positions.device)
    return freqs.cos().to(dtype).contiguous(), freqs.sin().to(dtype).contiguous()


__all__ = [
    "BAGEL_KEY_HEADS",
    "BAGEL_QUERY_HEADS",
    "BAGEL_RMS_EPS",
    "BAGEL_ROPE_THETA",
    "HEAD_DIM",
    "MotQkNormRopeRoutes",
    "PROFILE_ID",
    "bagel_rope_tables",
    "validate_mot_qk_norm_rope",
    "validate_mot_qk_norm_rope_tables",
]
