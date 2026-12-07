# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent FP64 and sequential IEEE FP32 oracles for the Kimi-K3.1 indexer."""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_indexer import HEAD_DIM


def dsa_indexer_project_fp64(
    q_lora: Tensor,
    hidden: Tensor,
    wq_b: Tensor,
    wk: Tensor,
    k_norm_weight: Tensor,
    k_norm_bias: Tensor,
    weights_proj: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate the mathematical projections, including affine LayerNorm, in FP64."""
    rows = q_lora.size(0)
    hidden64 = hidden.double()
    q = (q_lora.double() @ wq_b.double().T).reshape(rows, wq_b.size(0) // HEAD_DIM, HEAD_DIM)
    raw_key = hidden64 @ wk.double().T
    centered = raw_key - raw_key.mean(dim=-1, keepdim=True)
    normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
    key = normalized * k_norm_weight.double() + k_norm_bias.double()
    gate = hidden64 @ weights_proj.double().T
    return q, key, gate


def layer_norm_fp32_ref(raw: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Sequential FP32 mean and variance over the BF16 GEMM output, then FP32 affine."""
    x = raw.float()
    dims = x.unbind(dim=-1)
    total = x.new_zeros(x.size(0))
    for value in dims:
        total = total + value
    centered = x - total[:, None] * (1.0 / HEAD_DIM)
    variance = torch.zeros_like(total)
    for squared in centered.square().unbind(dim=-1):
        variance = variance + squared
    stddev = (variance[:, None] * (1.0 / HEAD_DIM) + 1e-5).sqrt()
    return (centered / stddev) * weight.float() + bias.float()


def _mask(scores: Tensor, row_starts: Tensor, row_ends: Tensor) -> Tensor:
    cols = torch.arange(scores.size(1), device=scores.device)
    return scores.masked_fill(
        (cols < row_starts[:, None]) | (cols >= row_ends[:, None]), -torch.inf
    )


def dsa_indexer_scores_fp64(
    q: Tensor,
    keys: Tensor,
    weights: Tensor,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    k_scale: Tensor | None = None,
) -> Tensor:
    """Evaluate the mathematical score over BF16, decoded FP8, or dequantized inputs."""
    dots = q.double() @ keys.double().T
    scores = (dots.clamp_min_(0) * weights.double()[..., None]).sum(dim=1)
    if k_scale is not None:
        scores = scores * k_scale.double()
    return _mask(scores, row_starts, row_ends)


def dsa_indexer_scores_fp32_ref(
    q: Tensor,
    keys: Tensor,
    weights: Tensor,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    k_scale: Tensor | None = None,
) -> Tensor:
    """Step-by-step FP32 oracle. Eager multiplication and addition round separately."""
    qf, kf = q.float(), keys.float()
    shape = (*q.shape[:2], keys.size(0))
    dots = qf.new_zeros(shape)
    for q_d, k_d in zip(qf.unbind(dim=-1), kf.unbind(dim=-1), strict=True):
        dots = dots + q_d[..., None] * k_d
    terms = dots.clamp_min_(0) * weights[..., None]
    scores = qf.new_zeros((q.size(0), keys.size(0)))
    for term in terms.unbind(dim=1):
        scores = scores + term
    if k_scale is not None:
        scores = scores * k_scale
    return _mask(scores, row_starts, row_ends)


def dsa_head_gate_fp8_ref(raw_gate: Tensor, scale: Tensor) -> Tensor:
    """SGLang head_gate.py BF16 intermediate and two FP32 multiplies."""
    gate = (raw_gate.float() * (32.0**-0.5)).to(torch.bfloat16)
    return (gate.float() * scale) * (128.0**-0.5)


def dsa_quantize_q_fp8_ref(q: Tensor, raw_gate: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Profile B-Q with IEEE division, including subnormal E4M3FN ties."""
    x = q.float()
    scale = x.abs().amax(dim=-1).clamp_min(1e-4) * (1.0 / 448.0)
    scaled = (x.double() / scale.double()[..., None]).float()
    return (
        scaled.clamp(-448, 448).to(torch.float8_e4m3fn),
        scale,
        dsa_head_gate_fp8_ref(raw_gate, scale),
    )


def dsa_quantize_fp8_cache_ref(key: Tensor) -> tuple[Tensor, Tensor]:
    """SGLang fused_store_index_cache.cuh BF16-to-FP8 K arithmetic."""
    x = key.float()
    amax = x.abs().amax(dim=-1).clamp_min(1e-4)
    # Materialize each division's FP32 rounding point, including on CUDA where
    # eager division by a Python scalar can lower to reciprocal multiplication.
    scale = (amax.double() / 448.0).float()
    inv_scale = (1.0 / scale.double()).float()
    codes = (x * inv_scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes, scale


def dsa_store_fp8_cache_ref(key: Tensor, buf: Tensor, loc: Tensor, page_size: int) -> None:
    """Write SGLang's page-level keys and scales as independent strided views."""
    codes, scale = dsa_quantize_fp8_cache_ref(key)
    key_bytes = buf[:, : page_size * HEAD_DIM].view(-1, page_size, HEAD_DIM)
    scales = buf[:, page_size * HEAD_DIM :].view(torch.float32)
    page, offset = loc.long() // page_size, loc.long() % page_size
    key_bytes[page, offset] = codes.view(torch.uint8)
    scales[page, offset] = scale
