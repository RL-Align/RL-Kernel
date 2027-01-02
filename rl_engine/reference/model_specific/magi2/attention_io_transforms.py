# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference contracts for MAGI-2 Preview attention IO transforms (RFC #1114 row 12).

Matches SandAI ``MAGI-2-preview`` at revision
``073c84f2102ec3c9287623113a103c14402770ad``:

- ``Attention.pre_norm`` is a per-modality ``MultiModalityRMSNorm`` over the
  hidden size (``weight + 1``, ``eps = 1e-6``), output cast to BF16.
- ``linear_g`` selects one per-modality ``[num_heads_q, hidden]`` weight;
  ``linear_qkv`` selects one per-modality
  ``[q_size + 2 * kv_size, hidden]`` weight (no bias). Both run in BF16 and
  return BF16.
- ``q_norm`` / ``k_norm`` are per-modality RMSNorm over ``head_dim`` with FP32
  output; ``v`` stays BF16. All three are moved from modality-grouped order
  back to canonical packed order by the dispatcher inverse permutation.
- RoPE is non-interleaved rotate-half over the first ``rope_last_dim`` channels
  (``[sin(time, h, w), cos(time, h, w)]`` from row 07), computed in FP32; the
  attention boundary casts ``q``, ``k`` and ``v`` to BF16.
- After attention, the canonical-order output is multiplied by
  ``sigmoid(linear_g(x))`` per head, cast to BF16, reshaped to ``q_size`` and
  projected by the per-modality ``linear_proj`` weight to BF16.

This module provides both:

* ``*_reference_fp32`` functions: WS1 ground truth. They consume the same
  quantized input values (BF16 hidden/attn_out/weights) and compute the whole
  definition in FP32 with no intermediate BF16 rounding.
* ``*_torch`` functions: the released rounding graph expressed with PyTorch ops
  (differentiable, CPU/GPU), used as the golden/torch path and for CPU tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

NUM_MODALITIES = 3
HIDDEN_SIZE = 3072
HEAD_DIM = 128
NUM_HEADS_Q = 24
NUM_HEADS_KV = 24
Q_SIZE = NUM_HEADS_Q * HEAD_DIM
KV_SIZE = NUM_HEADS_KV * HEAD_DIM
QKV_SIZE = Q_SIZE + 2 * KV_SIZE
GATING_SIZE = NUM_HEADS_Q
RMSNORM_EPS = 1e-6
RMSNORM_WEIGHT_BIAS = 1.0
MAGI2_MODALITY_VIDEO = 0
MAGI2_MODALITY_AUDIO = 1
MAGI2_MODALITY_TEXT = 2
MAGI2_MODALITY_TIME = 3


class AttentionIOTransformsError(ValueError):
    """Raised when attention IO inputs, weights, or shapes violate the contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AttentionIOTransformsError(message)


def _validate_modality_mapping(
    modality_mapping: Tensor,
    num_tokens: int,
    *,
    num_modalities: int = NUM_MODALITIES,
) -> Tensor:
    _require(isinstance(modality_mapping, Tensor), "modality_mapping must be a torch.Tensor")
    _require(
        modality_mapping.ndim == 1 and modality_mapping.shape[0] == num_tokens,
        f"modality_mapping must have shape ({num_tokens},), "
        f"got {tuple(modality_mapping.shape)}",
    )
    _require(
        modality_mapping.dtype in (torch.int32, torch.int64),
        f"modality_mapping must be int32 or int64, got {modality_mapping.dtype}",
    )
    tags = modality_mapping.to(torch.int64)
    if tags.numel() > 0:
        lo, hi = torch.aminmax(tags)
        lo = int(lo.item())
        hi = int(hi.item())
        _require(
            lo >= MAGI2_MODALITY_VIDEO and hi <= MAGI2_MODALITY_TIME,
            f"modality tags must be in [0, {MAGI2_MODALITY_TIME}], got [{lo}, {hi}]",
        )
    mapped = torch.where(tags == MAGI2_MODALITY_TIME, MAGI2_MODALITY_TEXT, tags)
    if mapped.numel() > 0:
        mapped_hi = min(hi, MAGI2_MODALITY_TEXT)
        _require(
            mapped_hi < num_modalities,
            f"mapped modality tags must be in [0, {num_modalities}), got max {mapped_hi}",
        )
    return mapped.contiguous()


def _normalize_norm_weight(weight: Tensor, num_modalities: int, dim: int, name: str) -> Tensor:
    _require(isinstance(weight, Tensor), f"{name} must be a torch.Tensor")
    _require(weight.dtype == torch.float32, f"{name} must be float32, got {weight.dtype}")
    if weight.ndim == 1:
        _require(
            weight.numel() == num_modalities * dim,
            f"{name} flat length {weight.numel()} != {num_modalities} * {dim}",
        )
        return weight.reshape(num_modalities, dim)
    if weight.ndim == 2:
        _require(
            tuple(weight.shape) == (num_modalities, dim),
            f"{name} must have shape ({num_modalities}, {dim}), got {tuple(weight.shape)}",
        )
        return weight
    raise AttentionIOTransformsError(f"{name} must be 1-D or 2-D, got shape {tuple(weight.shape)}")


def _normalize_linear_weight(
    weight: Tensor,
    num_modalities: int,
    in_features: int,
    name: str,
    *,
    out_features: int | None = None,
    allow_float32: bool = False,
) -> Tensor:
    _require(isinstance(weight, Tensor), f"{name} must be a torch.Tensor")
    allowed_dtypes = (torch.bfloat16, torch.float32) if allow_float32 else (torch.bfloat16,)
    _require(
        weight.dtype in allowed_dtypes,
        f"{name} must be {allowed_dtypes}, got {weight.dtype}",
    )
    if weight.ndim == 2:
        _require(
            weight.shape[1] == in_features,
            f"{name} input dim {weight.shape[1]} != {in_features}",
        )
        _require(
            weight.shape[0] % num_modalities == 0,
            f"{name} rows {weight.shape[0]} must be divisible by {num_modalities}",
        )
        resolved_out = weight.shape[0] // num_modalities
        weight_3d = weight.reshape(num_modalities, resolved_out, in_features)
    elif weight.ndim == 3:
        _require(
            weight.shape[0] == num_modalities and weight.shape[2] == in_features,
            f"{name} must have shape ({num_modalities}, out, {in_features}), "
            f"got {tuple(weight.shape)}",
        )
        resolved_out = int(weight.shape[1])
        weight_3d = weight
    else:
        raise AttentionIOTransformsError(
            f"{name} must be 2-D or 3-D, got shape {tuple(weight.shape)}"
        )
    if out_features is not None:
        _require(
            resolved_out == out_features,
            f"{name} output dim {resolved_out} != {out_features}",
        )
    return weight_3d


def _normalize_rope(rope: Tensor, num_tokens: int, head_dim: int) -> tuple[Tensor, int]:
    _require(isinstance(rope, Tensor), "rope must be a torch.Tensor")
    _require(
        rope.ndim == 2 and rope.shape[0] == num_tokens,
        f"rope must have shape ({num_tokens}, rope_dim), got {tuple(rope.shape)}",
    )
    _require(
        rope.dtype == torch.float32,
        f"rope must be float32 (row 07 declared cast), got {rope.dtype}",
    )
    rope_dim = int(rope.shape[1])
    _require(
        rope_dim > 0 and rope_dim % 2 == 0,
        f"rope last dim must be positive and even, got {rope_dim}",
    )
    _require(
        rope_dim <= head_dim,
        f"rope dim {rope_dim} exceeds head_dim {head_dim}",
    )
    return rope, rope_dim // 2


def _check_hidden_states(
    hidden_states: Tensor, name: str = "hidden_states", *, allow_float32: bool = False
) -> tuple[int, int]:
    _require(isinstance(hidden_states, Tensor), f"{name} must be a torch.Tensor")
    _require(
        hidden_states.ndim == 2, f"{name} must be 2-D (T, H), got {tuple(hidden_states.shape)}"
    )
    allowed_dtypes = (torch.bfloat16, torch.float32) if allow_float32 else (torch.bfloat16,)
    _require(
        hidden_states.dtype in allowed_dtypes,
        f"{name} must be {allowed_dtypes}, got {hidden_states.dtype}",
    )
    return int(hidden_states.shape[0]), int(hidden_states.shape[1])


def _check_heads(head_dim: int, num_heads_q: int, num_heads_kv: int) -> None:
    for name, value in (
        ("head_dim", head_dim),
        ("num_heads_q", num_heads_q),
        ("num_heads_kv", num_heads_kv),
    ):
        _require(
            isinstance(value, int) and not isinstance(value, bool) and value > 0,
            f"{name} must be a positive int, got {value!r}",
        )


def _check_eps(eps: float) -> None:
    _require(
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and float(eps) > 0.0
        and torch.isfinite(torch.tensor(float(eps))).item(),
        f"eps must be positive and finite, got {eps!r}",
    )


def modal_rmsnorm_reference_fp32(
    x: Tensor,
    modality_mapping: Tensor,
    weight: Tensor,
    *,
    eps: float = RMSNORM_EPS,
    num_modalities: int = NUM_MODALITIES,
) -> Tensor:
    """FP32 per-modality RMSNorm with the released ``weight + 1`` bias."""
    _require(isinstance(x, Tensor) and x.ndim in (2, 3), "x must be [T, D] or [T, H, D]")
    _require(x.dtype in (torch.bfloat16, torch.float32), f"x must be bf16/fp32, got {x.dtype}")
    _check_eps(eps)
    tokens = int(x.shape[0])
    dim = int(x.shape[-1])
    mapped = _validate_modality_mapping(modality_mapping, tokens, num_modalities=num_modalities)
    w = _normalize_norm_weight(weight, num_modalities, dim, "norm_weight")
    w_rows = w.index_select(0, mapped.to(device=w.device))
    if x.ndim == 3:
        _require(
            w.device == x.device,
            f"weight device {w.device} does not match x device {x.device}",
        )
        w_rows = w_rows.unsqueeze(1)
    else:
        _require(
            w.device == x.device,
            f"weight device {w.device} does not match x device {x.device}",
        )
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return xf * rstd * (w_rows + RMSNORM_WEIGHT_BIAS)


def modal_linear_reference_fp32(
    x: Tensor,
    modality_mapping: Tensor,
    weight: Tensor,
    *,
    num_modalities: int = NUM_MODALITIES,
) -> Tensor:
    """FP32 per-modality linear ``x @ W_m^T`` (no bias)."""
    _require(isinstance(x, Tensor) and x.ndim == 2, "x must be 2-D (T, K)")
    _require(x.dtype in (torch.bfloat16, torch.float32), f"x must be bf16/fp32, got {x.dtype}")
    tokens, in_features = int(x.shape[0]), int(x.shape[1])
    mapped = _validate_modality_mapping(modality_mapping, tokens, num_modalities=num_modalities)
    w = _normalize_linear_weight(
        weight, num_modalities, in_features, "linear_weight", allow_float32=True
    )
    out_features = int(w.shape[1])
    _require(
        w.device == x.device,
        f"weight device {w.device} does not match x device {x.device}",
    )
    xf = x.float()
    wf = w.float()
    out = torch.zeros((tokens, out_features), dtype=torch.float32, device=x.device)
    for m in range(num_modalities):
        idx = (mapped == m).nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        ym = xf.index_select(0, idx) @ wf[m].t()
        out = out.index_copy(0, idx, ym)
    return out


def apply_rope_reference_fp32(x: Tensor, rope: Tensor) -> Tensor:
    """Non-interleaved rotate-half RoPE in FP32 over the first ``rope_dim`` dims."""
    _require(isinstance(x, Tensor) and x.ndim in (2, 3), "x must be [T, D] or [T, H, D]")
    _require(x.dtype == torch.float32, f"RoPE input must be float32, got {x.dtype}")
    tokens, head_dim = int(x.shape[0]), int(x.shape[-1])
    rope, half = _normalize_rope(rope, tokens, head_dim)
    _require(
        rope.device == x.device,
        f"rope device {rope.device} does not match x device {x.device}",
    )
    sin = rope[:, :half]
    cos = rope[:, half:]
    if x.ndim == 3:
        sin = sin.unsqueeze(1)
        cos = cos.unsqueeze(1)
    rot_dim = 2 * half
    x1 = x[..., :half]
    x2 = x[..., half:rot_dim]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    tail = x[..., rot_dim:]
    if tail.shape[-1] == 0:
        return torch.cat((y1, y2), dim=-1)
    return torch.cat((y1, y2, tail), dim=-1)


def attention_input_transforms_reference_fp32(
    hidden_states: Tensor,
    modality_mapping: Tensor,
    rope: Tensor,
    pre_norm_weight: Tensor,
    linear_g_weight: Tensor,
    linear_qkv_weight: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    num_heads_kv: int = NUM_HEADS_KV,
    head_dim: int = HEAD_DIM,
    eps: float = RMSNORM_EPS,
) -> "AttentionInputTransforms":
    """FP32 input-side attention transforms (pre-norm -> QKV -> QK norm -> RoPE)."""
    tokens, hidden_size = _check_hidden_states(hidden_states, allow_float32=True)
    _check_heads(head_dim, num_heads_q, num_heads_kv)
    _check_eps(eps)
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    pre_w = _normalize_norm_weight(pre_norm_weight, NUM_MODALITIES, hidden_size, "pre_norm_weight")
    g_w = _normalize_linear_weight(
        linear_g_weight,
        NUM_MODALITIES,
        hidden_size,
        "linear_g_weight",
        out_features=num_heads_q,
        allow_float32=True,
    )
    qkv_w = _normalize_linear_weight(
        linear_qkv_weight,
        NUM_MODALITIES,
        hidden_size,
        "linear_qkv_weight",
        out_features=q_size + 2 * kv_size,
        allow_float32=True,
    )
    q_w = _normalize_norm_weight(q_norm_weight, NUM_MODALITIES, head_dim, "q_norm_weight")
    k_w = _normalize_norm_weight(k_norm_weight, NUM_MODALITIES, head_dim, "k_norm_weight")

    x_norm = modal_rmsnorm_reference_fp32(hidden_states, mapped, pre_w, eps=eps)
    g_logits = modal_linear_reference_fp32(x_norm, mapped, g_w)
    qkv = modal_linear_reference_fp32(x_norm, mapped, qkv_w)
    q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(tokens, num_heads_q, head_dim)
    k = k.reshape(tokens, num_heads_kv, head_dim)
    v = v.reshape(tokens, num_heads_kv, head_dim)
    q = modal_rmsnorm_reference_fp32(q, mapped, q_w, eps=eps)
    k = modal_rmsnorm_reference_fp32(k, mapped, k_w, eps=eps)
    q = apply_rope_reference_fp32(q, rope)
    k = apply_rope_reference_fp32(k, rope)
    return AttentionInputTransforms(q=q, k=k, v=v, g_logits=g_logits)


def attention_output_transform_reference_fp32(
    attn_out: Tensor,
    g_logits: Tensor,
    modality_mapping: Tensor,
    linear_proj_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    head_dim: int = HEAD_DIM,
) -> Tensor:
    """FP32 output-side attention transforms (gating -> linear_proj)."""
    _check_heads(head_dim, num_heads_q, num_heads_q)
    _require(isinstance(attn_out, Tensor), "attn_out must be a torch.Tensor")
    _require(
        attn_out.dtype in (torch.bfloat16, torch.float32),
        f"attn_out must be bfloat16 or float32, got {attn_out.dtype}",
    )
    tokens = int(attn_out.shape[0])
    q_size = num_heads_q * head_dim
    if attn_out.ndim == 2:
        _require(
            attn_out.shape[1] == q_size,
            f"flat attn_out must have shape ({tokens}, {q_size}), got {tuple(attn_out.shape)}",
        )
        attn_3d = attn_out.reshape(tokens, num_heads_q, head_dim)
    elif attn_out.ndim == 3:
        _require(
            tuple(attn_out.shape[1:]) == (num_heads_q, head_dim),
            f"attn_out must have shape ({tokens}, {num_heads_q}, {head_dim}), "
            f"got {tuple(attn_out.shape)}",
        )
        attn_3d = attn_out
    else:
        raise AttentionIOTransformsError(
            f"attn_out must be 2-D or 3-D, got shape {tuple(attn_out.shape)}"
        )
    _require(isinstance(g_logits, Tensor), "g_logits must be a torch.Tensor")
    _require(
        g_logits.dtype in (torch.bfloat16, torch.float32),
        f"g_logits must be bfloat16 or float32, got {g_logits.dtype}",
    )
    _require(
        g_logits.shape == (tokens, num_heads_q),
        f"g_logits must have shape ({tokens}, {num_heads_q}), got {tuple(g_logits.shape)}",
    )
    _require(
        g_logits.device == attn_out.device,
        f"g_logits device {g_logits.device} != attn_out device {attn_out.device}",
    )
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    proj_w = _normalize_linear_weight(
        linear_proj_weight,
        NUM_MODALITIES,
        q_size,
        "linear_proj_weight",
        allow_float32=True,
    )
    gate = torch.sigmoid(g_logits.float()).unsqueeze(-1)
    mixed = (attn_3d.float() * gate).reshape(tokens, q_size)
    return modal_linear_reference_fp32(mixed, mapped, proj_w)


def attention_io_transforms_reference_fp32(
    hidden_states: Tensor,
    modality_mapping: Tensor,
    rope: Tensor,
    attn_out: Tensor,
    pre_norm_weight: Tensor,
    linear_g_weight: Tensor,
    linear_qkv_weight: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    linear_proj_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    num_heads_kv: int = NUM_HEADS_KV,
    head_dim: int = HEAD_DIM,
    eps: float = RMSNORM_EPS,
) -> "AttentionIOTransforms":
    """Combined FP32 reference for input and output attention IO transforms."""
    inputs = attention_input_transforms_reference_fp32(
        hidden_states,
        modality_mapping,
        rope,
        pre_norm_weight,
        linear_g_weight,
        linear_qkv_weight,
        q_norm_weight,
        k_norm_weight,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        eps=eps,
    )
    output = attention_output_transform_reference_fp32(
        attn_out,
        inputs.g_logits,
        modality_mapping,
        linear_proj_weight,
        num_heads_q=num_heads_q,
        head_dim=head_dim,
    )
    return AttentionIOTransforms(
        output=output,
        q=inputs.q,
        k=inputs.k,
        v=inputs.v,
        g_logits=inputs.g_logits,
    )


# ---------------------------------------------------------------------------
# Differentiable torch golden path with the released rounding points
# ---------------------------------------------------------------------------


def modal_rmsnorm_torch(
    x: Tensor,
    modality_mapping: Tensor,
    weight: Tensor,
    *,
    eps: float = RMSNORM_EPS,
    out_dtype: torch.dtype,
    num_modalities: int = NUM_MODALITIES,
) -> Tensor:
    """Released per-modality RMSNorm with a single output cast to ``out_dtype``."""
    _require(isinstance(x, Tensor) and x.ndim in (2, 3), "x must be [T, D] or [T, H, D]")
    _require(
        x.dtype == torch.bfloat16,
        f"modal_rmsnorm_torch input must be bfloat16, got {x.dtype}",
    )
    _require(
        out_dtype in (torch.bfloat16, torch.float32),
        f"out_dtype must be bfloat16 or float32, got {out_dtype}",
    )
    _check_eps(eps)
    tokens = int(x.shape[0])
    dim = int(x.shape[-1])
    mapped = _validate_modality_mapping(modality_mapping, tokens, num_modalities=num_modalities)
    w = _normalize_norm_weight(weight, num_modalities, dim, "norm_weight")
    _require(w.device == x.device, f"weight device {w.device} does not match x device {x.device}")
    w_rows = w.index_select(0, mapped)
    if x.ndim == 3:
        w_rows = w_rows.unsqueeze(1)
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out = xf * rstd * (w_rows + RMSNORM_WEIGHT_BIAS)
    return out.to(out_dtype)


def modal_linear_torch(
    x: Tensor,
    modality_mapping: Tensor,
    weight: Tensor,
    *,
    num_modalities: int = NUM_MODALITIES,
) -> Tensor:
    """Released per-modality BF16 linear (``F.linear`` per stable modality group)."""
    _require(isinstance(x, Tensor) and x.ndim == 2, "x must be 2-D (T, K)")
    _require(x.dtype == torch.bfloat16, f"x must be bfloat16, got {x.dtype}")
    tokens, in_features = int(x.shape[0]), int(x.shape[1])
    mapped = _validate_modality_mapping(modality_mapping, tokens, num_modalities=num_modalities)
    w = _normalize_linear_weight(weight, num_modalities, in_features, "linear_weight")
    _require(w.device == x.device, f"weight device {w.device} does not match x device {x.device}")
    out_features = int(w.shape[1])
    if tokens == 0:
        return torch.empty((0, out_features), dtype=x.dtype, device=x.device)
    order = torch.argsort(mapped, stable=True)
    sorted_x = x.index_select(0, order)
    counts = torch.bincount(mapped, minlength=num_modalities).tolist()
    parts: list[Tensor] = []
    start = 0
    for m, count in enumerate(counts):
        if count > 0:
            parts.append(F.linear(sorted_x[start : start + count], w[m]))
        start += count
    out_sorted = torch.cat(parts, dim=0)
    inverse = torch.argsort(order, stable=True)
    return out_sorted.index_select(0, inverse)


def attention_input_transforms_torch(
    hidden_states: Tensor,
    modality_mapping: Tensor,
    rope: Tensor,
    pre_norm_weight: Tensor,
    linear_g_weight: Tensor,
    linear_qkv_weight: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    num_heads_kv: int = NUM_HEADS_KV,
    head_dim: int = HEAD_DIM,
    eps: float = RMSNORM_EPS,
) -> "AttentionInputTransforms":
    """Differentiable torch golden path for input-side attention transforms."""
    tokens, hidden_size = _check_hidden_states(hidden_states)
    _check_heads(head_dim, num_heads_q, num_heads_kv)
    _check_eps(eps)
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    pre_w = _normalize_norm_weight(pre_norm_weight, NUM_MODALITIES, hidden_size, "pre_norm_weight")
    g_w = _normalize_linear_weight(
        linear_g_weight, NUM_MODALITIES, hidden_size, "linear_g_weight", out_features=num_heads_q
    )
    qkv_w = _normalize_linear_weight(
        linear_qkv_weight,
        NUM_MODALITIES,
        hidden_size,
        "linear_qkv_weight",
        out_features=q_size + 2 * kv_size,
    )
    q_w = _normalize_norm_weight(q_norm_weight, NUM_MODALITIES, head_dim, "q_norm_weight")
    k_w = _normalize_norm_weight(k_norm_weight, NUM_MODALITIES, head_dim, "k_norm_weight")

    x_norm = modal_rmsnorm_torch(hidden_states, mapped, pre_w, eps=eps, out_dtype=torch.bfloat16)
    g_logits = modal_linear_torch(x_norm, mapped, g_w)
    qkv = modal_linear_torch(x_norm, mapped, qkv_w)
    q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(tokens, num_heads_q, head_dim)
    k = k.reshape(tokens, num_heads_kv, head_dim)
    v = v.reshape(tokens, num_heads_kv, head_dim)
    q = modal_rmsnorm_torch(q, mapped, q_w, eps=eps, out_dtype=torch.float32)
    k = modal_rmsnorm_torch(k, mapped, k_w, eps=eps, out_dtype=torch.float32)
    q = apply_rope_reference_fp32(q, rope).to(torch.bfloat16)
    k = apply_rope_reference_fp32(k, rope).to(torch.bfloat16)
    return AttentionInputTransforms(q=q, k=k, v=v.contiguous(), g_logits=g_logits)


def attention_output_transform_torch(
    attn_out: Tensor,
    g_logits: Tensor,
    modality_mapping: Tensor,
    linear_proj_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    head_dim: int = HEAD_DIM,
) -> Tensor:
    """Differentiable torch golden path for output-side attention transforms."""
    _check_heads(head_dim, num_heads_q, num_heads_q)
    _require(isinstance(attn_out, Tensor), "attn_out must be a torch.Tensor")
    _require(
        attn_out.dtype == torch.bfloat16,
        f"attn_out must be bfloat16, got {attn_out.dtype}",
    )
    tokens = int(attn_out.shape[0])
    q_size = num_heads_q * head_dim
    if attn_out.ndim == 2:
        _require(
            attn_out.shape[1] == q_size,
            f"flat attn_out must have shape ({tokens}, {q_size}), got {tuple(attn_out.shape)}",
        )
        attn_3d = attn_out.reshape(tokens, num_heads_q, head_dim)
    elif attn_out.ndim == 3:
        _require(
            tuple(attn_out.shape[1:]) == (num_heads_q, head_dim),
            f"attn_out must have shape ({tokens}, {num_heads_q}, {head_dim}), "
            f"got {tuple(attn_out.shape)}",
        )
        attn_3d = attn_out
    else:
        raise AttentionIOTransformsError(
            f"attn_out must be 2-D or 3-D, got shape {tuple(attn_out.shape)}"
        )
    _require(isinstance(g_logits, Tensor), "g_logits must be a torch.Tensor")
    _require(
        g_logits.dtype == torch.bfloat16,
        f"g_logits must be bfloat16, got {g_logits.dtype}",
    )
    _require(
        g_logits.shape == (tokens, num_heads_q),
        f"g_logits must have shape ({tokens}, {num_heads_q}), got {tuple(g_logits.shape)}",
    )
    _require(
        g_logits.device == attn_out.device,
        f"g_logits device {g_logits.device} != attn_out device {attn_out.device}",
    )
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    proj_w = _normalize_linear_weight(
        linear_proj_weight,
        NUM_MODALITIES,
        q_size,
        "linear_proj_weight",
    )
    gate = torch.sigmoid(g_logits).unsqueeze(-1)
    mixed = (attn_3d * gate).reshape(tokens, q_size)
    return modal_linear_torch(mixed, mapped, proj_w)


def attention_io_transforms_torch(
    hidden_states: Tensor,
    modality_mapping: Tensor,
    rope: Tensor,
    attn_out: Tensor,
    pre_norm_weight: Tensor,
    linear_g_weight: Tensor,
    linear_qkv_weight: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    linear_proj_weight: Tensor,
    *,
    num_heads_q: int = NUM_HEADS_Q,
    num_heads_kv: int = NUM_HEADS_KV,
    head_dim: int = HEAD_DIM,
    eps: float = RMSNORM_EPS,
) -> "AttentionIOTransforms":
    """Combined differentiable torch golden path for attention IO transforms."""
    inputs = attention_input_transforms_torch(
        hidden_states,
        modality_mapping,
        rope,
        pre_norm_weight,
        linear_g_weight,
        linear_qkv_weight,
        q_norm_weight,
        k_norm_weight,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        eps=eps,
    )
    output = attention_output_transform_torch(
        attn_out,
        inputs.g_logits,
        modality_mapping,
        linear_proj_weight,
        num_heads_q=num_heads_q,
        head_dim=head_dim,
    )
    return AttentionIOTransforms(
        output=output,
        q=inputs.q,
        k=inputs.k,
        v=inputs.v,
        g_logits=inputs.g_logits,
    )


@dataclass(frozen=True)
class AttentionInputTransforms:
    """Transformed Q/K/V and gating logits in canonical packed row order."""

    q: Tensor
    k: Tensor
    v: Tensor
    g_logits: Tensor


@dataclass(frozen=True)
class AttentionIOTransforms:
    """Projection output plus the transformed Q/K/V and gating logits."""

    output: Tensor
    q: Tensor
    k: Tensor
    v: Tensor
    g_logits: Tensor


__all__ = [
    "AttentionInputTransforms",
    "AttentionIOTransforms",
    "AttentionIOTransformsError",
    "GATING_SIZE",
    "HEAD_DIM",
    "HIDDEN_SIZE",
    "KV_SIZE",
    "MAGI2_MODALITY_AUDIO",
    "MAGI2_MODALITY_TEXT",
    "MAGI2_MODALITY_TIME",
    "MAGI2_MODALITY_VIDEO",
    "NUM_HEADS_KV",
    "NUM_HEADS_Q",
    "NUM_MODALITIES",
    "QKV_SIZE",
    "Q_SIZE",
    "RMSNORM_EPS",
    "RMSNORM_WEIGHT_BIAS",
    "apply_rope_reference_fp32",
    "attention_input_transforms_reference_fp32",
    "attention_input_transforms_torch",
    "attention_io_transforms_reference_fp32",
    "attention_io_transforms_torch",
    "attention_output_transform_reference_fp32",
    "attention_output_transform_torch",
    "modal_linear_reference_fp32",
    "modal_linear_torch",
    "modal_rmsnorm_reference_fp32",
    "modal_rmsnorm_torch",
]
