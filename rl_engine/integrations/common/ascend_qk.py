# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen3 Q/K normalization and full, rotate-half RoPE for Ascend TP1/CP1."""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from functools import cache, wraps
from types import MethodType

import torch

_DIM = 128
_BASE = 1_000_000.0
_MAX_EXACT_FP32_POS = 1 << 24
_ROPE_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_direct_rope_dtype(tensor: torch.Tensor) -> None:
    if tensor.dtype not in _ROPE_SUPPORTED_DTYPES:
        raise TypeError(f"RoPEAscendOp supports fp16, bf16, and fp32, got {tensor.dtype}.")


@cache
def _ops():
    from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp
    from rl_engine.backends.ascend.rope.rope import RoPEAscendOp

    return RMSNormAscendOp(), RoPEAscendOp()


# Only compiled rollout uses these opaque nodes. Training keeps the backend
# autograd functions and their saved tensors. Neither op captures model weights.
@torch.library.custom_op("rl_kernel::ascend_qk_norm_inference", mutates_args=())
def _norm_inference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if not x.numel():
        return x.new_empty(x.shape)
    return _ops()[0](x, weight, eps=eps).contiguous()


@_norm_inference.register_fake
def _fake_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.shape)


class _DirectTHDRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rows_per_token: int):
        _validate_direct_rope_dtype(x)
        from rl_engine import _C_npu

        ctx.save_for_backward(cos, sin)
        ctx.rows_per_token = rows_per_token
        ctx.orig_shape = x.shape
        x_2d = x.contiguous().reshape(-1, x.shape[-1])
        out_2d = _C_npu.rope_apply_ascend(x_2d, cos, sin, 1.0, rows_per_token)
        return out_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Preserve higher-order autograd (create_graph=True) via differentiable FP32 rotation.
            from rl_engine.ops.rope.rope import apply_rope_2d_fp32

            g_heads = grad_out.movedim(0, -2).contiguous()
            g_2d = g_heads.reshape(-1, g_heads.shape[-1])
            dx_2d = apply_rope_2d_fp32(g_2d, cos, sin, sin_sign=-1.0)
            return dx_2d.reshape(g_heads.shape).movedim(-2, 0).contiguous(), None, None, None
        from rl_engine import _C_npu

        g_2d = grad_out.contiguous().reshape(-1, grad_out.shape[-1])
        dx_2d = _C_npu.rope_apply_ascend(g_2d, cos, sin, -1.0, ctx.rows_per_token)
        return dx_2d.reshape(ctx.orig_shape), None, None, None


@torch.library.custom_op("rl_kernel::ascend_qk_rope_inference", mutates_args=())
def _rope_inference(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("Ascend Qwen3 expects flat integer positions")
    if x.ndim < 2 or x.shape[-1] != _DIM or x.shape[0] != positions.numel():
        raise RuntimeError("Ascend Qwen3 RoPE requires one position per token and head_dim=128")
    if not x.numel():
        return x.new_empty(x.shape)
    return _rotate(_ops()[1], x, positions, _BASE)


@_rope_inference.register_fake
def _fake_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape)


def _is_ascend_rope_op(op, tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu" and type(op).__name__ == "RoPEAscendOp"


def _apply_direct_rope_pair(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_direct_rope_dtype(query)
    _validate_direct_rope_dtype(key)
    from rl_engine.ops.rope.rope import build_rope_cos_sin

    cos, sin = build_rope_cos_sin(positions, _DIM, theta=_BASE, device=query.device)
    from rl_engine import _C_npu

    t_len = positions.numel()
    q_2d = query.contiguous().reshape(-1, _DIM)
    k_2d = key.contiguous().reshape(-1, _DIM)
    q_out = (
        _C_npu.rope_apply_ascend(q_2d, cos, sin, 1.0, q_2d.shape[0] // t_len).reshape(query.shape)
        if q_2d.numel()
        else query.new_empty(query.shape)
    )
    k_out = (
        _C_npu.rope_apply_ascend(k_2d, cos, sin, 1.0, k_2d.shape[0] // t_len).reshape(key.shape)
        if k_2d.numel()
        else key.new_empty(key.shape)
    )
    return q_out, k_out


@torch.library.custom_op("rl_kernel::ascend_qk_rope_pair_inference", mutates_args=())
def _rope_pair_inference(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("Ascend Qwen3 expects flat integer positions")
    if query.ndim != 2 or key.ndim != 2 or query.shape[0] != key.shape[0]:
        raise RuntimeError("Ascend Qwen3 expects flattened Q/K rows")
    if (
        query.shape[0] != positions.numel()
        or key.shape[0] != positions.numel()
        or query.shape[-1] % _DIM != 0
        or key.shape[-1] % _DIM != 0
    ):
        raise RuntimeError("Ascend Qwen3 RoPE requires one position per token and head_dim=128")
    if not query.numel() and not key.numel():
        return query.new_empty(query.shape), key.new_empty(key.shape)
    rope_op = _ops()[1]
    if _is_ascend_rope_op(rope_op, query):
        return _apply_direct_rope_pair(query, key, positions)
    q_out = _rotate(rope_op, query.unflatten(-1, (-1, _DIM)), positions, _BASE).flatten(1)
    k_out = _rotate(rope_op, key.unflatten(-1, (-1, _DIM)), positions, _BASE).flatten(1)
    return q_out, k_out


@_rope_pair_inference.register_fake
def _fake_rope_pair(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return query.new_empty(query.shape), key.new_empty(key.shape)


def _norm_forward(op, eps, role, training=False):
    def forward(module, x):
        weight = module.weight
        if x.shape[-1] != _DIM or weight.shape != (_DIM,):
            raise RuntimeError("Ascend QK norm requires 128 channels per head")
        if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.device != x.device:
            raise RuntimeError("Ascend QK norm requires colocated BF16 input and weight")
        if not training and torch.compiler.is_compiling():
            return torch.ops.rl_kernel.ascend_qk_norm_inference(x, weight, eps)
        if training:
            state = _ACTIVE.get()
            if state is not None:
                state[1][role] += 1
        if not x.numel():
            return x
        return op(x, weight, eps=eps)

    return forward


def _bind_norms(pair, op, default_eps=None, training=False):
    methods = []
    for role, norm in enumerate(pair):
        if norm is None or getattr(norm, "weight", None) is None:
            raise RuntimeError("Ascend Qwen3 requires both Q and K RMSNorm weights")
        if (
            getattr(norm, "zero_centered_gamma", False)
            or getattr(norm, "bias", None) is not None
            or getattr(norm, "variance_size_override", None) is not None
        ):
            raise RuntimeError("unsupported Ascend QK RMSNorm variant")
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", default_eps))
        if eps is None or eps <= 0:
            raise RuntimeError("Ascend QK RMSNorm requires a positive epsilon")
        methods.append(MethodType(_norm_forward(op, float(eps), role, training), norm))
    for norm, method in zip(pair, methods, strict=True):
        norm.forward = method


def _rotate(op, x, positions, theta):
    # Direct [T, H, D] or [S, B, H, D] RoPE without movedim().contiguous() transpose.
    if x.shape[-1] != _DIM or x.shape[0] != positions.numel():
        raise RuntimeError("Ascend Qwen3 RoPE requires one position per token and head_dim=128")
    if not x.numel():
        return x
    if _is_ascend_rope_op(op, x):
        _validate_direct_rope_dtype(x)
        from rl_engine.ops.rope.rope import build_rope_cos_sin

        cos, sin = build_rope_cos_sin(positions, _DIM, theta=theta, device=x.device)
        rows_per_token = x.numel() // (x.shape[0] * _DIM)
        if torch.is_grad_enabled() and x.requires_grad:
            return _DirectTHDRoPE.apply(x, cos, sin, rows_per_token)
        from rl_engine import _C_npu

        x_2d = x.contiguous().reshape(-1, _DIM)
        return _C_npu.rope_apply_ascend(x_2d, cos, sin, 1.0, rows_per_token).reshape(x.shape)
    heads = x.movedim(0, -2).contiguous()
    y = op(heads, positions, theta=theta)
    return y.movedim(-2, 0).contiguous()


def bind_rollout_qk(layer):
    # get_rope can return a shared, cached module. Bind a private copy only.
    rotary = copy(layer.rotary_emb)
    if (
        rotary.head_size != _DIM
        or rotary.rotary_dim != _DIM
        or not rotary.is_neox_style
        or float(rotary.base) != _BASE
        or getattr(rotary, "scaling_factor", 1.0) != 1.0
    ):
        raise RuntimeError("Ascend Qwen3 expects unscaled full NeoX RoPE with base 1000000")
    norm, rope = _ops()

    def forward(module, positions, query, key):
        if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
            raise RuntimeError("Ascend Qwen3 expects flat integer positions")
        if query.ndim != 2 or key.ndim != 2 or query.shape[0] != key.shape[0]:
            raise RuntimeError("Ascend Qwen3 expects flattened Q/K rows")
        if (
            query.shape[0] != positions.numel()
            or query.shape[-1] % _DIM != 0
            or key.shape[-1] % _DIM != 0
        ):
            raise RuntimeError("Ascend Qwen3 RoPE requires one position per token and head_dim=128")

        if torch.compiler.is_compiling():
            return torch.ops.rl_kernel.ascend_qk_rope_pair_inference(query, key, positions)
        if not query.numel() and not key.numel():
            return query, key
        if _is_ascend_rope_op(rope, query):
            return _apply_direct_rope_pair(query, key, positions)
        q_out = _rotate(rope, query.unflatten(-1, (-1, _DIM)), positions, _BASE).flatten(1)
        k_out = _rotate(rope, key.unflatten(-1, (-1, _DIM)), positions, _BASE).flatten(1)
        return q_out, k_out

    _bind_norms((layer.q_norm, layer.k_norm), norm)
    rotary.forward = MethodType(forward, rotary)
    layer.rotary_emb = rotary


def _positions(x, freqs, cu):
    # Standard NeoX frequency zero is exactly the absolute position. Preserve
    # offsets and already-packed position resets supplied by Megatron.
    if freqs.ndim != 4 or freqs.shape[1:] != (1, 1, _DIM) or freqs.dtype != torch.float32:
        raise RuntimeError("Ascend RoPE expects FP32 [S,1,1,128] frequencies")
    raw_pos = freqs[:, 0, 0, 0].contiguous()
    if not bool(torch.isfinite(raw_pos).all()):
        raise RuntimeError("Ascend RoPE expects finite integer positions in freqs")
    if not bool((raw_pos >= 0).all()):
        raise RuntimeError("Ascend RoPE expects non-negative integer positions in freqs")
    if not bool(torch.equal(raw_pos, torch.trunc(raw_pos))):
        raise RuntimeError("Ascend RoPE expects exact integer positions in freqs")
    if not bool((raw_pos <= float(_MAX_EXACT_FP32_POS)).all()):
        raise RuntimeError(
            "Ascend RoPE positions in freqs exceed exact FP32 integer limit "
            f"({_MAX_EXACT_FP32_POS})"
        )
    pos = raw_pos.to(torch.int64)
    if x.ndim == 4 and cu is None:
        if pos.numel() < x.size(0):
            raise RuntimeError(
                f"Ascend RoPE frequency table too short: {pos.numel()} < {x.size(0)}"
            )
        return pos[: x.size(0)]
    if x.ndim != 3 or cu is None or cu.ndim != 1 or cu.numel() < 2:
        raise RuntimeError("Ascend packed THD RoPE requires cu_seqlens")
    if cu.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("Ascend packed THD RoPE requires integer cu_seqlens")
    cu_vals = cu.detach().to(device="cpu", dtype=torch.int64).tolist()
    if cu_vals[0] != 0:
        raise RuntimeError(f"Ascend packed THD RoPE requires cu_seqlens[0] == 0, got {cu_vals[0]}")
    lengths_list = [right - left for left, right in zip(cu_vals[:-1], cu_vals[1:], strict=True)]
    if any(length < 0 for length in lengths_list):
        raise RuntimeError("Ascend packed THD RoPE requires non-decreasing cu_seqlens")
    total = cu_vals[-1]
    if total != x.size(0):
        raise RuntimeError(
            "Ascend packed THD RoPE requires cu_seqlens[-1] == token count "
            f"({total} != {x.size(0)})"
        )
    if total == 0:
        return pos[:0]
    nonempty_starts = [
        start for start, length in zip(cu_vals[:-1], lengths_list, strict=True) if length > 0
    ]
    if pos.numel() == total and len(nonempty_starts) > 1:
        boundaries = torch.tensor(nonempty_starts[1:], device=pos.device, dtype=torch.long)
        if bool(torch.all(pos.index_select(0, boundaries) <= pos.index_select(0, boundaries - 1))):
            return pos
        expected_monotone = pos[0] + torch.arange(total, device=pos.device, dtype=pos.dtype)
        if not bool(torch.equal(pos, expected_monotone)):
            raise RuntimeError(
                f"Ascend packed THD RoPE received ambiguous freqs of length {total} "
                "for multi-sequence cu_seqlens"
            )
    max_len = max(lengths_list)
    if max_len > pos.numel():
        raise RuntimeError(
            "Ascend packed THD RoPE frequency table too short: "
            f"max segment length {max_len} exceeds {pos.numel()}"
        )
    # For a max-length or monotone length-T table every sequence starts from the first entry.
    starts = cu[:-1].to(device=pos.device, dtype=torch.long)
    lengths = cu.diff().to(device=pos.device, dtype=torch.long)
    offsets = torch.repeat_interleave(starts, lengths, output_size=total)
    return pos.index_select(0, torch.arange(total, device=pos.device) - offsets)


_ACTIVE = ContextVar("rl_kernel_ascend_qk", default=None)


def _install_rotary(module):
    original = module.apply_rotary_pos_emb
    if getattr(original, "_rlk_ascend_qk", False):
        return

    def rotate(state, t, freqs, config, cu_seqlens=None, mscale=1.0, cp_group=None):
        rope, calls = state
        if mscale != 1.0 or (cp_group is not None and cp_group.size() != 1):
            raise RuntimeError("Ascend Qwen3 requires unscaled CP=1 RoPE")
        calls[2] += 1
        return _rotate(rope, t, _positions(t, freqs, cu_seqlens), _BASE)

    @wraps(original)
    def apply(*args, **kwargs):
        state = _ACTIVE.get()
        if state is None:
            return original(*args, **kwargs)
        return rotate(state, *args, **kwargs)

    apply._rlk_ascend_qk = True
    module.apply_rotary_pos_emb = apply


def bind_training_qk(layer, attention_module):
    config = layer.config
    if (
        getattr(config, "rotary_interleaved", False)
        or getattr(config, "qk_l2_norm", False)
        or getattr(config, "multi_latent_attention", False)
        or getattr(config, "fused_single_qkv_rope", False)
        or getattr(config, "rotary_base", _BASE) != _BASE
        or getattr(config, "normalization", "RMSNorm") != "RMSNorm"
    ):
        raise RuntimeError("unsupported Megatron Ascend Qwen3 QK/RoPE configuration")
    norm, rope = _ops()
    _bind_norms((layer.q_layernorm, layer.k_layernorm), norm, config.layernorm_epsilon, True)
    _install_rotary(attention_module)
    original = layer.forward

    @wraps(original)
    def forward(*args, **kwargs):
        calls = [0, 0, 0]
        token = _ACTIVE.set((rope, calls))
        try:
            result = original(*args, **kwargs)
            if calls != [1, 1, 2]:
                raise RuntimeError(f"Megatron bypassed Ascend Q/K norm or RoPE, calls={calls}")
            return result
        finally:
            _ACTIVE.reset(token)

    layer.forward = forward
