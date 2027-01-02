# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA MAGI-2 attention IO transforms (RFC #1114 row 12)."""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import (
    attention_io_transforms as triton_ops,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.attention_io_transforms import (
    NUM_MODALITIES,
    RMSNORM_EPS,
    AttentionInputTransforms,
    AttentionIOTransforms,
    _check_eps,
    _check_heads,
    _check_hidden_states,
    _normalize_linear_weight,
    _normalize_norm_weight,
    _normalize_rope,
    _validate_modality_mapping,
)

OPERATOR = "attention_io_transforms"
CONTRACT = "magi2-attention-io-transforms-v1"
_TRITON_PREFIX = "rl_engine.backends.shared.triton.model_specific.magi2.attention_io_transforms"


def _require_cuda(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device {tensor.device}")


def _require_same_device(tensors: list[tuple[str, torch.Tensor]]) -> None:
    device = tensors[0][1].device
    for name, tensor in tensors[1:]:
        if tensor.device != device:
            raise ValueError(f"{name} device {tensor.device} != {tensors[0][0]} device {device}")


class _ModalRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, modality_ids, weight, eps, out_dtype, meta=None):
        x_c = x.detach().contiguous()
        mods = modality_ids.detach().contiguous()
        w_c = weight.detach().contiguous()
        y, rstd = triton_ops.modal_rmsnorm_fwd(x_c, mods, w_c, float(eps), out_dtype)
        ctx.save_for_backward(x_c, mods, w_c, rstd)
        ctx.dx_dtype = x_c.dtype
        ctx.meta = meta
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, mods, w_c, rstd = ctx.saved_tensors
        dy = grad_y.detach().contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = triton_ops.modal_rmsnorm_bwd_dx(
                x_c,
                mods,
                w_c,
                dy,
                rstd,
                dx_dtype=ctx.dx_dtype,
            )
        dw = None
        if ctx.needs_input_grad[2]:
            dw = triton_ops.modal_rmsnorm_bwd_dw(
                x_c, mods, dy, rstd, int(w_c.shape[0]), meta=ctx.meta
            )
        record_backward(
            OPERATOR,
            kernel_id=(
                f"{_TRITON_PREFIX}._modal_rmsnorm_fwd_kernel+"
                f"{_TRITON_PREFIX}._modal_rmsnorm_bwd_dx_kernel+"
                f"{_TRITON_PREFIX}._rmsnorm_dw_chunk_kernel"
            ),
            impl="modal_rmsnorm_bias1",
            family="cuda",
        )
        return dx, None, dw, None, None, None


class _ModalLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, modality_ids, weight3d, meta=None):
        x_c = x.detach().contiguous()
        mods = modality_ids.detach().contiguous()
        w = weight3d.detach().contiguous()
        tokens = int(x_c.shape[0])
        num_modalities = int(w.shape[0])
        out_features = int(w.shape[1])
        order = None
        counts: tuple[int, ...] = ()
        grouped = True
        if tokens == 0:
            out = torch.empty((0, out_features), dtype=x_c.dtype, device=x_c.device)
        else:
            if meta is None:
                counts, grouped = triton_ops._modality_counts_and_grouped(mods, num_modalities)
            else:
                counts, grouped = meta
            out = torch.empty((tokens, out_features), dtype=x_c.dtype, device=x_c.device)
            if grouped and num_modalities == 3:
                triton_ops.bf16_det_modal_gemm(x_c, w, counts, out=out, b_t=True)
            else:
                order = None if grouped else torch.argsort(mods, stable=True)
                start = 0
                for m, count in enumerate(counts):
                    if count > 0:
                        if grouped:
                            x_m = x_c[start : start + count]
                            out_m = out[start : start + count]
                        else:
                            idx = order[start : start + count]
                            x_m = x_c.index_select(0, idx)
                            out_m = None
                        y_m = triton_ops.bf16_det_gemm(
                            x_m,
                            w[m],
                            out_dtype=x_c.dtype,
                            b_t=True,
                            out=out_m,
                        )
                        if not grouped:
                            out.index_copy_(0, idx, y_m)
                    start += count
        ctx.save_for_backward(x_c, mods, w)
        ctx.tokens = tokens
        ctx.order = order
        ctx.counts = counts
        ctx.grouped = grouped
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, mods, w = ctx.saved_tensors
        dy = grad_out.detach().contiguous()
        tokens = int(x_c.shape[0])
        num_modalities = int(w.shape[0])
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_c)
        if ctx.needs_input_grad[2]:
            dw = torch.zeros_like(w)
        if tokens > 0:
            order = ctx.order
            counts = ctx.counts
            grouped = ctx.grouped
            if grouped and num_modalities == 3:
                if dx is not None:
                    triton_ops.bf16_det_modal_gemm(dy, w, counts, out=dx, b_t=False)
                if dw is not None:
                    triton_ops.bf16_det_modal_dw(dy, x_c, counts, out=dw)
            else:
                start = 0
                for m, count in enumerate(counts):
                    if count > 0:
                        if grouped:
                            x_m = x_c[start : start + count]
                            dy_m = dy[start : start + count]
                            dx_out = dx[start : start + count] if dx is not None else None
                            dw_out = dw[m] if dw is not None else None
                        else:
                            idx = order[start : start + count]
                            x_m = x_c.index_select(0, idx)
                            dy_m = dy.index_select(0, idx)
                            dx_out = None
                            dw_out = None
                        if dx is not None:
                            dx_m = triton_ops.bf16_det_gemm(
                                dy_m, w[m], out_dtype=dx.dtype, out=dx_out
                            )
                            if not grouped:
                                dx.index_copy_(0, idx, dx_m)
                        if dw is not None:
                            dw_m = triton_ops.bf16_det_gemm(
                                dy_m, x_m, out_dtype=dw.dtype, a_t=True, out=dw_out
                            )
                            if not grouped:
                                dw[m].copy_(dw_m)
                    start += count
        record_backward(
            OPERATOR,
            kernel_id=(f"{_TRITON_PREFIX}._bf16_det_gemm_kernel"),
            impl="triton_bf16_det_gemm",
            family="cuda",
        )
        return dx, None, dw, None


class _RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rope):
        x_c = x.detach().contiguous()
        rope_c = rope.detach().contiguous()
        y = triton_ops.rope_fwd(x_c, rope_c)
        ctx.save_for_backward(x_c, rope_c)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x_c, rope_c = ctx.saved_tensors
        dy = grad_out.detach().contiguous()
        dx, drope = triton_ops.rope_bwd(x_c, rope_c, dy, need_rope_grad=ctx.needs_input_grad[1])
        record_backward(
            OPERATOR,
            kernel_id=(
                f"{_TRITON_PREFIX}._rope_fwd_kernel+"
                f"{_TRITON_PREFIX}._rope_bwd_dx_kernel+"
                f"{_TRITON_PREFIX}._rope_bwd_rope_kernel"
            ),
            impl="magi2_rope_rotate_half",
            family="cuda",
        )
        return (
            dx if ctx.needs_input_grad[0] else None,
            drope if ctx.needs_input_grad[1] else None,
        )


class _GateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out, g_logits):
        attn_c = attn_out.detach().contiguous()
        g_c = g_logits.detach().contiguous()
        out = triton_ops.gate_mul_fwd(attn_c, g_c)
        ctx.save_for_backward(attn_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        attn_c, g_c = ctx.saved_tensors
        dy = grad_out.detach().contiguous()
        dattn, dg = triton_ops.gate_mul_bwd(
            dy,
            attn_c,
            g_c,
            need_attn_grad=ctx.needs_input_grad[0],
            need_g_grad=ctx.needs_input_grad[1],
        )
        record_backward(
            OPERATOR,
            kernel_id=(
                f"{_TRITON_PREFIX}._gate_mul_fwd_kernel+" f"{_TRITON_PREFIX}._gate_mul_bwd_kernel"
            ),
            impl="magi2_attention_gate_mul",
            family="cuda",
        )
        return dattn, dg


def _modal_rmsnorm(
    x: torch.Tensor,
    mapped: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    row_mods: torch.Tensor | None = None,
    meta: tuple[tuple[int, ...], bool] | None = None,
) -> torch.Tensor:
    if x.ndim == 2:
        return _ModalRMSNormFn.apply(x, mapped, weight, eps, out_dtype, meta)
    if x.ndim == 3:
        tokens, heads, dim = (int(v) for v in x.shape)
        if row_mods is None:
            row_mods = mapped.repeat_interleave(heads).contiguous()
        rows = x.reshape(tokens * heads, dim).contiguous()
        out_rows = _ModalRMSNormFn.apply(rows, row_mods, weight, eps, out_dtype, meta)
        return out_rows.reshape(tokens, heads, dim)
    raise ValueError(f"x must be 2-D or 3-D, got shape {tuple(x.shape)}")


def _modal_linear(
    x: torch.Tensor,
    mapped: torch.Tensor,
    weight3d: torch.Tensor,
    *,
    meta: tuple[tuple[int, ...], bool] | None = None,
) -> torch.Tensor:
    return _ModalLinearFn.apply(x, mapped, weight3d, meta)


def magi2_attention_input_transforms(
    hidden_states: torch.Tensor,
    modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    pre_norm_weight: torch.Tensor,
    linear_g_weight: torch.Tensor,
    linear_qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    num_heads_q: int = 24,
    num_heads_kv: int = 24,
    head_dim: int = 128,
    eps: float = RMSNORM_EPS,
) -> AttentionInputTransforms:
    """CUDA input-side transforms: pre-norm -> QKV -> QK norm -> RoPE -> BF16 cast."""
    tokens, hidden_size = _check_hidden_states(hidden_states)
    _require_cuda(hidden_states, "hidden_states")
    _check_heads(head_dim, num_heads_q, num_heads_kv)
    _check_eps(eps)
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    _require_cuda(modality_mapping, "modality_mapping")
    _require_same_device([("hidden_states", hidden_states), ("modality_mapping", modality_mapping)])
    pre_w = _normalize_norm_weight(
        pre_norm_weight, NUM_MODALITIES, hidden_size, "pre_norm_weight"
    ).contiguous()
    g_w = _normalize_linear_weight(
        linear_g_weight,
        NUM_MODALITIES,
        hidden_size,
        "linear_g_weight",
        out_features=num_heads_q,
    ).contiguous()
    qkv_w = _normalize_linear_weight(
        linear_qkv_weight,
        NUM_MODALITIES,
        hidden_size,
        "linear_qkv_weight",
        out_features=q_size + 2 * kv_size,
    ).contiguous()
    q_w = _normalize_norm_weight(
        q_norm_weight, NUM_MODALITIES, head_dim, "q_norm_weight"
    ).contiguous()
    k_w = _normalize_norm_weight(
        k_norm_weight, NUM_MODALITIES, head_dim, "k_norm_weight"
    ).contiguous()
    _require_cuda(rope, "rope")
    rope_c = rope.contiguous()
    _normalize_rope(rope_c, tokens, head_dim)
    _require_same_device(
        [
            ("hidden_states", hidden_states),
            ("modality_mapping", modality_mapping),
            ("rope", rope_c),
            ("pre_norm_weight", pre_w),
            ("linear_g_weight", g_w),
            ("linear_qkv_weight", qkv_w),
            ("q_norm_weight", q_w),
            ("k_norm_weight", k_w),
        ]
    )
    mapped_dev = mapped.to(device=hidden_states.device)
    counts, grouped = triton_ops._modality_counts_and_grouped(mapped_dev, NUM_MODALITIES)
    meta = (counts, grouped)
    x_norm = _modal_rmsnorm(hidden_states, mapped_dev, pre_w, eps, torch.bfloat16, meta=meta)
    g_logits = _modal_linear(x_norm, mapped_dev, g_w, meta=meta)
    qkv = _modal_linear(x_norm, mapped_dev, qkv_w, meta=meta)
    q, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(tokens, num_heads_q, head_dim).contiguous()
    k = k.reshape(tokens, num_heads_kv, head_dim).contiguous()
    v = v.reshape(tokens, num_heads_kv, head_dim).contiguous()
    row_mods_q = mapped_dev.repeat_interleave(num_heads_q).contiguous()
    meta_q = (tuple(count * num_heads_q for count in counts), grouped)
    if num_heads_kv == num_heads_q:
        row_mods_k = row_mods_q
        meta_k = meta_q
    else:
        row_mods_k = mapped_dev.repeat_interleave(num_heads_kv).contiguous()
        meta_k = (tuple(count * num_heads_kv for count in counts), grouped)
    q = _modal_rmsnorm(
        q, mapped_dev, q_w, eps, torch.float32, row_mods=row_mods_q, meta=meta_q
    )
    k = _modal_rmsnorm(
        k, mapped_dev, k_w, eps, torch.float32, row_mods=row_mods_k, meta=meta_k
    )
    q = _RoPEFn.apply(q, rope_c).to(torch.bfloat16)
    k = _RoPEFn.apply(k, rope_c).to(torch.bfloat16)
    return AttentionInputTransforms(
        q=q.contiguous(), k=k.contiguous(), v=v, g_logits=g_logits.contiguous()
    )


def magi2_attention_output_transform(
    attn_out: torch.Tensor,
    g_logits: torch.Tensor,
    modality_mapping: torch.Tensor,
    linear_proj_weight: torch.Tensor,
    *,
    num_heads_q: int = 24,
    head_dim: int = 128,
) -> torch.Tensor:
    """CUDA output-side transforms: per-head sigmoid gate -> BF16 cast -> linear_proj."""
    _require_cuda(attn_out, "attn_out")
    _require_cuda(g_logits, "g_logits")
    _require_cuda(modality_mapping, "modality_mapping")
    _check_heads(head_dim, num_heads_q, num_heads_q)
    if attn_out.dtype != torch.bfloat16:
        raise TypeError(f"attn_out must be bfloat16, got {attn_out.dtype}")
    if g_logits.dtype != torch.bfloat16:
        raise TypeError(f"g_logits must be bfloat16, got {g_logits.dtype}")
    tokens = int(attn_out.shape[0])
    q_size = num_heads_q * head_dim
    if attn_out.ndim == 2:
        if attn_out.shape[1] != q_size:
            raise ValueError(
                f"flat attn_out must have shape ({tokens}, {q_size}), "
                f"got {tuple(attn_out.shape)}"
            )
        attn_3d = attn_out.reshape(tokens, num_heads_q, head_dim)
    elif attn_out.ndim == 3:
        if tuple(attn_out.shape[1:]) != (num_heads_q, head_dim):
            raise ValueError(
                f"attn_out must have shape ({tokens}, {num_heads_q}, {head_dim}), "
                f"got {tuple(attn_out.shape)}"
            )
        attn_3d = attn_out
    else:
        raise ValueError(f"attn_out must be 2-D or 3-D, got shape {tuple(attn_out.shape)}")
    if g_logits.shape != (tokens, num_heads_q):
        raise ValueError(
            f"g_logits must have shape ({tokens}, {num_heads_q}), got {tuple(g_logits.shape)}"
        )
    mapped = _validate_modality_mapping(modality_mapping, tokens)
    proj_w = _normalize_linear_weight(
        linear_proj_weight, NUM_MODALITIES, q_size, "linear_proj_weight"
    ).contiguous()
    _require_same_device(
        [
            ("attn_out", attn_out),
            ("g_logits", g_logits),
            ("modality_mapping", modality_mapping),
            ("linear_proj_weight", proj_w),
        ]
    )
    mapped_dev = mapped.to(device=attn_out.device)
    meta = triton_ops._modality_counts_and_grouped(mapped_dev, NUM_MODALITIES)
    gated = _GateMulFn.apply(attn_3d.contiguous(), g_logits.contiguous())
    mixed = gated.reshape(tokens, q_size).contiguous()
    return _modal_linear(mixed, mapped_dev, proj_w, meta=meta)


def magi2_attention_io_transforms(
    hidden_states: torch.Tensor,
    modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    attn_out: torch.Tensor,
    pre_norm_weight: torch.Tensor,
    linear_g_weight: torch.Tensor,
    linear_qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    linear_proj_weight: torch.Tensor,
    *,
    num_heads_q: int = 24,
    num_heads_kv: int = 24,
    head_dim: int = 128,
    eps: float = RMSNORM_EPS,
) -> AttentionIOTransforms:
    """Combined CUDA attention IO transforms."""
    inputs = magi2_attention_input_transforms(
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
    output = magi2_attention_output_transform(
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


__all__ = [
    "CONTRACT",
    "OPERATOR",
    "magi2_attention_input_transforms",
    "magi2_attention_io_transforms",
    "magi2_attention_output_transform",
]
