# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash Gated MLA core, Interleaved MRoPE [12, 10, 10], and FP32 Sink (RFC #1408 item 10).

Qualifies and implements the Hy4.1-flash Gated MLA building blocks matching
upstream ``HYV4FlashAttention`` / ``HYV4FlashRotaryEmbedding`` (Transformers
#50903 ``aac86b4686cb`` and vLLM ``hy_v4_flash/nvidia/attention.py``):
- Dimensions: ``hidden_size = 3072``, ``q_lora_rank = 1024``, ``kv_lora_rank = 512``,
  ``qk_nope_head_dim = 192``, ``qk_rope_head_dim = 64`` (``qk_head_dim = 256``),
  ``v_head_dim = 256``, ``qk_norm = True`` (``q_a_layernorm``, ``kv_a_layernorm``,
  ``eps = 1e-5``).
- Dual layer profiles:
  - Sparse (``indexed_attention``): ``32`` heads, ``rope_theta = 1e7``.
  - Sliding-window (``sliding_attention``): ``64`` heads, ``rope_theta = 1e4``.
- Interleaved MRoPE ``[12, 10, 10]`` in FP32 (paired ``(2i, 2i+1)`` rotation).
- FP32 ``learnable_sink_param`` in softmax denominator ONLY (never value numerator).
- Elementwise ``linear_gate`` (``attn_out * sigmoid(gate)``) + deterministic ``o_proj``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE as _TREE_TRITON
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm
from rl_engine.backends.shared.triton.hy41_flash.gated_mla import (
    ATTN_BWD_DKV_KERNEL_ID,
    ATTN_BWD_DQ_KERNEL_ID,
    ATTN_BWD_DSINK_KERNEL_ID,
    GATE_MUL_BWD_KERNEL_ID,
    MROPE_KERNEL_ID,
    interleaved_mrope_triton,
    sigmoid_gate_mul_backward_triton,
    sigmoid_gate_mul_forward_triton,
    sink_attention_backward_triton,
    sink_attention_forward_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-gated-mla-core-v1"
HY41_HIDDEN_SIZE = 3072
HY41_Q_LORA_RANK = 1024
HY41_KV_LORA_RANK = 512
HY41_QK_NOPE_HEAD_DIM = 192
HY41_QK_ROPE_HEAD_DIM = 64
HY41_QK_HEAD_DIM = HY41_QK_NOPE_HEAD_DIM + HY41_QK_ROPE_HEAD_DIM
HY41_V_HEAD_DIM = 256
HY41_SPARSE_NUM_HEADS = 32
HY41_SWA_NUM_HEADS = 64
HY41_SPARSE_ROPE_THETA = 1e7
HY41_SWA_ROPE_THETA = 1e4
HY41_SWA_WINDOW_SIZE = 512
HY41_MROPE_SECTION = (12, 10, 10)
HY41_RMSNORM_EPS = 1e-5


@dataclass(frozen=True)
class Hy41GatedMLAConfig:
    """Typed layer configuration for Hy4.1-flash Gated MLA (32H sparse or 64H SWA)."""

    layer_type: str = "indexed_attention"
    hidden_size: int = HY41_HIDDEN_SIZE
    num_heads: int | None = None
    q_lora_rank: int = HY41_Q_LORA_RANK
    kv_lora_rank: int = HY41_KV_LORA_RANK
    qk_nope_head_dim: int = HY41_QK_NOPE_HEAD_DIM
    qk_rope_head_dim: int = HY41_QK_ROPE_HEAD_DIM
    v_head_dim: int = HY41_V_HEAD_DIM
    rope_theta: float | None = None
    sliding_window: int | None = None
    mrope_section: tuple[int, int, int] = HY41_MROPE_SECTION
    rms_norm_eps: float = HY41_RMSNORM_EPS
    learnable_sink_init: float = 0.0
    strict_release_profile: bool = True

    def __post_init__(self) -> None:
        if self.layer_type not in ("indexed_attention", "sliding_attention"):
            raise ValueError(
                f"layer_type must be 'indexed_attention' or 'sliding_attention', "
                f"got {self.layer_type!r}"
            )
        default_heads = (
            HY41_SPARSE_NUM_HEADS if self.layer_type == "indexed_attention" else HY41_SWA_NUM_HEADS
        )
        default_theta = (
            HY41_SPARSE_ROPE_THETA
            if self.layer_type == "indexed_attention"
            else HY41_SWA_ROPE_THETA
        )
        default_window = HY41_SWA_WINDOW_SIZE if self.layer_type == "sliding_attention" else -1
        resolved_heads = default_heads if self.num_heads is None else int(self.num_heads)
        resolved_theta = default_theta if self.rope_theta is None else float(self.rope_theta)
        resolved_window = (
            default_window if self.sliding_window is None else int(self.sliding_window)
        )
        object.__setattr__(self, "num_heads", resolved_heads)
        object.__setattr__(self, "rope_theta", resolved_theta)
        object.__setattr__(self, "sliding_window", resolved_window)

        if self.layer_type == "sliding_attention" and resolved_window <= 0:
            raise ValueError(
                f"sliding_attention requires sliding_window > 0, got {resolved_window}"
            )
        if len(self.mrope_section) != 3 or any(
            not isinstance(n, int) or n < 0 for n in self.mrope_section
        ):
            raise ValueError(f"mrope_section must be 3 non-negative ints, got {self.mrope_section}")
        if sum(self.mrope_section) * 2 != self.qk_rope_head_dim:
            raise ValueError(
                f"sum(mrope_section)*2 ({sum(self.mrope_section)*2}) != "
                f"qk_rope_head_dim ({self.qk_rope_head_dim})"
            )
        if not (math.isfinite(self.rope_theta) and self.rope_theta > 0.0):
            raise ValueError(f"rope_theta must be finite and > 0, got {self.rope_theta!r}")
        if not (math.isfinite(self.rms_norm_eps) and self.rms_norm_eps > 0.0):
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps!r}")
        if self.strict_release_profile:
            if resolved_heads != default_heads:
                raise ValueError(
                    f"layer_type={self.layer_type!r} requires num_heads={default_heads}, "
                    f"got {resolved_heads}"
                )
            if not math.isclose(resolved_theta, default_theta, rel_tol=0.0, abs_tol=0.0):
                raise ValueError(
                    f"layer_type={self.layer_type!r} requires rope_theta={default_theta}, "
                    f"got {resolved_theta}"
                )
            if self.layer_type == "sliding_attention" and resolved_window != HY41_SWA_WINDOW_SIZE:
                raise ValueError(
                    f"layer_type='sliding_attention' requires "
                    f"sliding_window={HY41_SWA_WINDOW_SIZE}, got {resolved_window}"
                )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def scaling(self) -> float:
        return self.qk_head_dim ** (-0.5)


def compute_interleaved_mrope_cos_sin(
    position_ids: Tensor,
    *,
    rope_dim: int = HY41_QK_ROPE_HEAD_DIM,
    rope_theta: float = HY41_SPARSE_ROPE_THETA,
    mrope_section: tuple[int, int, int] = HY41_MROPE_SECTION,
) -> tuple[Tensor, Tensor]:
    """Compute FP32 ``(cos_half, sin_half)`` of shape ``[B, S, rope_dim // 2]``.

    Accepts either 2-D text positions ``[B, S]`` (replicated across T/H/W) or
    3-D multimodal MRoPE positions ``[3, B, S]`` with interleaved layout
    ``[12, 10, 10]`` matching ``HYV4FlashRotaryEmbedding.recomposition_frequencies``.
    """
    if len(mrope_section) != 3 or sum(mrope_section) * 2 != rope_dim:
        raise ValueError(f"mrope_section={mrope_section} incompatible with rope_dim={rope_dim}")
    if position_ids.ndim == 2:
        pos3 = position_ids.unsqueeze(0).expand(3, -1, -1)
    elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
        pos3 = position_ids
    else:
        raise ValueError(
            f"position_ids must be [B, S] or [3, B, S], got {tuple(position_ids.shape)}"
        )
    with torch.amp.autocast(device_type=position_ids.device.type, enabled=False):
        inv_freq = 1.0 / (
            float(rope_theta)
            ** (
                torch.arange(0, rope_dim, 2, device=position_ids.device, dtype=torch.float32)
                / float(rope_dim)
            )
        )
        freqs = pos3[..., None].to(torch.float32) * inv_freq
        cos_all = torch.cos(freqs)
        sin_all = torch.sin(freqs)
        cos_thw = cos_all[0].clone()
        sin_thw = sin_all[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            length = mrope_section[axis] * 3
            idx = slice(offset, length, 3)
            cos_thw[..., idx] = cos_all[axis, ..., idx]
            sin_thw[..., idx] = sin_all[axis, ..., idx]
    return cos_thw.contiguous(), sin_thw.contiguous()


class _Hy41InterleavedMRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, cos_half: Tensor, sin_half: Tensor) -> Tensor:
        ctx.save_for_backward(cos_half, sin_half)
        return interleaved_mrope_triton(x, cos_half, sin_half, inverse=False)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos_half, sin_half = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            dx = interleaved_mrope_triton(grad_out, cos_half, sin_half, inverse=True)
            if grad_out.numel() > 0:
                record_backward(
                    "hy41_interleaved_mrope",
                    kernel_id=MROPE_KERNEL_ID,
                    impl="exact_hy41_interleaved_mrope_bwd",
                    family="triton",
                )
        return dx, None, None


def apply_hy41_interleaved_mrope(
    x: Tensor,
    cos_half: Tensor,
    sin_half: Tensor,
) -> Tensor:
    """Apply deterministic FP32 interleaved MRoPE to ``[B, H, S, D_rope]`` on CUDA."""
    if not x.is_cuda:
        raise ValueError(f"x must be on CUDA, got {x.device}")
    if x.ndim != 4:
        raise ValueError(f"x must be 4-D [B, H, S, D_rope], got {tuple(x.shape)}")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"rope head dim must be even, got {x.shape[-1]}")
    if cos_half.shape != (x.shape[0], x.shape[2], x.shape[-1] // 2):
        want = (x.shape[0], x.shape[2], x.shape[-1] // 2)
        raise ValueError(f"cos_half shape {tuple(cos_half.shape)} != {want}")
    if sin_half.shape != cos_half.shape:
        raise ValueError(f"sin_half shape {tuple(sin_half.shape)} != {tuple(cos_half.shape)}")
    return _Hy41InterleavedMRoPEFn.apply(x, cos_half, sin_half)


class _Hy41SinkAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sinks: Tensor,
        scale: float,
        window_size: int,
        q_offset: int,
    ) -> tuple[Tensor, Tensor]:
        out, lse = sink_attention_forward_triton(
            q, k, v, sinks, scale=scale, window_size=window_size, q_offset=q_offset
        )
        ctx.save_for_backward(q, k, v, sinks, out, lse)
        ctx.scale = float(scale)
        ctx.window_size = int(window_size)
        ctx.q_offset = int(q_offset)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: Tensor | None, _grad_lse):
        q, k, v, sinks, out, lse = ctx.saved_tensors
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_dsink = ctx.needs_input_grad[3]
        if grad_out is None or not (need_dq or need_dk or need_dv or need_dsink):
            return None, None, None, None, None, None, None
        dq, dk, dv, dsink = sink_attention_backward_triton(
            q,
            k,
            v,
            sinks,
            out,
            lse,
            grad_out,
            scale=ctx.scale,
            window_size=ctx.window_size,
            q_offset=ctx.q_offset,
            need_dq=need_dq,
            need_dkv=(need_dk or need_dv),
            need_dsink=need_dsink,
        )
        b_size, h_size, s_q = q.shape[:3]
        s_k = k.shape[2]
        launched = []
        if need_dq and b_size > 0 and h_size > 0 and s_q > 0:
            launched.append(ATTN_BWD_DQ_KERNEL_ID)
        if (need_dk or need_dv) and b_size > 0 and h_size > 0 and s_k > 0 and s_q > 0:
            launched.append(ATTN_BWD_DKV_KERNEL_ID)
        if need_dsink and b_size > 0 and h_size > 0 and s_q > 0:
            launched.append(ATTN_BWD_DSINK_KERNEL_ID)
        if launched:
            record_backward(
                "hy41_sink_attention",
                kernel_id="+".join(launched),
                impl="exact_hy41_sink_attn_atomic_free_bwd",
                family="triton",
            )
        return dq, (dk if need_dk else None), (dv if need_dv else None), dsink, None, None, None


def hy41_sink_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    scale: float | None = None,
    window_size: int = -1,
    q_offset: int = 0,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Deterministic causal/windowed attention with FP32 learnable sink (denominator only)."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda and sinks.is_cuda):
        raise ValueError("q, k, v, and sinks must be on CUDA")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4-D [B, H, S, D]")
    if q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3] or q.shape[3] != k.shape[3]:
        raise ValueError(
            f"incompatible shapes q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if sinks.ndim != 1 or sinks.shape[0] != q.shape[1]:
        raise ValueError(f"sinks must have shape ({q.shape[1]},), got {tuple(sinks.shape)}")
    if sinks.dtype != torch.float32:
        raise TypeError(f"learnable_sink_param must be float32, got {sinks.dtype}")
    if q.dtype not in (torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(
            f"q, k, v must share bfloat16 or float32 dtype, got {q.dtype}/{k.dtype}/{v.dtype}"
        )
    resolved_scale = q.shape[-1] ** (-0.5) if scale is None else float(scale)
    out, lse = _Hy41SinkAttentionFn.apply(
        q, k, v, sinks, resolved_scale, int(window_size), int(q_offset)
    )
    return (out, lse) if return_lse else out


class _Hy41SigmoidGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gate: Tensor) -> Tensor:
        ctx.save_for_backward(x, gate)
        return sigmoid_gate_mul_forward_triton(x, gate)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, gate = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_g = ctx.needs_input_grad[1]
        dx, dg = sigmoid_gate_mul_backward_triton(x, gate, grad_out, need_x=need_x, need_g=need_g)
        if x.numel() > 0 and (need_x or need_g):
            record_backward(
                "hy41_sigmoid_gate_mul",
                kernel_id=GATE_MUL_BWD_KERNEL_ID,
                impl="exact_hy41_sigmoid_gate_mul_bwd",
                family="triton",
            )
        return dx, dg


def hy41_sigmoid_gate_mul(attn_out: Tensor, gate: Tensor) -> Tensor:
    """Deterministic elementwise ``attn_out * sigmoid(gate)``."""
    if attn_out.shape != gate.shape:
        raise ValueError(
            f"attn_out shape {tuple(attn_out.shape)} != gate shape {tuple(gate.shape)}"
        )
    if attn_out.dtype != gate.dtype or attn_out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(
            f"attn_out and gate must match bfloat16/float32, got {attn_out.dtype}/{gate.dtype}"
        )
    return _Hy41SigmoidGateMulFn.apply(attn_out, gate)


def _sm90_det_gemm_ready(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    if det_gemm_backend() == "cublaslt_nosplitk":
        return True
    marker = getattr(_C, "det_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _safe_tree_gemm(a: Tensor, b: Tensor) -> Tensor:
    """Chunk rows so ``_det_gemm_tree_reduce_kernel`` stays within CUDA ``gridY <= 65535``."""
    m_size, n_size = a.shape[0], b.shape[1]
    max_elems = 32768 * 256  # stays well below 65535 blocks of 256
    if m_size * n_size <= max_elems or n_size == 0:
        return _triton_tree_gemm(a, b)
    chunk_m = max(1, max_elems // n_size)
    parts = [
        _triton_tree_gemm(a[s : s + chunk_m].contiguous(), b) for s in range(0, m_size, chunk_m)
    ]
    return torch.cat(parts, dim=0)


class _DetLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: Tensor, weight: Tensor, use_sm90: bool) -> Tensor:
        xc = x_2d.detach().contiguous()
        wc = weight.detach().contiguous()
        out = det_gemm_linear(xc, wc) if use_sm90 else _safe_tree_gemm(xc, wc.t().contiguous())
        ctx.save_for_backward(xc, wc)
        ctx.use_sm90 = bool(use_sm90)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        xc, wc = ctx.saved_tensors
        dy = grad_out.to(xc.dtype).contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = det_gemm_linear_input_gradient(dy, wc) if ctx.use_sm90 else _safe_tree_gemm(dy, wc)
        if ctx.needs_input_grad[1]:
            dw = (
                det_gemm_linear_weight_gradient(xc, dy)
                if ctx.use_sm90
                else _safe_tree_gemm(dy.t().contiguous(), xc)
            )
        return dx, dw, None


def _det_linear(x: Tensor, weight: Tensor) -> Tensor:
    use_sm90 = _sm90_det_gemm_ready(x.device)
    if not use_sm90 and not _TREE_TRITON:
        raise RuntimeError("Deterministic linear requires SM90 det_gemm or Triton K-tree GEMM")
    lead = x.shape[:-1]
    out_2d = _DetLinearFn.apply(x.reshape(-1, x.shape[-1]), weight, use_sm90)
    return out_2d.reshape(*lead, weight.shape[0])


def hy41_sink_attention_reference_fp64(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    scale: float | None = None,
    window_size: int = -1,
    q_offset: int = 0,
    include_sink_as_value: bool = False,
) -> tuple[Tensor, Tensor]:
    """Independent FP64 golden for causal/windowed attention with learnable sink.

    Setting ``include_sink_as_value=True`` is ONLY for negative-control testing
    to prove that the real kernel never lets sink leak into the value numerator.
    """
    b_size, h_size, s_q, d_qk = q.shape
    s_k = k.shape[2]
    resolved_scale = d_qk ** (-0.5) if scale is None else float(scale)
    qd = q.double()
    kd = k.double()
    vd = v.double()
    sd = sinks.double().reshape(1, h_size, 1, 1).expand(b_size, h_size, s_q, 1)

    scores = torch.matmul(qd, kd.transpose(-1, -2)) * resolved_scale
    q_pos = torch.arange(s_q, device=q.device) + int(q_offset)
    k_pos = torch.arange(s_k, device=q.device)
    valid = k_pos[None, :] <= q_pos[:, None]
    if window_size > 0:
        valid = valid & (k_pos[None, :] >= (q_pos[:, None] - (window_size - 1)))
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))

    logits_with_sink = torch.cat([scores, sd], dim=-1)
    lse = torch.logsumexp(logits_with_sink, dim=-1)
    probs_all = torch.softmax(logits_with_sink, dim=-1)
    probs = probs_all[..., :-1]
    out = torch.matmul(probs, vd)
    if include_sink_as_value:
        out = out + probs_all[..., -1:] * torch.ones(
            (b_size, h_size, s_q, vd.shape[-1]), device=q.device, dtype=torch.float64
        )
    return out, lse


class Hy41GatedMLACore(nn.Module):
    """Deterministic Hy4.1-flash Gated MLA module supporting 32H (1e7) and 64H (1e4)."""

    def __init__(
        self,
        config: Hy41GatedMLAConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = Hy41GatedMLAConfig() if config is None else config
        cfg = self.config
        self.num_heads = int(cfg.num_heads)
        self.hidden_size = cfg.hidden_size
        self.q_lora_rank = cfg.q_lora_rank
        self.kv_lora_rank = cfg.kv_lora_rank
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.qk_head_dim = cfg.qk_head_dim
        self.v_head_dim = cfg.v_head_dim
        self.scaling = cfg.scaling

        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.q_a_proj_weight = nn.Parameter(torch.empty(self.q_lora_rank, self.hidden_size, **bf16))
        self.q_a_layernorm_weight = nn.Parameter(torch.ones(self.q_lora_rank, **bf16))
        self.q_b_proj_weight = nn.Parameter(
            torch.empty(self.num_heads * self.qk_head_dim, self.q_lora_rank, **bf16)
        )
        self.kv_a_proj_with_mqa_weight = nn.Parameter(
            torch.empty(self.kv_lora_rank + self.qk_rope_head_dim, self.hidden_size, **bf16)
        )
        self.kv_a_layernorm_weight = nn.Parameter(torch.ones(self.kv_lora_rank, **bf16))
        self.kv_b_proj_weight = nn.Parameter(
            torch.empty(
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                self.kv_lora_rank,
                **bf16,
            )
        )
        self.linear_gate_weight = nn.Parameter(
            torch.empty(self.num_heads * self.v_head_dim, self.hidden_size, **bf16)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.num_heads * self.v_head_dim, **bf16)
        )
        self.learnable_sink_param = nn.Parameter(
            torch.full(
                (self.num_heads,),
                float(cfg.learnable_sink_init),
                dtype=torch.float32,
                device=device,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for p in (
                self.q_a_proj_weight,
                self.q_b_proj_weight,
                self.kv_a_proj_with_mqa_weight,
                self.kv_b_proj_weight,
                self.linear_gate_weight,
                self.o_proj_weight,
            ):
                p.normal_(0.0, 1.0 / math.sqrt(p.shape[1]))
            self.q_a_layernorm_weight.fill_(1.0)
            self.kv_a_layernorm_weight.fill_(1.0)
            self.learnable_sink_param.fill_(float(self.config.learnable_sink_init))

    def _rmsnorm(self, x: Tensor, weight: Tensor) -> Tensor:
        lead = x.shape[:-1]
        y_2d = RMSNormCuda.apply(
            x.reshape(-1, x.shape[-1]).contiguous(),
            weight.contiguous(),
            None,
            float(self.config.rms_norm_eps),
        )
        return y_2d.reshape(*lead, x.shape[-1])

    def forward(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        *,
        window_size: int | None = None,
    ) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                f"hidden_states must be 3-D [B, S, H], got {tuple(hidden_states.shape)}"
            )
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(f"hidden_states must be bfloat16, got {hidden_states.dtype}")
        resolved_window = (
            int(self.config.sliding_window) if window_size is None else int(window_size)
        )
        b_size, seq_len, _ = hidden_states.shape

        gate_states = _det_linear(hidden_states, self.linear_gate_weight).view(
            b_size, seq_len, self.num_heads, self.v_head_dim
        )
        q_c = self._rmsnorm(
            _det_linear(hidden_states, self.q_a_proj_weight), self.q_a_layernorm_weight
        )
        q = (
            _det_linear(q_c, self.q_b_proj_weight)
            .view(b_size, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        kv_a = _det_linear(hidden_states, self.kv_a_proj_with_mqa_weight)
        kv_c_raw, k_rope_raw = torch.split(kv_a, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c = self._rmsnorm(kv_c_raw, self.kv_a_layernorm_weight)
        k_rope_shared = k_rope_raw.view(b_size, 1, seq_len, self.qk_rope_head_dim)

        cos_half, sin_half = compute_interleaved_mrope_cos_sin(
            position_ids,
            rope_dim=self.qk_rope_head_dim,
            rope_theta=float(self.config.rope_theta),
            mrope_section=self.config.mrope_section,
        )
        q_rope = apply_hy41_interleaved_mrope(q_rope, cos_half, sin_half)
        k_rope_shared = apply_hy41_interleaved_mrope(k_rope_shared, cos_half, sin_half)

        kv_b = (
            _det_linear(kv_c, self.kv_b_proj_weight)
            .view(b_size, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v_states = torch.split(kv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rope = k_rope_shared.expand(-1, self.num_heads, -1, -1)

        q_full = torch.cat([q_nope, q_rope], dim=-1)
        k_full = torch.cat([k_nope, k_rope], dim=-1)

        attn_out = hy41_sink_attention(
            q_full,
            k_full,
            v_states,
            self.learnable_sink_param,
            scale=self.scaling,
            window_size=resolved_window,
        )
        attn_out = attn_out.transpose(1, 2).contiguous()
        gated = hy41_sigmoid_gate_mul(attn_out, gate_states).reshape(
            b_size, seq_len, self.num_heads * self.v_head_dim
        )
        return _det_linear(gated, self.o_proj_weight)

    def forward_reference_fp64(
        self,
        hidden_states: Tensor,
        position_ids: Tensor,
        *,
        window_size: int | None = None,
    ) -> Tensor:
        """Independent FP64 PyTorch golden for the full Gated MLA module."""
        resolved_window = (
            int(self.config.sliding_window) if window_size is None else int(window_size)
        )
        b_size, seq_len, _ = hidden_states.shape
        x = hidden_states.double()
        eps = float(self.config.rms_norm_eps)

        def _rms(t: Tensor, w: Tensor) -> Tensor:
            rstd = torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps)
            return t * rstd * w.double()

        gate = F.linear(x, self.linear_gate_weight.double()).view(
            b_size, seq_len, self.num_heads, self.v_head_dim
        )
        q_c = _rms(F.linear(x, self.q_a_proj_weight.double()), self.q_a_layernorm_weight)
        q = (
            F.linear(q_c, self.q_b_proj_weight.double())
            .view(b_size, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        kv_a = F.linear(x, self.kv_a_proj_with_mqa_weight.double())
        kv_c_raw, k_rope_raw = torch.split(kv_a, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c = _rms(kv_c_raw, self.kv_a_layernorm_weight)
        k_rope_shared = k_rope_raw.view(b_size, 1, seq_len, self.qk_rope_head_dim)

        cos_h, sin_h = compute_interleaved_mrope_cos_sin(
            position_ids,
            rope_dim=self.qk_rope_head_dim,
            rope_theta=float(self.config.rope_theta),
            mrope_section=self.config.mrope_section,
        )
        cos_d = cos_h.double().unsqueeze(1)
        sin_d = sin_h.double().unsqueeze(1)

        def _rot(t: Tensor) -> Tensor:
            ev, od = t[..., 0::2], t[..., 1::2]
            return torch.stack([ev * cos_d - od * sin_d, od * cos_d + ev * sin_d], dim=-1).flatten(
                -2
            )

        q_full = torch.cat([q_nope, _rot(q_rope)], dim=-1)
        k_rope = _rot(k_rope_shared).expand(-1, self.num_heads, -1, -1)
        kv_b = (
            F.linear(kv_c, self.kv_b_proj_weight.double())
            .view(b_size, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v_states = torch.split(kv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_full = torch.cat([k_nope, k_rope], dim=-1)

        attn_out, _ = hy41_sink_attention_reference_fp64(
            q_full,
            k_full,
            v_states,
            self.learnable_sink_param,
            scale=self.scaling,
            window_size=resolved_window,
        )
        attn_out = attn_out.transpose(1, 2)
        gated = (attn_out * torch.sigmoid(gate)).reshape(
            b_size, seq_len, self.num_heads * self.v_head_dim
        )
        return F.linear(gated, self.o_proj_weight.double())


__all__ = [
    "CONTRACT",
    "HY41_HIDDEN_SIZE",
    "HY41_KV_LORA_RANK",
    "HY41_MROPE_SECTION",
    "HY41_QK_HEAD_DIM",
    "HY41_QK_NOPE_HEAD_DIM",
    "HY41_QK_ROPE_HEAD_DIM",
    "HY41_Q_LORA_RANK",
    "HY41_RMSNORM_EPS",
    "HY41_SPARSE_NUM_HEADS",
    "HY41_SPARSE_ROPE_THETA",
    "HY41_SWA_NUM_HEADS",
    "HY41_SWA_ROPE_THETA",
    "HY41_SWA_WINDOW_SIZE",
    "HY41_V_HEAD_DIM",
    "Hy41GatedMLAConfig",
    "Hy41GatedMLACore",
    "apply_hy41_interleaved_mrope",
    "compute_interleaved_mrope_cos_sin",
    "hy41_sigmoid_gate_mul",
    "hy41_sink_attention",
    "hy41_sink_attention_reference_fp64",
]
