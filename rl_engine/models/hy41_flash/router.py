# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash 512-expert FP32 Sigmoid Top-16 router (RFC #1408 item 16).

Matches upstream ``HYV4FlashTopkRouter`` (Transformers #50903 ``aac86b4686cb``)
with deterministic WS1 arithmetic:
- Full-width FP32 linear projection ``[T, 3072] @ [512, 3072]^T -> [T, 512]``
  (autocast disabled, strict IEEE FP32 accumulation, no TF32/cuBLAS).
- FP32 sigmoid scores ``s = sigmoid(logits)``; selection key
  ``key = s + e_score_correction_bias`` (``bias`` participates in selection
  ONLY and never enters the normalized weight numerator).
- Deterministic Top-16 selection: descending ``key``, ties broken strictly by
  ascending expert ID.
- Unbiased normalization: ``weights = (s_selected / (sum(s_selected) + 1e-20)) * 3.998``
  with ascending-slot summation.
- Exact analytical backward for ``hidden_states`` and ``weight``; unselected
  experts and ``e_score_correction_bias`` strictly receive zero gradient.

Kept strictly isolated under ``rl_engine/models/hy41_flash/`` without modifying
DeepSeek V4/V4.1 Top-6 router or ABI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.sigmoid_router import (
    _TRITON_AVAILABLE,
    BWD_DW_KERNEL_ID,
    BWD_DX_KERNEL_ID,
    BWD_DZ_KERNEL_ID,
    LINEAR_KERNEL_ID,
    fp32_gate_dweight_triton,
    fp32_gate_linear_triton,
    sigmoid_topk_backward_dx_triton,
    sigmoid_topk_backward_dz_triton,
    sigmoid_topk_forward_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-sigmoid-top16-router-v1"
HY41_HIDDEN_SIZE = 3072
HY41_NUM_EXPERTS = 512
HY41_TOP_K = 16
HY41_ROUTED_SCALING_FACTOR = 3.998
HY41_NORM_EPS = 1e-20
HY41_ALLOWED_PROFILES = ("release", "reduced", "f4")


@dataclass(frozen=True)
class Hy41RouterConfig:
    """Typed configuration for the Hy4.1-flash sigmoid Top-K router."""

    hidden_size: int = HY41_HIDDEN_SIZE
    num_experts: int = HY41_NUM_EXPERTS
    top_k: int = HY41_TOP_K
    routed_scaling_factor: float = HY41_ROUTED_SCALING_FACTOR
    norm_topk_prob: bool = True
    norm_eps: float = HY41_NORM_EPS
    n_group: int = 1
    topk_group: int = 1
    profile: str = "release"

    def __post_init__(self) -> None:
        if self.profile not in HY41_ALLOWED_PROFILES:
            raise ValueError(
                f"profile must be one of {HY41_ALLOWED_PROFILES}, got {self.profile!r}"
            )
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {self.hidden_size}")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must lie in [1, {self.num_experts}], got {self.top_k}")
        if not (math.isfinite(self.routed_scaling_factor) and self.routed_scaling_factor > 0.0):
            raise ValueError(
                f"routed_scaling_factor must be finite and > 0, got {self.routed_scaling_factor!r}"
            )
        if not (math.isfinite(self.norm_eps) and self.norm_eps >= 0.0):
            raise ValueError(f"norm_eps must be finite and >= 0, got {self.norm_eps!r}")
        if self.n_group != 1 or self.topk_group != 1:
            raise ValueError(
                f"Hy4.1-flash router uses flat routing (n_group=1, topk_group=1), "
                f"got n_group={self.n_group}, topk_group={self.topk_group}"
            )
        if self.profile == "release":
            if self.num_experts != HY41_NUM_EXPERTS or self.top_k != HY41_TOP_K:
                raise ValueError(
                    f"profile='release' requires num_experts={HY41_NUM_EXPERTS} and "
                    f"top_k={HY41_TOP_K}, got num_experts={self.num_experts}, "
                    f"top_k={self.top_k} (use profile='f4' or 'reduced' for synthetic fixtures)"
                )
            if self.hidden_size != HY41_HIDDEN_SIZE:
                raise ValueError(
                    f"profile='release' requires hidden_size={HY41_HIDDEN_SIZE}, "
                    f"got {self.hidden_size}"
                )


def _validate_router_inputs(
    hidden_states: Tensor,
    weight: Tensor,
    e_score_correction_bias: Tensor | None,
    *,
    top_k: int,
    routed_scaling_factor: float,
    norm_eps: float,
    profile: str,
) -> None:
    if not isinstance(hidden_states, Tensor) or not isinstance(weight, Tensor):
        raise TypeError("hidden_states and weight must be torch.Tensor instances")
    if hidden_states.ndim < 2:
        raise ValueError(
            f"hidden_states must have ndim >= 2 (..., H), got {tuple(hidden_states.shape)}"
        )
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"hidden_states must be bfloat16 or float32, got {hidden_states.dtype}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D [E, H], got {tuple(weight.shape)}")
    if weight.dtype != torch.float32:
        raise TypeError(f"router weight must be float32, got {weight.dtype}")
    if weight.shape[1] != hidden_states.shape[-1]:
        raise ValueError(
            f"weight hidden dim ({weight.shape[1]}) != "
            f"hidden_states last dim ({hidden_states.shape[-1]})"
        )
    if weight.device != hidden_states.device:
        raise ValueError(f"weight is on {weight.device}, expected {hidden_states.device}")
    if e_score_correction_bias is not None:
        if not isinstance(e_score_correction_bias, Tensor):
            raise TypeError("e_score_correction_bias must be a torch.Tensor or None")
        if e_score_correction_bias.ndim != 1 or e_score_correction_bias.shape[0] != weight.shape[0]:
            raise ValueError(
                f"e_score_correction_bias shape {tuple(e_score_correction_bias.shape)} "
                f"!= ({weight.shape[0]},)"
            )
        if e_score_correction_bias.dtype != torch.float32:
            raise TypeError(
                f"e_score_correction_bias must be float32, got {e_score_correction_bias.dtype}"
            )
        if e_score_correction_bias.device != hidden_states.device:
            raise ValueError(
                f"e_score_correction_bias is on {e_score_correction_bias.device}, "
                f"expected {hidden_states.device}"
            )
    # Reuse Hy41RouterConfig for parameter and release-profile invariants.
    Hy41RouterConfig(
        hidden_size=int(hidden_states.shape[-1]),
        num_experts=int(weight.shape[0]),
        top_k=int(top_k),
        routed_scaling_factor=float(routed_scaling_factor),
        norm_eps=float(norm_eps),
        profile=profile,
    )


class _Hy41SigmoidTopkRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        top_k: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        norm_eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc = x_2d.detach().contiguous()
            wc = weight.detach().contiguous()
            bc = None if bias is None else bias.detach().contiguous()
            logits = fp32_gate_linear_triton(xc, wc)
            weights, ids = sigmoid_topk_forward_triton(
                logits,
                bc,
                top_k=top_k,
                routed_scaling_factor=routed_scaling_factor,
                norm_topk_prob=norm_topk_prob,
                norm_eps=norm_eps,
            )
        ctx.save_for_backward(xc, wc, logits, ids)
        ctx.top_k = int(top_k)
        ctx.scale = float(routed_scaling_factor)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        ctx.norm_eps = float(norm_eps)
        ctx.x_dtype = x_2d.dtype
        ctx.has_bias = bias is not None
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(ids)
        return weights, ids, logits

    @staticmethod
    def backward(ctx, d_weights: Tensor | None, _d_ids, d_logits: Tensor | None):
        xc, wc, logits, ids = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]

        dx = None
        dw = None
        db = torch.zeros(wc.shape[0], device=wc.device, dtype=torch.float32) if need_b else None

        if not (need_x or need_w):
            return dx, dw, db, None, None, None, None

        if d_weights is None and d_logits is None:
            if need_x:
                dx = torch.zeros_like(xc)
            if need_w:
                dw = torch.zeros_like(wc)
            return dx, dw, db, None, None, None, None

        t_size = xc.shape[0]
        if t_size == 0:
            if need_x:
                dx = torch.empty_like(xc)
            if need_w:
                dw = torch.zeros_like(wc)
            return dx, dw, db, None, None, None, None

        with torch.amp.autocast(device_type="cuda", enabled=False):
            launched: list[str] = []
            if d_weights is not None:
                dz_slots = sigmoid_topk_backward_dz_triton(
                    logits,
                    ids,
                    d_weights,
                    top_k=ctx.top_k,
                    routed_scaling_factor=ctx.scale,
                    norm_topk_prob=ctx.norm_topk_prob,
                    norm_eps=ctx.norm_eps,
                )
                launched.append(BWD_DZ_KERNEL_ID)
            else:
                dz_slots = torch.zeros((t_size, ctx.top_k), device=xc.device, dtype=torch.float32)

            if need_x:
                if d_logits is None:
                    dx = sigmoid_topk_backward_dx_triton(dz_slots, ids, wc, out_dtype=ctx.x_dtype)
                    launched.append(BWD_DX_KERNEL_ID)
                else:
                    # Combine sparse top-k slot gradients with optional dense d_logits.
                    dz_full = torch.zeros(
                        (t_size, wc.shape[0]), device=xc.device, dtype=torch.float32
                    )
                    dz_full.scatter_(1, ids.long(), dz_slots)
                    dz_full = dz_full + d_logits.to(torch.float32)
                    dx = fp32_gate_linear_triton(dz_full, wc.t().contiguous()).to(ctx.x_dtype)
                    launched.append(LINEAR_KERNEL_ID)

            if need_w:
                dw = fp32_gate_dweight_triton(
                    dz_slots,
                    ids,
                    xc,
                    num_experts=wc.shape[0],
                    d_logits=d_logits,
                )
                launched.append(BWD_DW_KERNEL_ID)

            if launched:
                record_backward(
                    "hy41_sigmoid_top16_router",
                    kernel_id="+".join(launched),
                    impl="exact_hy41_sigmoid_topk_router_fp32_bwd",
                    family="triton",
                )

        return dx, dw, db, None, None, None, None


def hy41_sigmoid_topk_router(
    hidden_states: Tensor,
    weight: Tensor,
    e_score_correction_bias: Tensor | None = None,
    *,
    top_k: int = HY41_TOP_K,
    routed_scaling_factor: float = HY41_ROUTED_SCALING_FACTOR,
    norm_topk_prob: bool = True,
    norm_eps: float = HY41_NORM_EPS,
    profile: str = "release",
    return_logits: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Run deterministic Hy4.1-flash FP32 Sigmoid Top-16 router on CUDA."""
    _validate_router_inputs(
        hidden_states,
        weight,
        e_score_correction_bias,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        profile=profile,
    )
    if not hidden_states.is_cuda:
        raise ValueError(f"hidden_states must be on CUDA, got {hidden_states.device}")
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for hy41_sigmoid_topk_router on CUDA")

    lead_shape = hidden_states.shape[:-1]
    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    weights_2d, ids_2d, logits_2d = _Hy41SigmoidTopkRouterFn.apply(
        x_2d,
        weight,
        e_score_correction_bias,
        int(top_k),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        float(norm_eps),
    )
    weights = weights_2d.reshape(*lead_shape, int(top_k))
    ids = ids_2d.reshape(*lead_shape, int(top_k))
    if return_logits:
        logits = logits_2d.reshape(*lead_shape, int(weight.shape[0]))
        return weights, ids, logits
    return weights, ids


def hy41_sigmoid_topk_router_reference_fp64(
    hidden_states: Tensor,
    weight: Tensor,
    e_score_correction_bias: Tensor | None = None,
    *,
    top_k: int = HY41_TOP_K,
    routed_scaling_factor: float = HY41_ROUTED_SCALING_FACTOR,
    norm_topk_prob: bool = True,
    norm_eps: float = HY41_NORM_EPS,
    profile: str = "release",
    return_logits: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Independent FP64 PyTorch golden for Hy4.1-flash Sigmoid Top-16 router."""
    _validate_router_inputs(
        hidden_states,
        weight,
        e_score_correction_bias,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        profile=profile,
    )
    lead_shape = hidden_states.shape[:-1]
    x = hidden_states.reshape(-1, hidden_states.shape[-1]).double()
    w = weight.double()
    logits = x @ w.t()
    scores = torch.sigmoid(logits)
    if e_score_correction_bias is not None:
        key = scores + e_score_correction_bias.detach().double()
    else:
        key = scores.detach()
    key = torch.where(torch.isnan(key), torch.full_like(key, float("-inf")), key)
    # Stable descending sort guarantees smaller expert ID wins ties.
    ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, : int(top_k)]
    selected_scores = scores.gather(1, ids)
    selected_scores = torch.where(
        torch.isnan(selected_scores), torch.zeros_like(selected_scores), selected_scores
    )
    if norm_topk_prob:
        denom = selected_scores.sum(dim=-1, keepdim=True) + float(norm_eps)
        weights = (selected_scores / denom) * float(routed_scaling_factor)
    else:
        weights = selected_scores * float(routed_scaling_factor)

    weights = weights.reshape(*lead_shape, int(top_k))
    ids = ids.to(torch.int32).reshape(*lead_shape, int(top_k))
    if return_logits:
        return weights, ids, logits.reshape(*lead_shape, int(weight.shape[0]))
    return weights, ids


class Hy41SigmoidTopkRouter(nn.Module):
    """Hy4.1-flash 512-expert FP32 Sigmoid Top-16 router (matches ``HYV4FlashTopkRouter``)."""

    def __init__(
        self,
        config: Hy41RouterConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = Hy41RouterConfig() if config is None else config
        self.hidden_size = self.config.hidden_size
        self.num_experts = self.config.num_experts
        self.top_k = self.config.top_k
        self.routed_scaling_factor = self.config.routed_scaling_factor
        self.norm_topk_prob = self.config.norm_topk_prob
        self.norm_eps = self.config.norm_eps
        self.profile = self.config.profile

        self.weight = nn.Parameter(
            torch.zeros(self.num_experts, self.hidden_size, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.num_experts, dtype=torch.float32, device=device),
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        return_logits: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        return hy41_sigmoid_topk_router(
            hidden_states,
            self.weight,
            self.e_score_correction_bias,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
            norm_eps=self.norm_eps,
            profile=self.profile,
            return_logits=return_logits,
        )


__all__ = [
    "CONTRACT",
    "HY41_ALLOWED_PROFILES",
    "HY41_HIDDEN_SIZE",
    "HY41_NORM_EPS",
    "HY41_NUM_EXPERTS",
    "HY41_ROUTED_SCALING_FACTOR",
    "HY41_TOP_K",
    "Hy41RouterConfig",
    "Hy41SigmoidTopkRouter",
    "hy41_sigmoid_topk_router",
    "hy41_sigmoid_topk_router_reference_fp64",
]
