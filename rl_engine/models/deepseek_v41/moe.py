# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 MoE: DSv4's (``Dsv4MoE``: router, MXFP4 routed experts, EP) with 384 experts, no
hash layers, and a BF16 shared expert (D12)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.kernels.ops.cuda.matmul.bf16_linear import Bf16Linear

SWIGLU_LIMIT = 10.0

__all__ = [
    "SWIGLU_LIMIT",
    "Bf16SharedExpert",
    "forward_moe_vl",
    "route_topk_vl_cuda",
    "route_topk_vl_reference",
]


def route_topk_vl_reference(
    logits: Tensor,
    bias: Tensor,
    bias_vl: Tensor,
    image_mask: Tensor,
    routed_scaling_factor: float,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch golden for DSv4.1 VL routing (``bias_vl`` on image positions, ``bias`` on text).

    Mirrors official ``Gate.forward`` (``bias = where(image_mask, bias_vl, bias)``) and
    ``#912`` ``rl_engine.reference.moe.dsv41_router_vl.route_topk_vl``.
    """
    from rl_engine.kernels.ops.pytorch.router.dsv4_router import route_topk

    if (
        image_mask.ndim != 1
        or image_mask.shape[0] != logits.shape[0]
        or image_mask.dtype != torch.bool
    ):
        raise ValueError(
            f"image_mask must be bool [{logits.shape[0]}], "
            f"got {image_mask.dtype} {tuple(image_mask.shape)}"
        )
    b_txt = bias.to(torch.float32)
    b_vl = bias_vl.to(torch.float32)
    rows = logits.shape[0]
    w_out = torch.empty((rows, 6), dtype=torch.float32, device=logits.device)
    id_out = torch.empty((rows, 6), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return w_out, id_out
    txt_idx = torch.nonzero(~image_mask, as_tuple=False).flatten()
    img_idx = torch.nonzero(image_mask, as_tuple=False).flatten()
    if txt_idx.numel():
        w_t, i_t = route_topk(logits.index_select(0, txt_idx), b_txt, routed_scaling_factor)
        w_out.index_copy_(0, txt_idx, w_t)
        id_out.index_copy_(0, txt_idx, i_t)
    if img_idx.numel():
        w_i, i_i = route_topk(logits.index_select(0, img_idx), b_vl, routed_scaling_factor)
        w_out.index_copy_(0, img_idx, w_i)
        id_out.index_copy_(0, img_idx, i_i)
    return w_out, id_out


def route_topk_vl_cuda(
    logits: Tensor,
    bias: Tensor,
    bias_vl: Tensor | None,
    image_mask: Tensor | None,
    routed_scaling_factor: float,
) -> tuple[Tensor, Tensor]:
    """CUDA top-6 router with per-token ``bias_vl`` on image positions.

    When ``image_mask is None`` or ``bias_vl is None``, delegates directly to
    :func:`route_topk_cuda` with zero overhead (100% ``#867`` text bytes). When active, runs
    the exact warp-per-token ``dsv4_router_topk`` CUDA kernel on text rows with ``bias`` and
    image rows with ``bias_vl`` (bit-identical to per-token bias selection).
    """
    from rl_engine.kernels.ops.cuda.router import route_topk_cuda

    if image_mask is None or bias_vl is None:
        return route_topk_cuda(logits, bias, routed_scaling_factor)
    if (
        image_mask.ndim != 1
        or image_mask.shape[0] != logits.shape[0]
        or image_mask.dtype != torch.bool
    ):
        raise ValueError(
            f"image_mask must be bool [{logits.shape[0]}], "
            f"got {image_mask.dtype} {tuple(image_mask.shape)}"
        )
    rows = logits.shape[0]
    if rows == 0:
        return route_topk_cuda(logits, bias, routed_scaling_factor)
    img_idx = torch.nonzero(image_mask, as_tuple=False).flatten()
    if img_idx.numel() == 0:
        return route_topk_cuda(logits, bias, routed_scaling_factor)
    if img_idx.numel() == rows:
        return route_topk_cuda(logits, bias_vl, routed_scaling_factor)
    txt_idx = torch.nonzero(~image_mask, as_tuple=False).flatten()
    w_out = torch.empty((rows, 6), dtype=torch.float32, device=logits.device)
    id_out = torch.empty((rows, 6), dtype=torch.int32, device=logits.device)
    w_t, i_t = route_topk_cuda(logits.index_select(0, txt_idx), bias, routed_scaling_factor)
    w_i, i_i = route_topk_cuda(logits.index_select(0, img_idx), bias_vl, routed_scaling_factor)
    w_out.index_copy_(0, txt_idx, w_t)
    id_out.index_copy_(0, txt_idx, i_t)
    w_out.index_copy_(0, img_idx, w_i)
    id_out.index_copy_(0, img_idx, i_i)
    return w_out, id_out


class _MoEVLBlockFn(torch.autograd.Function):
    """Whole-block MoE autograd with ``bias_vl`` routing on image positions."""

    @staticmethod
    def forward(ctx, x, image_mask, bias_vl, moe, *lora_params):
        from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, combine_cuda
        from rl_engine.models.deepseek_v4.router import gate_logits

        r = moe.router
        logits = gate_logits(x, r.gate_weight)
        weights, ids = route_topk_vl_cuda(
            logits, r.bias, bias_vl, image_mask, r.routed_scaling_factor
        )
        plan = build_plan_cuda(ids, moe.num_experts)
        y_rows, state = moe.routed_rows(x, weights, plan)
        shared, shared_saved = (None, None)
        if moe._shared is not None:
            shared, shared_saved = moe.shared_forward(x)
        out = combine_cuda(y_rows, plan, shared, None)
        need = ctx.needs_input_grad[0] or any(ctx.needs_input_grad[4:])
        if need:
            ctx.moe, ctx.plan, ctx.state, ctx.shared_saved = moe, plan, state, shared_saved
            ctx.save_for_backward(logits, ids)
            ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        from rl_engine.kernels.ops.cuda.moe import dispatch_backward_cuda
        from rl_engine.kernels.ops.cuda.router import route_backward_dx_cuda
        from rl_engine.kernels.ops.pytorch.moe.route_plan import weights_backward

        n_params = len(ctx.needs_input_grad) - 4
        if not ctx.needs_input_grad[0] and not any(ctx.needs_input_grad[4:]):
            return (None, None, None, None) + (None,) * n_params
        moe, plan = ctx.moe, ctx.plan
        logits, ids = ctx.saved_tensors
        dout = dout.to(torch.bfloat16).contiguous()
        dy_rows = dout.index_select(0, plan.token)
        grads: dict = {}
        dx_tokens = None
        if len(ctx.state) == 3:
            dx_rows, dp_s, dx_tokens = moe.routed_lora_backward(dy_rows, ctx.state, grads)
        else:
            dx_rows, dp_s = moe.routed_backward(dy_rows, ctx.state)
        dx_shared = None
        if moe._shared is not None:
            dx_shared = moe.shared_backward(dout, ctx.shared_saved, grads)
        dx = dispatch_backward_cuda(dx_rows, plan, dx_shared)
        r = moe.router
        dx_router = route_backward_dx_cuda(
            logits,
            ids,
            weights_backward(dp_s, plan),
            r.gate_weight,
            r.routed_scaling_factor,
            torch.float32,
        )
        dx = dx + dx_router
        if dx_tokens is not None:
            dx = dx + dx_tokens
        dx = dx.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        lora_grads = []
        if moe.lora is not None:
            for name, ad in moe.lora.adapters():
                if name not in grads:
                    grads[name] = (torch.zeros_like(ad.a), torch.zeros_like(ad.b))
                da, db = grads[name]
                lora_grads += [da.to(ad.a.dtype), db.to(ad.b.dtype)]
        return (dx, None, None, None, *lora_grads)


def forward_moe_vl(
    moe, x: Tensor, image_mask: Tensor | None = None, bias_vl: Tensor | None = None
) -> Tensor:
    """Run ``moe`` with ``bias_vl`` on image positions when enabled, else exact ``#867`` path."""
    if image_mask is None or bias_vl is None:
        return moe.forward(x, None, None)
    return _MoEVLBlockFn.apply(x.contiguous(), image_mask, bias_vl, moe, *moe.lora_params())


class Bf16SharedExpert:
    """``fc2(clamp_swiglu(fc1(x)))`` on BF16 GEMMs (the checkpoint's MXFP8 weights
    dequantized, D12). ``fc1`` = ``[w1 (gate); w3 (up)]`` ``[2F, H]``, ``fc2`` ``[H, F]``.
    The SwiGLU is the DSv4 kernel's BF16 output (its FP8 copy is unused)."""

    backward = "bf16"

    def __init__(self, fc1: Bf16Linear, fc2: Bf16Linear, swiglu_limit: float = SWIGLU_LIMIT):
        from rl_engine.kernels.ops.cuda.activation import silu_and_mul_clamp as swiglu

        self.fc1, self.fc2 = fc1, fc2
        self.swiglu_limit = float(swiglu_limit)
        self._swiglu = swiglu
        swiglu._extension()  # fail closed

    def forward(self, x: Tensor, _weights: Any = None) -> tuple[Tensor, dict]:
        z = self.fc1(x.contiguous())
        if not z.shape[0]:
            return torch.empty(0, self.fc2.out_features, device=x.device, dtype=torch.bfloat16), {
                "z": z
            }
        _, _, h = self._swiglu.silu_and_mul_clamp_quant_cuda(z, self.swiglu_limit, return_h=True)
        return self.fc2(h), {"z": z}

    def backward_dx(self, dy: Tensor, saved: dict) -> Tensor:
        dy = dy.to(torch.bfloat16).contiguous()
        if not dy.shape[0]:
            return torch.empty(0, self.fc1.in_features, device=dy.device, dtype=torch.float32)
        dh = self.fc2.backward_dx(dy)
        dz = self._swiglu.silu_and_mul_clamp_backward_cuda(dh, saved["z"], self.swiglu_limit)
        return self.fc1.backward_dx(dz).float()
