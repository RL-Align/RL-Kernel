# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 Pro MoE FFN on CUDA (RFC #1015 rows 18-20), forward and backward.

``moe_strict(x, weights)`` computes, for blocks 1..28 of the Pro backbones::

    pre      = bf16(x @ proj^T)                         grouped GEMM, one dense group
    features = gelu(pre)                                ATen exact GELU, BF16
    logits   = fp32(features @ gate^T)                  FP32 output, no cast
    routing  = route(logits, expert_bias, 8)            row 18 (or R3 replay of given ids)
    plan     = counting sort of (token, slot) by expert row 19 (moe_route_plan)
    values   = experts(x, plan)                         row 20, per-expert LoRA optional
    out      = combine(values, routing.weights, plan)   row 19, FP32 fma in slot order

Every operator has a fixed reduction order that does not depend on the batch, the
token order or the load of other experts (forward and dX). Weight gradients reduce
one expert's rows in plan order (expert, token, slot), with no atomics.

Arms (``arm``): ``"recompute"`` selects experts from the logits; ``"replay"`` (R3)
takes recorded ids and recomputes only the weights. The arm, the implementation ids
and the routing provenance are returned in :class:`MoEProvenance`.

GEMMs are not byte-equal to cuBLAS (the golden's ``torch.matmul``); they are
pinned-tile Triton MMAs with FP32 accumulation (``grouped_gelu_gemm``). The
selection and combine kernels are byte-equal to their goldens.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch
from torch import Tensor

from rl_engine.backends.shared.triton.moe import grouped_gelu_gemm as gg
from rl_engine.kernels.ops.cuda.moe import vidu_moe as vm
from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
from rl_engine.kernels.ops.pytorch.moe.route_plan import RoutePlan
from rl_engine.reference.vidu_s3.ops import ExpertLoRA

GEMM_IMPL_ID = f"triton:grouped_gelu_gemm:{gg.ARITHMETIC_CONTRACT}"
PLAN_IMPL_ID = "cuda:moe_route_plan:v2(stable-counting-sort,any-top-k)"


@dataclass
class MoEWeights:
    """One MoE FFN in the logical single-device layout (``loader.load_block`` keys)."""

    proj: Tensor  # bf16 [H, H] (Linear: [out, in])
    gate: Tensor  # bf16 [E, H]
    expert_bias: Tensor  # fp32 [E]
    fc1: Tensor  # bf16 [E, H, F]  ([E, in, out])
    fc2: Tensor  # bf16 [E, F, H]
    top_k: int = 8
    lora: ExpertLoRA | None = None

    @classmethod
    def from_block(cls, block: dict[str, Tensor], prefix: str = "x_mlp.", top_k: int = 8):
        return cls(
            proj=block[prefix + "router.proj.weight"],
            gate=block[prefix + "router.gate.weight"],
            expert_bias=block[prefix + "router.expert_bias"],
            fc1=block[prefix + "experts.linear_fc1.weight"],
            fc2=block[prefix + "experts.linear_fc2.weight"],
            top_k=top_k,
        )


@dataclass
class MoEProvenance:
    arm: str
    ids: Tensor  # int64 [T, K], slot order
    weights: Tensor  # fp32 [T, K]
    margin: Tensor | None  # fp32 [T]: key_K - key_{K+1}; None for replay
    expert_offsets: Tensor  # int32 [E + 1]
    impl: dict[str, str] = field(default_factory=dict)
    logits: Tensor | None = None  # fp32 [T, E], detached

    def digest(self) -> dict[str, str]:
        def sha(t: Tensor) -> str:
            return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

        return {"ids": sha(self.ids), "weights": sha(self.weights), "arm": self.arm}


def _dense(x: Tensor, weight: Tensor, **kw) -> Tensor:
    return gg.grouped_gemm(x, weight[None], None, x.shape[0], weight_layout="nk", **kw)


class _RouterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj, gate, expert_bias, top_k, replay_ids):
        features, pre = _dense(x, proj, activation="gelu", save_pre=True)
        logits = _dense(features, gate, out_dtype=torch.float32)
        if replay_ids is None:
            routing = vm.route_cuda(logits, expert_bias, top_k)
        else:
            routing = vm.route_replay_cuda(logits, replay_ids)
        ctx.save_for_backward(x, proj, gate, pre, features, logits, routing.indices)
        margin = routing.margin
        if margin is None:
            margin = torch.full((x.shape[0],), float("nan"), device=x.device)
        ctx.mark_non_differentiable(routing.indices, logits, margin)
        return routing.weights, routing.indices, logits, margin

    @staticmethod
    def backward(ctx, d_weights, _d_ids, _d_logits, _d_margin):
        x, proj, gate, pre, features, logits, ids = ctx.saved_tensors
        d_logits = vm.route_backward_cuda(logits, ids, d_weights)
        d_x = d_proj = d_gate = None
        need_x, need_proj, need_gate = ctx.needs_input_grad[:3]
        if need_x or need_proj:
            # FP32 d_logits against BF16 gate: hi/mid/lo split (close to FP32), one cast.
            d_features = gg.grouped_gemm(
                d_logits, gate[None], None, x.shape[0], weight_layout="kn",
                out_dtype=torch.bfloat16,
            )  # fmt: skip
            d_pre = gg.gelu_backward(d_features, pre)
            if need_x:
                d_x = gg.grouped_gemm(d_pre, proj[None], None, x.shape[0], weight_layout="kn")
            if need_proj:
                d_proj = gg.grouped_wgrad(d_pre, x, None, out_dtype=proj.dtype)[0]
        if need_gate:
            d_gate = gg.grouped_wgrad(d_logits, features, None, out_dtype=gate.dtype)[0]
        return d_x, d_proj, d_gate, None, None, None


class _ExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fc1, fc2, a1, b1, a2, b2, plan: RoutePlan, schedule, scale):
        rows = plan.rows
        token = plan.token
        lora = a1 is not None
        u1 = u2 = None
        lora1 = lora2 = None
        if lora:
            u1 = gg.grouped_gemm(x, a1, schedule, rows, row_index=token, scale=scale)
            lora1 = (u1, b1, "kn")
        h, pre = gg.grouped_gemm(
            x, fc1, schedule, rows, row_index=token, activation="gelu", save_pre=True,
            lora=lora1,
        )  # fmt: skip
        if lora:
            u2 = gg.grouped_gemm(h, a2, schedule, rows, scale=scale)
            lora2 = (u2, b2, "kn")
        y = gg.grouped_gemm(h, fc2, schedule, rows, lora=lora2)
        ctx.plan, ctx.schedule, ctx.scale, ctx.lora = plan, schedule, scale, lora
        ctx.save_for_backward(x, fc1, fc2, a1, b1, a2, b2, pre, h, u1, u2)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, fc1, fc2, a1, b1, a2, b2, pre, h, u1, u2 = ctx.saved_tensors
        plan: RoutePlan = ctx.plan
        sched, scale, lora, rows = ctx.schedule, ctx.scale, ctx.lora, plan.rows
        offsets = plan.expert_offsets
        need = ctx.needs_input_grad
        dy = dy.to(torch.bfloat16).contiguous()
        du2 = du1 = None
        if lora:
            du2 = gg.grouped_gemm(dy, b2, sched, rows, weight_layout="nk", scale=scale)
        dh = gg.grouped_gemm(
            dy, fc2, sched, rows, weight_layout="nk", lora=(du2, a2, "nk") if lora else None
        )
        d_fc2 = gg.grouped_wgrad(h, dy, offsets, out_dtype=fc2.dtype) if need[2] else None
        d_a2 = gg.grouped_wgrad(h, du2, offsets, out_dtype=a2.dtype) if lora and need[5] else None
        d_b2 = gg.grouped_wgrad(u2, dy, offsets, out_dtype=b2.dtype) if lora and need[6] else None
        d_pre = gg.gelu_backward(dh, pre)
        if lora:
            du1 = gg.grouped_gemm(d_pre, b1, sched, rows, weight_layout="nk", scale=scale)
        d_x = None
        if need[0]:
            dx_rows = gg.grouped_gemm(
                d_pre, fc1, sched, rows, weight_layout="nk",
                lora=(du1, a1, "nk") if lora else None,
            )  # fmt: skip
            d_x = vm.dispatch_backward_rows_cuda(dx_rows, plan, x.dtype)
        x_rows = None
        if need[1] or (lora and need[3]):
            x_rows = x.index_select(0, plan.token)
        d_fc1 = gg.grouped_wgrad(x_rows, d_pre, offsets, out_dtype=fc1.dtype) if need[1] else None
        d_a1 = (
            gg.grouped_wgrad(x_rows, du1, offsets, out_dtype=a1.dtype) if lora and need[3] else None
        )
        d_b1 = (
            gg.grouped_wgrad(u1, d_pre, offsets, out_dtype=b1.dtype) if lora and need[4] else None
        )
        return d_x, d_fc1, d_fc2, d_a1, d_b1, d_a2, d_b2, None, None, None


class _CombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, plan: RoutePlan):
        ctx.plan = plan
        ctx.save_for_backward(values, weights)
        return vm.fma_combine_cuda(values, plan, weights)

    @staticmethod
    def backward(ctx, dout):
        values, weights = ctx.saved_tensors
        d_values, d_weights = vm.fma_combine_backward_cuda(dout, values, ctx.plan, weights)
        return d_values, d_weights, None


def experts_strict(
    x: Tensor, w: MoEWeights, plan: RoutePlan, schedule: Tensor | None = None
) -> Tensor:
    """Per-route expert outputs ``[P, H]`` in plan order (row 20)."""
    if schedule is None:
        schedule = gg.block_schedule(plan.expert_offsets, plan.rows)
    lo = w.lora
    return _ExpertsFn.apply(
        x, w.fc1, w.fc2,
        lo.a1 if lo else None, lo.b1 if lo else None, lo.a2 if lo else None,
        lo.b2 if lo else None, plan, schedule, lo.scale if lo else None,
    )  # fmt: skip


def moe_strict(
    x: Tensor, w: MoEWeights, *, replay_ids: Tensor | None = None
) -> tuple[Tensor, MoEProvenance]:
    """Strict MoE FFN ``[T, H]`` -> ``[T, H]`` and its routing provenance."""
    if x.dim() != 2 or x.dtype != torch.bfloat16:
        raise ValueError("moe_strict expects BF16 [T, H] tokens")
    weights, ids, logits, margin = _RouterFn.apply(
        x, w.proj, w.gate, w.expert_bias, w.top_k, replay_ids
    )
    plan = build_plan_cuda(ids, w.gate.shape[0], w.top_k)
    values = experts_strict(x, w, plan)
    out = _CombineFn.apply(values, weights, plan)
    prov = MoEProvenance(
        arm="recompute" if replay_ids is None else "replay",
        ids=ids,
        weights=weights.detach(),
        margin=None if replay_ids is not None else margin,
        expert_offsets=plan.expert_offsets,
        impl={
            "router_gemm": GEMM_IMPL_ID,
            "router_select": vm.ROUTER_IMPL_ID,
            "plan": PLAN_IMPL_ID,
            "experts": GEMM_IMPL_ID,
            "combine": vm.COMBINE_IMPL_ID,
        },
        logits=logits.detach(),
    )
    return out, prov
