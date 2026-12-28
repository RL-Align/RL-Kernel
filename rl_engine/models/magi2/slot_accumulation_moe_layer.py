# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic slot accumulation and complete MAGI-2 MoE layer (RFC #1114 row 16).

Contract ``magi2-slot-accumulation-moe-layer-v1`` matches pinned SandAI
``MAGI-2-preview`` commit ``073c84f2102ec3c9287623113a103c14402770ad``
(``inference/model/magi2_preview.py`` ``CoreMultiHeadMoE`` and
``MultiHeadMoELayer``):

- Zero-atomic deterministic slot accumulation:
  - ``magi2_slot_accumulate`` sums each token-head's ``top_k`` routed expert
    outputs strictly in canonical ascending slot order ``k = 0..top_k-1`` with
    FP32 accumulation and a single cast to ``out_dtype``.
  - ``token_gather`` / its backward accumulate in the same canonical ascending
    slot order with zero atomics.
  - Permuting slot order is detectable on cancelling magnitudes (tested
    explicitly in ``test_slot_accumulation_moe_layer.py``).
- Composes the approved/in-review MAGI-2 operator rows without duplication:
  - Row 14 (``Magi2MoERouter``): FP32 per-head sigmoid top-k routing, stable
    route plan, and analytical ``backward_logits``.
  - Row 15 (``magi2_routed_expert_swiglu7``): native 3-tensor routed-expert
    GEMMs + FP32 SwiGLU7.
  - Row 10 (``_ModalRMSNormBias1Fn``, ``_DetLinearNoBiasFn``, ``magi2_swiglu7``):
    pre-norm, ``split_linear``, ``merge_linear``, shared expert, and
    modality-specific shared expert.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.backends.cuda.model_specific.magi2.modal_dense_swiglu7 import (
    _DetLinearNoBiasFn,
    _ModalRMSNormBias1Fn,
    magi2_swiglu7,
)
from rl_engine.backends.cuda.model_specific.magi2.routed_expert_swiglu7 import (
    magi2_routed_expert_swiglu7,
)
from rl_engine.backends.shared.triton.model_specific.magi2 import slot_accumulation as triton_ops
from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import Magi2RoutePlan
from rl_engine.models.magi2.mh_moe_router import Magi2MoERouter, Magi2MoERouterConfig
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "magi2-slot-accumulation-moe-layer-v1"
BACKEND_ID = "cuda.magi2.slot_accumulation"


class _TokenGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_heads, gather_ids, perm, inv, top_k):
        x_c = x_heads.detach().contiguous()
        g_c = gather_ids.detach().to(torch.int32).contiguous()
        p_c = perm.detach().to(torch.int64).contiguous()
        i_c = inv.detach().to(torch.int64).contiguous()
        out = triton_ops.token_gather_fwd(x_c, g_c, p_c, top_k=top_k)
        ctx.save_for_backward(i_c)
        ctx.seq_len = int(x_c.shape[0])
        ctx.num_heads = int(x_c.shape[1])
        ctx.top_k = int(top_k)
        ctx.x_dtype = x_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (inv,) = ctx.saved_tensors
        dx = triton_ops.token_gather_bwd(
            grad_out.detach().contiguous(),
            inv,
            seq_len=ctx.seq_len,
            num_heads=ctx.num_heads,
            top_k=ctx.top_k,
            out_dtype=ctx.x_dtype,
        )
        record_backward(
            "slot_accumulation",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".slot_accumulation._token_gather_bwd_kernel"
            ),
            impl="zero_atomic_canonical_slot_gather_bwd",
            family="triton",
        )
        return dx, None, None, None, None


class _SlotAccumulateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out, perm, inv, weights, out_dtype):
        eo_c = expert_out.detach().contiguous()
        p_c = perm.detach().to(torch.int64).contiguous()
        i_c = inv.detach().to(torch.int64).contiguous()
        w_c = weights.detach().to(torch.float32).contiguous()
        out = triton_ops.slot_accumulate_fwd(eo_c, i_c, w_c, out_dtype=out_dtype)
        ctx.save_for_backward(eo_c, p_c, i_c, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        eo_c, p_c, i_c, w_c = ctx.saved_tensors
        need_eo, _, _, need_w = ctx.needs_input_grad[:4]
        d_eo, d_w = triton_ops.slot_accumulate_bwd(
            grad_out.detach().contiguous(),
            eo_c,
            p_c,
            i_c,
            w_c,
            need_expert=bool(need_eo),
            need_weights=bool(need_w),
        )
        record_backward(
            "slot_accumulation",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".slot_accumulation._slot_accumulate_bwd_expert_kernel+"
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".slot_accumulation._slot_accumulate_bwd_weights_kernel"
            ),
            impl="zero_atomic_canonical_slot_accumulate_bwd",
            family="triton",
        )
        return d_eo, None, None, d_w, None


class _Magi2RouterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, router_logits, expert_bias, router, use_triton):
        logits_c = router_logits.detach().to(torch.float32).contiguous()
        bias_c = expert_bias.detach().to(torch.float32).contiguous()
        weights, ids, _ = router.route_with_readback(
            logits_c, bias_c, use_triton=use_triton, use_cuda=(None if use_triton else False)
        )
        ctx.save_for_backward(logits_c, ids)
        ctx.router = router
        ctx.use_triton = use_triton
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx, grad_weights, grad_ids):
        del grad_ids
        logits_c, ids = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        d_logits = ctx.router.backward_logits(
            logits_c,
            ids,
            grad_weights.detach().to(torch.float32).contiguous(),
            use_triton=ctx.use_triton,
            use_cuda=(None if ctx.use_triton else False),
        )
        return d_logits, None, None, None


def magi2_slot_accumulate(
    expert_out: torch.Tensor,
    route_plan: Magi2RoutePlan,
    weights: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Deterministically accumulate routed expert outputs in ascending slot order."""
    if not expert_out.is_cuda:
        raise ValueError("magi2_slot_accumulate requires CUDA tensors")
    resolved_out = expert_out.dtype if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    return _SlotAccumulateFn.apply(
        expert_out,
        route_plan.perm,
        route_plan.inv,
        weights,
        resolved_out,
    )


def magi2_slot_accumulate_reference(
    expert_out: torch.Tensor,
    route_plan: Magi2RoutePlan,
    weights: torch.Tensor,
    *,
    slot_order: list[int] | None = None,
    accum_dtype: torch.dtype = torch.float64,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Independent reference slot accumulation with configurable slot order and dtype."""
    num_heads, seq_len, top_k = weights.shape
    d_head = expert_out.shape[1]
    order = list(range(top_k)) if slot_order is None else list(slot_order)
    if sorted(order) != list(range(top_k)):
        raise ValueError(f"slot_order must be a permutation of range({top_k}), got {order}")
    resolved_out = expert_out.dtype if out_dtype is None else out_dtype
    inv = route_plan.inv
    eo = expert_out.to(accum_dtype)
    wf = weights.to(accum_dtype)
    acc = torch.zeros((seq_len, num_heads, d_head), device=expert_out.device, dtype=accum_dtype)
    for k in order:
        # inv[:, :, k] -> (H, S) sorted row indices
        r_idx = inv.view(num_heads, seq_len, top_k)[:, :, k].transpose(0, 1)  # (S, H)
        gathered = eo[r_idx.reshape(-1)].view(seq_len, num_heads, d_head)
        wk = wf[:, :, k].transpose(0, 1).unsqueeze(-1)
        acc = acc + wk * gathered
    return acc.to(resolved_out)


@dataclass(frozen=True)
class CoreMoEResult:
    """Output and routing artifacts from ``magi2_core_mh_moe``."""

    out: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    route_plan: Magi2RoutePlan
    contract: str = CONTRACT
    backend_id: str = BACKEND_ID


def magi2_core_mh_moe_with_fixed_routes(
    x_heads: torch.Tensor,
    route_plan: Magi2RoutePlan,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute gather -> Row 15 routed expert SwiGLU7 -> deterministic slot accumulate."""
    if not x_heads.is_cuda:
        raise ValueError("magi2_core_mh_moe_with_fixed_routes requires CUDA tensors")
    resolved_out = x_heads.dtype if out_dtype is None else out_dtype
    x_sorted = _TokenGatherFn.apply(
        x_heads,
        route_plan.gather_ids,
        route_plan.perm,
        route_plan.inv,
        route_plan.top_k,
    )
    expert_out = magi2_routed_expert_swiglu7(
        x_sorted,
        route_plan.expert_offsets,
        w_gate,
        w_up,
        w_down,
        out_dtype=torch.bfloat16,
    )
    return magi2_slot_accumulate(expert_out, route_plan, weights, out_dtype=resolved_out)


def magi2_core_mh_moe(
    x: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    num_heads: int,
    num_experts: int,
    top_k: int = 6,
    route_scale: float = 4.9,
    route_norm: bool = True,
    router_use_triton: bool = True,
    out_dtype: torch.dtype | None = None,
) -> CoreMoEResult:
    """Full dynamic-routing MAGI-2 ``CoreMultiHeadMoE`` on one device."""
    if not x.is_cuda:
        raise ValueError("magi2_core_mh_moe requires CUDA tensors")
    seq_len = x.shape[0]
    if x.ndim == 2:
        if x.shape[1] % num_heads != 0:
            raise ValueError(f"hidden ({x.shape[1]}) must be divisible by num_heads ({num_heads})")
        d_head = x.shape[1] // num_heads
        x_heads = x.view(seq_len, num_heads, d_head)
        flatten_out = True
    elif x.ndim == 3:
        if x.shape[1] != num_heads:
            raise ValueError(f"x.shape[1] ({x.shape[1]}) != num_heads ({num_heads})")
        d_head = x.shape[2]
        x_heads = x
        flatten_out = False
    else:
        raise ValueError(f"x must be 2D or 3D, got shape {tuple(x.shape)}")

    resolved_out = x.dtype if out_dtype is None else out_dtype
    if seq_len == 0:
        empty_out = torch.empty(
            (0, num_heads * d_head) if flatten_out else (0, num_heads, d_head),
            device=x.device,
            dtype=resolved_out,
        )
        empty_ids = torch.empty((num_heads, 0, top_k), device=x.device, dtype=torch.int32)
        empty_w = torch.empty((num_heads, 0, top_k), device=x.device, dtype=torch.float32)
        empty_plan = Magi2RoutePlan(
            gather_ids=torch.empty(0, device=x.device, dtype=torch.int32),
            probs_sorted=torch.empty(0, device=x.device, dtype=torch.float32),
            expert_offsets=torch.zeros(
                num_heads * num_experts + 1, device=x.device, dtype=torch.int64
            ),
            perm=torch.empty(0, device=x.device, dtype=torch.int64),
            inv=torch.empty(0, device=x.device, dtype=torch.int64),
            num_heads=num_heads,
            seq_len=0,
            num_experts=num_experts,
            top_k=top_k,
        )
        return CoreMoEResult(empty_out, empty_ids, empty_w, empty_plan)

    gate_3d = gate.view(num_heads, num_experts, d_head).float()
    router_logits = torch.einsum("shd,hed->hse", x_heads.float(), gate_3d)
    router = Magi2MoERouter(
        Magi2MoERouterConfig(
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            route_scale=route_scale,
            route_norm=route_norm,
        )
    )
    weights, ids = _Magi2RouterFn.apply(router_logits, expert_bias, router, router_use_triton)
    plan = router.route_plan(
        ids,
        weights.detach(),
        use_triton=router_use_triton,
        use_cuda=(None if router_use_triton else False),
    )
    y_heads = magi2_core_mh_moe_with_fixed_routes(
        x_heads,
        plan,
        weights,
        w_gate,
        w_up,
        w_down,
        out_dtype=resolved_out,
    )
    out = y_heads.reshape(seq_len, num_heads * d_head) if flatten_out else y_heads
    return CoreMoEResult(out=out, ids=ids, weights=weights, route_plan=plan)


def _modal_linear_no_bias(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    num_m = int(weights.shape[0])
    if x.shape[0] == 0:
        return torch.empty((0, weights.shape[1]), device=x.device, dtype=out_dtype)
    min_m, max_m = torch.stack([modality_ids.min(), modality_ids.max()]).tolist()
    if min_m < 0 or max_m > num_m:
        raise ValueError(f"modality_ids out of range [0, {num_m}], got [{min_m}, {max_m}]")
    if min_m == max_m or (min_m == num_m - 1 and max_m == num_m):
        return _DetLinearNoBiasFn.apply(x, weights[min(min_m, num_m - 1)], out_dtype)

    remapped = torch.where(modality_ids == num_m, num_m - 1, modality_ids)
    counts = torch.bincount(remapped, minlength=num_m).tolist()
    order = torch.argsort(remapped, stable=True)
    x_sorted = x.index_select(0, order)
    chunks: list[torch.Tensor] = []
    offset = 0
    for m, cnt in enumerate(counts):
        if cnt == 0:
            continue
        chunks.append(
            _DetLinearNoBiasFn.apply(x_sorted[offset : offset + cnt], weights[m], out_dtype)
        )
        offset += cnt
    out_sorted = torch.cat(chunks, dim=0)
    return torch.empty_like(out_sorted).index_copy(0, order, out_sorted)


def _modal_pre_norm(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    norm_weights: torch.Tensor,
    *,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    num_m = int(norm_weights.shape[0])
    if x.shape[0] == 0:
        return torch.empty_like(x, dtype=out_dtype)
    min_m, max_m = torch.stack([modality_ids.min(), modality_ids.max()]).tolist()
    if min_m < 0 or max_m > num_m:
        raise ValueError(f"modality_ids out of range [0, {num_m}], got [{min_m}, {max_m}]")
    if min_m == max_m or (min_m == num_m - 1 and max_m == num_m):
        return _ModalRMSNormBias1Fn.apply(
            x, norm_weights[min(min_m, num_m - 1)], float(eps), out_dtype
        )

    remapped = torch.where(modality_ids == num_m, num_m - 1, modality_ids)
    counts = torch.bincount(remapped, minlength=num_m).tolist()
    order = torch.argsort(remapped, stable=True)
    x_sorted = x.index_select(0, order)
    chunks: list[torch.Tensor] = []
    offset = 0
    for m, cnt in enumerate(counts):
        if cnt == 0:
            continue
        chunks.append(
            _ModalRMSNormBias1Fn.apply(
                x_sorted[offset : offset + cnt], norm_weights[m], float(eps), out_dtype
            )
        )
        offset += cnt
    out_sorted = torch.cat(chunks, dim=0)
    return torch.empty_like(out_sorted).index_copy(0, order, out_sorted)


@dataclass(frozen=True)
class MoELayerResult:
    """Output and routing artifacts from the full ``MultiHeadMoELayer``."""

    out: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    route_plan: Magi2RoutePlan
    contract: str = CONTRACT
    backend_id: str = BACKEND_ID


def magi2_moe_layer(
    hidden_states: torch.Tensor,
    modality_ids: torch.Tensor,
    pre_norm_weights: torch.Tensor,
    split_weight: torch.Tensor,
    merge_weight: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    modal_shared_fc1_weights: torch.Tensor,
    modal_shared_fc2_weights: torch.Tensor,
    *,
    num_heads: int,
    num_experts: int,
    top_k: int = 6,
    route_scale: float = 4.9,
    route_norm: bool = True,
    eps: float = 1e-6,
    router_use_triton: bool = True,
    out_dtype: torch.dtype | None = None,
) -> MoELayerResult:
    """Execute complete MAGI-2 ``MultiHeadMoELayer`` (pre-norm, split/merge, routed + shared)."""
    resolved_out = hidden_states.dtype if out_dtype is None else out_dtype
    norm_out = _modal_pre_norm(
        hidden_states, modality_ids, pre_norm_weights, eps=eps, out_dtype=torch.bfloat16
    )

    # Routed branch: split_linear -> CoreMultiHeadMoE -> merge_linear.
    moe_in = _DetLinearNoBiasFn.apply(norm_out, split_weight, torch.bfloat16)
    moe_res = magi2_core_mh_moe(
        moe_in,
        gate,
        expert_bias,
        w_gate,
        w_up,
        w_down,
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=top_k,
        route_scale=route_scale,
        route_norm=route_norm,
        router_use_triton=router_use_triton,
        out_dtype=torch.bfloat16,
    )
    moe_out = _DetLinearNoBiasFn.apply(moe_res.out, merge_weight, resolved_out)

    # Shared + modality-specific shared experts (matches SandAI _shared_expert_forward).
    s_inter = int(shared_fc2_weight.shape[1])
    m_inter = int(modal_shared_fc2_weights.shape[2])
    x1 = _DetLinearNoBiasFn.apply(norm_out, shared_fc1_weight, torch.bfloat16)
    x2 = _modal_linear_no_bias(
        norm_out, modality_ids, modal_shared_fc1_weights, out_dtype=torch.bfloat16
    )
    x_cat = torch.cat([x1, x2], dim=-1)
    x_act = magi2_swiglu7(x_cat, out_dtype=torch.bfloat16)
    act1, act2 = x_act.split([s_inter, m_inter], dim=-1)
    sh1 = _DetLinearNoBiasFn.apply(act1.contiguous(), shared_fc2_weight, resolved_out)
    sh2 = _modal_linear_no_bias(
        act2.contiguous(), modality_ids, modal_shared_fc2_weights, out_dtype=resolved_out
    )
    out = moe_out + (sh1 + sh2)
    return MoELayerResult(
        out=out,
        ids=moe_res.ids,
        weights=moe_res.weights,
        route_plan=moe_res.route_plan,
    )


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "CoreMoEResult",
    "MoELayerResult",
    "magi2_core_mh_moe",
    "magi2_core_mh_moe_with_fixed_routes",
    "magi2_moe_layer",
    "magi2_slot_accumulate",
    "magi2_slot_accumulate_reference",
]
