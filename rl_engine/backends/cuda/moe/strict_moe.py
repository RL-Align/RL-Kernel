# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict MoE layer shared by rollout and training (#872 task 25, G6 + G7, plan step P4).

One function, called on both sides, so routes, gates, expert outputs and the combine
come from the same arithmetic:

* router (G6, decision D13): FP32 projection ``hidden.float() @ router.float().T`` under
  the cuBLASLt process contract (row-invariant on H100), then ``reference_route``: FP32
  softmax, top-K by (score desc, expert id asc), left-to-right renormalization. With R3
  replay the ids are given and the gates come from ``reference_gates`` (same arithmetic);
* experts (G7, D14): rows in (expert, token, slot) order, gate/up and down GEMMs through
  the grouped backend (``grouped_expert_gemm``), SwiGLU in FP32 with one cast to BF16;
* combine (G7): ``reference_combine``, FP32 ascending-slot sum, one final cast.

Training needs gradients: every step is differentiable, and the dispatch gather (each
token feeds K rows) has its own backward that sums the K slot gradients in ascending slot
order in FP32, instead of the atomic accumulation of the default index backward.

Single-rank layer: expert TP and EP need the G5 collective and the ordered EP combine,
which are not part of this step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from rl_engine.backends.cuda.moe.grouped_expert_gemm import (
    GROUPED_GEMM_BACKEND_ID,
    expert_offsets,
    grouped_expert_linear,
)
from rl_engine.contracts.moe_hybrid import (
    RouterSpec,
    reference_combine,
    reference_gates,
    reference_route,
)

STRICT_MOE_BACKEND_ID = "rlkernel.moe_strict.v1"
ROUTER_PROJECTION_ID = "fp32_mm.cublaslt_contract"
# Off-Hopper dry runs only: skips the SM90 / cuBLASLt process checks of the router GEMM and
# says so in the provenance. Never set for strict evidence.
DRY_RUN_ENV = "RL_KERNEL_STRICT_MOE_DRY_RUN"


def _dry_run() -> bool:
    return os.getenv(DRY_RUN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class StrictMoeOutput:
    hidden: torch.Tensor  # [T, H], input dtype
    topk_ids: torch.Tensor  # [T, K] int64
    gate_weights: torch.Tensor  # [T, K] FP32
    router_logits: torch.Tensor  # [T, E] FP32


def strict_moe_provenance() -> dict[str, str]:
    return {
        "backend": STRICT_MOE_BACKEND_ID,
        "router_projection": ROUTER_PROJECTION_ID,
        "route": "contracts.moe_hybrid.reference_route",
        "expert_gemm": GROUPED_GEMM_BACKEND_ID,
        "activation": "swiglu.fp32",
        "combine": "contracts.moe_hybrid.reference_combine",
        "router_contract": "dry_run_unvalidated" if _dry_run() else "sm90_cublaslt",
    }


def _require_router_contract(device: torch.device) -> None:
    """D13: the FP32 router GEMM is row-invariant only under the cuBLASLt contract (SM90)."""

    if device.type != "cuda":
        raise RuntimeError("strict MoE router projection needs a CUDA tensor")
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("strict MoE router projection needs full FP32 matmul (TF32 off)")
    if _dry_run():
        return
    if torch.cuda.get_device_capability(device)[0] != 9:
        raise RuntimeError("strict MoE router projection is validated only on SM90")
    if os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() != ":16:8" or (
        os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() != "1"
    ):
        raise RuntimeError(
            "strict MoE router projection requires CUBLAS_WORKSPACE_CONFIG=:16:8 and "
            "CUBLASLT_WORKSPACE_SIZE=1 before the process starts"
        )
    if torch.backends.cuda.preferred_blas_library() != torch._C._BlasBackend.Cublaslt:
        torch.backends.cuda.preferred_blas_library("cublaslt")


def strict_router_logits(hidden: torch.Tensor, router_weight: torch.Tensor) -> torch.Tensor:
    """FP32 router logits ``[T, E]``."""

    _require_router_contract(hidden.device)
    return torch.mm(hidden.float(), router_weight.float().t())


class _OrderedDispatch(torch.autograd.Function):
    """``hidden[source]`` with a fixed-order backward (sum over the K slots, ascending)."""

    @staticmethod
    def forward(ctx, hidden, source, inverse, top_k):  # type: ignore[override]
        ctx.save_for_backward(inverse)
        ctx.top_k = top_k
        return hidden.index_select(0, source)

    @staticmethod
    def backward(ctx, grad_rows):  # type: ignore[override]
        (inverse,) = ctx.saved_tensors
        # Rows back in (token, slot) order: a permutation, so the gather is exact.
        per_slot = grad_rows.index_select(0, inverse).view(-1, ctx.top_k, grad_rows.shape[1])
        total = per_slot[:, 0].float()
        for slot in range(1, ctx.top_k):
            total = total + per_slot[:, slot].float()
        return total.to(grad_rows.dtype), None, None, None


def expert_row_order(topk_ids: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation of flattened (token, slot) rows into (expert, token, slot) order, and counts."""

    tokens, k = topk_ids.shape
    flat = topk_ids.flatten()
    key = flat * (tokens * k) + torch.arange(flat.numel(), device=flat.device)
    # Integer scatter-add, not bincount: no host sync, so CUDA-graph capture works.
    counts = torch.zeros(num_experts, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    return torch.argsort(key), counts


def grouped_expert_mlp(
    hidden: torch.Tensor, topk_ids: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """Unweighted expert outputs per (token, slot), ``[T, K, H]``.

    ``w13`` is ``[E, 2 * F, H]`` (gate rows, then up rows), ``w2`` is ``[E, H, F]``.
    """

    tokens, k = topk_ids.shape
    num_experts, two_f, _ = w13.shape
    ffn = two_f // 2
    order, counts = expert_row_order(topk_ids, num_experts)
    inverse = torch.argsort(order)
    offs = expert_offsets(counts)
    x = _OrderedDispatch.apply(hidden, order // k, inverse, k)
    gate, up = grouped_expert_linear(x, w13, offs).float().split(ffn, dim=-1)
    act = (torch.nn.functional.silu(gate) * up).to(hidden.dtype)
    down = grouped_expert_linear(act, w2, offs)
    return down.index_select(0, inverse).view(tokens, k, -1)


def strict_moe_forward(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    spec: RouterSpec,
    *,
    replay_ids: torch.Tensor | None = None,
) -> StrictMoeOutput:
    """Routed-expert part of one MoE layer (no shared expert), ``[T, H]`` in, ``[T, H]`` out."""

    if hidden.dim() != 2:
        raise ValueError(f"hidden must be [T, H], got {tuple(hidden.shape)}")
    if router_weight.shape != (spec.num_experts, hidden.shape[1]):
        raise ValueError(
            f"router weight {tuple(router_weight.shape)} != [{spec.num_experts}, {hidden.shape[1]}]"
        )
    if w13.shape[0] != spec.num_experts or w2.shape[0] != spec.num_experts:
        raise ValueError("expert weights must hold all experts (single-rank layer)")
    logits = strict_router_logits(hidden, router_weight)
    if replay_ids is None:
        ids, gates = reference_route(logits, spec)
    else:
        ids = replay_ids.to(device=hidden.device, dtype=torch.int64)
        gates = reference_gates(logits, ids, spec)
    outputs = grouped_expert_mlp(hidden, ids, w13, w2)
    combined = reference_combine(outputs, gates, hidden.dtype)
    return StrictMoeOutput(combined, ids, gates, logits)
