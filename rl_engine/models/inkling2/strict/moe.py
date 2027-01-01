# SPDX-License-Identifier: Apache-2.0
"""Strict routed-expert contract and the reference backend (INK-56 P1).

Contract (the fast MoE session replaces the reference behind this call)::

    y = backend(x, expert_ids, route_weights, w13, w2, gate_cap=..., up_cap=...)

* ``x`` [N, D] BF16 normalized MoE input; ``expert_ids`` [N, K] int64 and
  ``route_weights`` [N, K] FP32 from the strict router.
* ``w13`` [E, 2F, D] BF16 in checkpoint layout (row ``2f`` gate, ``2f + 1`` up);
  ``w2`` [E, D, F] BF16.
* Per routed row: ``gate_up = bf16(x @ w13[e].T)``;
  ``h = bf16(4 tanh(g/4) * sigmoid(g) * 25 tanh(u/25))`` in FP32;
  ``y = bf16(h @ w2[e].T)``; both GEMMs accumulate in FP32 with a fixed K
  order and no split-K, so a row never depends on the other rows of its
  expert group.
* Combine (Miles ``_score_and_scatter_add``): ``bf16(y * w)`` per slot, then
  an FP32 left fold over the token's slots in ascending expert ID, one BF16
  cast. Returns [N, D] BF16.
* ``parallel`` (tensor-parallel inference): ``w13`` / ``w2`` hold only this rank's
  experts. It computes their rows, ``parallel.union_rows`` brings in the other ranks'
  rows, and every rank runs the same combine on all of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import torch

from .ops import det_linear, softcapped_swiglu

if TYPE_CHECKING:
    from .parallel import TensorParallel

REFERENCE_KERNEL_ID = "rl_engine.inkling2.strict_moe.reference[expert_rows via det_linear]"


def combine_expert_rows(
    rows: torch.Tensor, expert_ids: torch.Tensor, route_weights: torch.Tensor
) -> torch.Tensor:
    """``rows`` [N, K, D] BF16 in slot order -> merged [N, D] BF16.

    ARITH v1: ``bf16(y * w)`` per slot, FP32 fold in ascending expert ID (Miles'
    scatter order). ARITH v2: the INK-28 FP32 slot-order merge
    (:func:`slot_order_merge`), the merge of :func:`triton_moe`.
    """
    from .arith import is_v2

    if is_v2():
        return slot_order_merge(rows, route_weights)
    weighted = (rows.float() * route_weights.unsqueeze(-1)).to(rows.dtype)
    order = torch.argsort(expert_ids, dim=-1, stable=True)
    acc = torch.zeros(rows.shape[0], rows.shape[2], device=rows.device, dtype=torch.float32)
    for slot in range(rows.shape[1]):
        index = order[:, slot].view(-1, 1, 1).expand(-1, 1, rows.shape[2])
        acc = acc + weighted.gather(1, index).squeeze(1).float()
    return acc.to(rows.dtype)


def expert_rows(
    rows: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, *, gate_cap: float, up_cap: float
) -> torch.Tensor:
    """One expert on its routed rows [R, D] BF16 -> [R, D] BF16; rows are independent.

    ``w13`` [2F, D] (interleaved gate/up rows) and ``w2`` [D, F] of that expert.
    Under expert parallelism each rank calls this for its local experts.
    """
    return det_linear(softcapped_swiglu(det_linear(rows, w13), gate_cap, up_cap), w2)


def _reference_local_rows(x, expert_ids, w13, w2, rank, gate_cap, up_cap) -> torch.Tensor:
    """``[N * K, D]`` in slot order: the rows of rank ``rank``'s experts, zeros elsewhere."""
    k, local = expert_ids.shape[1], w13.shape[0]
    owned = expert_ids.reshape(-1) - rank * local
    rows = x.new_zeros((owned.numel(), x.shape[1]))
    for expert in range(local):
        index = torch.nonzero(owned == expert).view(-1)
        if index.numel():
            rows[index] = expert_rows(
                x.index_select(0, index // k),
                w13[expert],
                w2[expert],
                gate_cap=gate_cap,
                up_cap=up_cap,
            )
    return rows


def reference_moe(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    parallel: TensorParallel | None = None,
) -> torch.Tensor:
    n, k = expert_ids.shape
    if parallel is not None:
        rows = _reference_local_rows(x, expert_ids, w13, w2, parallel.rank, gate_cap, up_cap)
        rows = parallel.union_rows(rows).view(n, k, -1)
        return combine_expert_rows(rows, expert_ids, route_weights)
    flat = expert_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=w13.shape[0]).tolist()
    routed = x.index_select(0, order // k)
    outputs = []
    offset = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        group = routed[offset : offset + count]
        outputs.append(
            expert_rows(group, w13[expert], w2[expert], gate_cap=gate_cap, up_cap=up_cap)
        )
        offset += count
    sorted_rows = torch.cat(outputs)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    rows = sorted_rows.index_select(0, inverse).view(n, k, -1)
    return combine_expert_rows(rows, expert_ids, route_weights)


reference_moe.kernel_id = REFERENCE_KERNEL_ID  # type: ignore[attr-defined]


def slot_order_merge(rows: torch.Tensor, route_weights: torch.Tensor) -> torch.Tensor:
    """INK-28 merge of ``rows`` [N, K, D] in slot order: FP32 ``sum_s rows[s] * w[s]``, BF16.

    Same expression as ``expert_merge.merge_expert_rows`` (and its Triton
    binding) after the permutation, so an EP path that brings rows back in
    slot order matches the EP1 ``triton_moe`` bit for bit.
    """
    acc = torch.zeros(rows.shape[0], rows.shape[2], device=rows.device, dtype=torch.float32)
    for slot in range(rows.shape[1]):
        value = rows[:, slot].float() * route_weights[:, slot : slot + 1].float()
        acc = acc + value
    return acc.to(rows.dtype)


TRITON_KERNEL_ID = "rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge"


def triton_moe_kernel_id() -> str:
    """Kernel id of :func:`triton_moe`, following ``moe_triton.ARITHMETIC_CONTRACT``.

    ``moe_triton`` reads its GEMM switches (e.g. ``torch._grouped_mm`` for the
    BF16 expert GEMMs) at import and appends a tag to the Triton kernels'
    contract; that tag is appended here, so the id says which GEMMs ran. Without
    a tag the id is :data:`TRITON_KERNEL_ID`. A contract that does not extend the
    kernels' one is recorded in full, never dropped.
    """
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels
    from rl_engine.models.inkling2 import moe_triton

    contract, base = moe_triton.ARITHMETIC_CONTRACT, kernels.ARITHMETIC_CONTRACT
    if contract == base:
        return TRITON_KERNEL_ID
    if contract.startswith(base):
        return TRITON_KERNEL_ID + contract[len(base) :]
    return f"{TRITON_KERNEL_ID}[contract={contract}]"


def _triton_local_rows(x, expert_ids, w13, w2, parallel, gate_cap, up_cap) -> torch.Tensor:
    """``[N * K, D]`` in slot order: the rows of this rank's experts, zeros elsewhere.

    Fixed shapes and no host synchronization, so it can be captured in a CUDA graph: the plan
    covers all ``N * K`` routes, renumbered so that this rank's experts sort first. The rows
    after them belong to other ranks; what the kernels leave there is never read.
    """
    from rl_engine.models.inkling2.moe_triton import plan_routes, routed_expert_mlp

    local = w13.shape[0]
    plan = plan_routes((expert_ids - parallel.rank * local) % (parallel.size * local), local)
    rows, _ = routed_expert_mlp(
        x,
        expert_ids,
        w13,
        w2,
        w13_layout="interleaved",
        gate_cap=gate_cap,
        up_cap=up_cap,
        plan=plan,
    )
    source = plan.source_to_routed.reshape(-1).long()
    foreign = source >= plan.expert_offsets[local]
    return rows.index_select(0, source).masked_fill_(foreign.unsqueeze(1), 0)


def _triton_moe(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    parallel: TensorParallel | None = None,
) -> torch.Tensor:
    """ink56-moe-kernels' row-independent Triton experts + INK-28 slot-order merge (ARITH v2).

    Gate/up (token gather fused) and down on BF16 tensor cores with FP32
    accumulation, softcapped SwiGLU in FP32; the merge applies the FP32 route
    weight after the down projection and left-folds the slots in slot order.
    No host synchronization.
    """
    from rl_engine.models.inkling2.expert_merge import merge_expert_rows_strict
    from rl_engine.models.inkling2.moe_triton import routed_expert_mlp

    if parallel is not None:
        rows = parallel.union_rows(
            _triton_local_rows(x, expert_ids, w13, w2, parallel, gate_cap, up_cap)
        )
        slots = torch.arange(rows.shape[0], device=rows.device).view_as(expert_ids)
        return merge_expert_rows_strict(
            rows, slots, route_weights=route_weights, validate_permutation=False
        )
    rows, plan = routed_expert_mlp(
        x, expert_ids, w13, w2, w13_layout="interleaved", gate_cap=gate_cap, up_cap=up_cap
    )
    return merge_expert_rows_strict(
        rows, plan.source_to_routed, route_weights=route_weights, validate_permutation=False
    )


class _TritonMoE:
    """:func:`_triton_moe` as a backend whose ``kernel_id`` is read when a forward starts."""

    __name__ = "triton_moe"

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return _triton_moe(*args, **kwargs)

    @property
    def kernel_id(self) -> str:
        return triton_moe_kernel_id()


triton_moe = _TritonMoE()

_BACKENDS: dict[str, Callable[..., torch.Tensor]] = {
    "reference": reference_moe,
    "triton": triton_moe,
}


def register_moe_backend(name: str, backend: Callable[..., torch.Tensor]) -> None:
    if not getattr(backend, "kernel_id", None):
        raise ValueError("MoE backend must expose a kernel_id")
    _BACKENDS[name] = backend


def get_moe_backend(name: str) -> Callable[..., torch.Tensor]:
    try:
        return _BACKENDS[name]
    except KeyError:
        raise KeyError(f"unknown strict MoE backend {name!r}: {sorted(_BACKENDS)}") from None
