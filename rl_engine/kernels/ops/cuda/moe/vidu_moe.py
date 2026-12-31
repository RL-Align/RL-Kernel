# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Vidu S3 router selection and slot-order combine (RFC #1015 rows 18-19).

Byte-equal to the goldens in :mod:`rl_engine.reference.vidu_s3.ops`:

* :func:`route_cuda` / :func:`route_replay_cuda` / :func:`route_backward_cuda`
  (``csrc/cuda/router/vidu_router.cu``): ``route_from_logits``, ``route_replay``,
  ``route_backward``.
* :func:`fma_combine_cuda` / :func:`fma_combine_backward_cuda`
  (``csrc/cuda/moe/moe_fma_combine.cu``): ``combine``, ``combine_backward`` on the
  dispatched rows of a :class:`RoutePlan`.
* the dispatch backward (expert-input gradient fan-in) is ``slot_sum_cuda``
  (``moe_slot_sum.cu``, top-8 instance), equal to ``ops.dispatch_backward``.

Row strides are honoured: the kernels read ``stride(0)`` of logits, values and ``dout``,
so a column slice or every other row needs no copy. Only the columns must be contiguous.

Fails closed when the extension lacks a symbol. No host synchronisation, except
:func:`check_replay_ids` (an explicit validation of externally supplied ids).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.cuda.moe.route_plan import _extension, slot_sum_cuda
from rl_engine.kernels.ops.pytorch.moe.route_plan import RoutePlan
from rl_engine.reference.vidu_s3.ops import Routing

ROUTER_IMPL_ID = "cuda:vidu_router_topk:v1(sigmoid-aten,key-desc-id-asc,slot-sum-v4tree)"
COMBINE_IMPL_ID = "cuda:moe_fma_combine:v1(fp32-fma-slot-order,one-cast)"


def route_cuda(logits: Tensor, expert_bias: Tensor, top_k: int) -> Routing:
    """Sigmoid, biased top-k (ties to the lower id), unbiased weights, and the margin."""
    logits = logits if logits.stride(-1) == 1 else logits.contiguous()
    t = logits.shape[0]
    weights = torch.empty((t, top_k), device=logits.device, dtype=torch.float32)
    ids = torch.empty((t, top_k), device=logits.device, dtype=torch.int64)
    margin = torch.empty((t,), device=logits.device, dtype=torch.float32)
    _extension("vidu_router_topk").vidu_router_topk(
        logits, expert_bias.float().contiguous(), int(top_k), weights, ids, margin
    )
    return Routing(weights, ids, logits, margin)


def check_replay_ids(ids: Tensor, num_experts: int) -> None:
    """Fail closed on replayed ids outside ``[0, E)`` or repeated within a token (syncs)."""
    if ids.dtype != torch.int64 or ids.dim() != 2:
        raise ValueError("replay ids must be int64 [T, K]")
    if ids.numel() == 0:
        return
    bad = (ids < 0) | (ids >= num_experts)
    s = ids.sort(dim=-1).values
    dup = (s[:, 1:] == s[:, :-1]).any()
    if bool(bad.any()) or bool(dup):
        raise ValueError("replay ids must be distinct expert ids in [0, E) per token")


def route_replay_cuda(logits: Tensor, ids: Tensor, *, validate: bool = True) -> Routing:
    """R3 replay arm: given expert ids, weights recomputed from the logits."""
    logits = logits if logits.stride(-1) == 1 else logits.contiguous()
    ids = ids.contiguous()
    if validate:
        check_replay_ids(ids, logits.shape[1])
    weights = torch.empty(ids.shape, device=logits.device, dtype=torch.float32)
    _extension("vidu_router_replay").vidu_router_replay(logits, ids, weights)
    return Routing(weights, ids, logits, None)


def route_backward_cuda(logits: Tensor, ids: Tensor, d_weights: Tensor) -> Tensor:
    """``dL/dlogits`` FP32 ``[T, E]`` (zero outside the selected experts)."""
    logits = logits if logits.stride(-1) == 1 else logits.contiguous()
    d_logits = torch.zeros(logits.shape, device=logits.device, dtype=torch.float32)
    _extension("vidu_router_backward").vidu_router_backward(
        logits, ids.contiguous(), d_weights.float().contiguous(), d_logits
    )
    return d_logits


def fma_combine_cuda(
    values: Tensor, plan: RoutePlan, weights: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """``[T, H]``: FP32 fma of ``values[inv[t, s]] * weights[t, s]`` in slot order, one cast."""
    out = torch.empty(plan.num_tokens, values.shape[1], dtype=out_dtype, device=values.device)
    _extension("moe_fma_combine").moe_fma_combine(
        values, plan.inv.contiguous(), weights.float().contiguous(), out
    )
    return out


def fma_combine_backward_cuda(
    dout: Tensor,
    values: Tensor,
    plan: RoutePlan,
    weights: Tensor,
    d_values_dtype: torch.dtype = torch.bfloat16,
) -> tuple[Tensor, Tensor]:
    """``(d_values [P, H] in plan order, d_weights FP32 [T, K])``."""
    d_values = torch.empty(values.shape, dtype=d_values_dtype, device=values.device)
    d_weights = torch.empty(plan.inv.shape, dtype=torch.float32, device=values.device)
    _extension("moe_fma_combine_backward").moe_fma_combine_backward(
        dout if dout.stride(-1) == 1 else dout.contiguous(),
        values,
        plan.inv.contiguous(),
        weights.float().contiguous(),
        d_values,
        d_weights,
    )
    return d_values, d_weights


def dispatch_backward_rows_cuda(
    d_rows: Tensor, plan: RoutePlan, out_dtype: torch.dtype = torch.float32
) -> Tensor:
    """``dL/dx [T, H]``: the dispatched row gradients summed per token in slot order."""
    return slot_sum_cuda(d_rows, plan, None, None, out_dtype)
