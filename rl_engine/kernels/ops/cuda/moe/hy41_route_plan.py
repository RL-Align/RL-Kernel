# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Hy4.1-flash Top-16 route plan and slot-ordered fan-in.

Same contract as the golden ``rl_engine.kernels.ops.pytorch.moe.hy41_route_plan``, whose
gathers (``dispatch``, ``combine_backward``, ``weights_backward``) are exact copies and are
reused as they are. The plan is the Top-16 instance of the DSv4 counting sort
(``csrc/cuda/moe/moe_route_plan.cu``) and the fan-in runs the Kimi-K3.1 combine kernel
(``csrc/cuda/moe/k31_moe_combine.cu``) with 16 slots. Fails closed when the compiled
extension lacks a symbol.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda
from rl_engine.kernels.ops.cuda.moe.route_plan import _extension
from rl_engine.kernels.ops.pytorch.moe.hy41_route_plan import (
    NUM_EXPERTS,
    Hy41RoutePlan,
    check_fanin,
    check_ids_layout,
    check_ids_values,
)


def build_plan_cuda(
    ids: Tensor, num_experts: int = NUM_EXPERTS, *, token_base: int = 0, validate: bool = True
) -> Hy41RoutePlan:
    """:func:`build_plan` on the GPU. An id outside ``[0, num_experts)`` is undefined behavior
    in the kernel, so ``validate=False`` is only for ids a Top-16 router has just produced."""
    check_ids_layout(ids)
    if validate:
        check_ids_values(ids, num_experts)
    perm, token, inv, offsets = _extension("moe_route_plan_top16").moe_route_plan_top16(
        ids.contiguous(), int(num_experts)
    )
    return Hy41RoutePlan(perm, token, inv, offsets, ids.shape[0], int(num_experts), token_base)


def slot_fanin_cuda(rows: Tensor, inv: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    check_fanin(rows, inv)
    return k31_moe_combine_cuda(rows, inv, out_dtype)


def combine_cuda(
    y_rows: Tensor, plan: Hy41RoutePlan, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """Routed output ``[T, H]`` from the weighted expert rows, the ``post_expert_proj`` input."""
    return slot_fanin_cuda(y_rows, plan.inv, out_dtype)


def dispatch_backward_cuda(dx_rows: Tensor, plan: Hy41RoutePlan) -> Tensor:
    """``dL/dx_lat`` FP32 ``[T, H]``: the expert-input gradients, fanned in by slot."""
    return slot_fanin_cuda(dx_rows, plan.inv, torch.float32)
