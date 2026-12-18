# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA MoE router for contract ``moe.router.v1`` (RFC #642 task 29).

Expert IDs and slots match ``rl_engine.reference.moe`` exactly. Weights match
it within the shared FP32 tolerance: CUDA ``expf`` and CPU ``exp`` can differ
in the last bit, and every other step is rounded the same way. On the device a
token's IDs, weights and gradient are bitwise identical for any batch.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators.moe_router import MoERouterContract
from rl_engine.reference.moe.router import RouterResult

_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _require_kernels() -> None:
    if not _EXT_AVAILABLE or _C is None or not hasattr(_C, "moe_router_forward"):
        raise RuntimeError(
            "CUDA MoE router symbols are not compiled into rl_engine._C; rebuild the "
            "extension with csrc/cuda/moe/moe_router.cu (CUDA builds only)."
        )


class _MoERouterCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, top_k: int, expert_ids: Tensor | None):
        ids, weights = _C.moe_router_forward(logits, top_k, expert_ids)
        ctx.num_experts = logits.shape[1]
        ctx.save_for_backward(ids, weights)
        ctx.mark_non_differentiable(ids)
        return ids, weights

    @staticmethod
    def backward(ctx, grad_ids, grad_weights):
        del grad_ids
        ids, weights = ctx.saved_tensors
        grad_logits = _C.moe_router_backward(
            grad_weights.float().contiguous(), weights, ids, ctx.num_experts
        )
        return grad_logits, None, None


class MoERouterCudaOp:
    """CUDA router; same interface as ``NativeMoERouterOp``."""

    op_class = "reduction"

    def __init__(self) -> None:
        _require_kernels()

    def __call__(self, logits: Tensor, top_k: int = 8) -> Tensor:
        return self.forward(logits, top_k)

    def route(
        self,
        logits: Tensor,
        top_k: int = 8,
        expert_ids: Tensor | None = None,
    ) -> RouterResult:
        """Expert IDs and FP32 weights per slot (the layout SGLang uses).

        Lower-precision logits are converted to FP32 first (exact). With
        ``expert_ids`` (a replayed routing record, R3) selection is skipped.
        """
        if logits.device.type != "cuda":
            raise RuntimeError(f"MoERouterCudaOp requires a CUDA tensor, got '{logits.device}'.")
        if logits.dtype not in _INPUT_DTYPES:
            raise TypeError(f"logits must be fp16, bf16 or fp32, got {logits.dtype}.")
        logits = logits.float()
        contract = MoERouterContract(logits.shape[-1], top_k)
        contract.validate_logits(logits)
        if expert_ids is not None:
            contract.validate_expert_ids(expert_ids, logits.shape[0])
            if expert_ids.device != logits.device:
                raise RuntimeError("expert_ids must be on the same device as logits.")
        ids, weights = _MoERouterCudaFunction.apply(logits.contiguous(), top_k, expert_ids)
        return RouterResult(ids, weights)

    def forward(self, logits: Tensor, top_k: int = 8) -> Tensor:
        """Dense FP32 ``[num_tokens, num_experts]`` weights, zero where not selected.

        This is the layout Megatron's router returns.
        """
        result = self.route(logits, top_k)
        dense = logits.new_zeros(logits.shape, dtype=torch.float32)
        return dense.scatter(1, result.expert_ids, result.weights)

    def forward_fp32(self, logits: Tensor, top_k: int = 8) -> Tensor:
        return self.forward(logits.float(), top_k)
