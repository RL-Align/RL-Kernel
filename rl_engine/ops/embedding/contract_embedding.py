# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token embedding under an explicit ``EmbeddingContract`` (RFC #924 item 08).

No new kernel. Forward is a row gather: ``impl="sm90"`` uses the existing Hopper
``_C.embedding_sm90_forward``; ``impl="torch"`` uses ``F.embedding``. A gather is a pure copy, so
both are byte-equal (tested on H100). Backward reuses the sorted-segment FP32 reducer
``_deterministic_embedding_grad_weight`` after removing ``padding_idx`` rows, which matches
``nn.Embedding(padding_idx=...)`` in the reference model. See docs/contracts/embedding_norm.md.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.embedding_norm import EmbeddingContract

SM90_KERNEL_ID = "csrc/cuda/embedding/embedding_lm_head_sm90.cu:embedding_sm90_forward_kernel"
DWEIGHT_KERNEL_ID = (
    "rl_engine.backends.cuda.embedding.embedding._deterministic_embedding_grad_weight"
)


def embedding_grad_weight(
    token_ids: Tensor,
    grad_output: Tensor,
    *,
    contract: EmbeddingContract,
    weight_dtype: torch.dtype,
) -> Tensor:
    """Deterministic ``dW [vocab, hidden]``: FP32 left fold per row in token order, pad row 0."""
    from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight

    ids = token_ids.reshape(-1).to(dtype=torch.long)
    rows = grad_output.reshape(ids.numel(), contract.hidden).float()
    if contract.padding_idx is not None:
        keep = ids != contract.padding_idx
        ids, rows = ids[keep], rows[keep]
    return _deterministic_embedding_grad_weight(
        ids,
        rows,
        weight_shape=(contract.vocab_size, contract.hidden),
        weight_dtype=weight_dtype,
    )


class _ContractEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token_ids: Tensor, weight: Tensor, contract: EmbeddingContract, impl: str):
        ctx.save_for_backward(token_ids)
        ctx.contract = contract
        ctx.weight_dtype = weight.dtype
        if impl == "sm90":
            from rl_engine.backends.extension import _C

            return _C.embedding_sm90_forward(token_ids, weight.contiguous())
        return F.embedding(token_ids.long(), weight)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (token_ids,) = ctx.saved_tensors
        dw = None
        if ctx.needs_input_grad[1]:
            dw = embedding_grad_weight(
                token_ids, grad_output, contract=ctx.contract, weight_dtype=ctx.weight_dtype
            )
        return None, dw, None, None


def _sm90_available(weight: Tensor) -> bool:
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return (
        weight.is_cuda
        and _EXT_AVAILABLE
        and hasattr(_C, "embedding_sm90_forward")
        and torch.cuda.get_device_capability(weight.device)[0] == 9
    )


def contract_embedding(
    token_ids: Tensor,
    weight: Tensor,
    *,
    contract: EmbeddingContract,
    impl: str = "torch",
    check_ids: bool = True,
) -> Tensor:
    """``ids [...]`` -> ``[..., hidden]`` in the table dtype, no multiplier.

    ``check_ids=False`` skips the device-syncing id range check. ``impl="sm90"`` fails closed
    off Hopper rather than falling back.
    """
    contract.validate(token_ids, weight, check_ids=check_ids)
    if impl == "sm90" and not _sm90_available(weight):
        raise RuntimeError("impl='sm90' needs Hopper and the compiled embedding_sm90_forward")
    if impl not in ("sm90", "torch"):
        raise ValueError("impl must be 'sm90' or 'torch'")
    return _ContractEmbedding.apply(token_ids, weight, contract, impl)


__all__ = ["DWEIGHT_KERNEL_ID", "SM90_KERNEL_ID", "contract_embedding", "embedding_grad_weight"]
