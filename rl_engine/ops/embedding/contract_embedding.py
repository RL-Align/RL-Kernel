# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token embedding under an explicit ``EmbeddingContract`` (RFC #924 item 08).

Forward is a row gather: ``impl="sm90"`` uses the existing Hopper ``_C.embedding_sm90_forward``;
``impl="torch"`` uses ``F.embedding``. A gather is a pure copy, so both are byte-equal.

Backward: ``padding_idx`` positions get no gradient (``nn.Embedding(padding_idx=...)`` in the
reference model); every other row is an FP32 left fold of its occurrences in token order, cast
once. ``dw_impl="reference"`` is the existing sorted-segment reducer
``_deterministic_embedding_grad_weight``, which pads to ``[unique, max_count, hidden]`` FP32 and
materialises an FP32 ``[vocab, hidden]`` table. ``dw_impl="fold"`` (CUDA, BF16) runs the
``_C.k31_embedding_dw_fold`` kernel: same order, same bytes, O(tokens * hidden) memory and a BF16
output table. See docs/contracts/embedding_norm.md.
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


FOLD_KERNEL_ID = "csrc/cuda/norm/k31_rmsnorm.cu:embedding_dw_fold_kernel"
DW_IMPLS = ("auto", "fold", "reference")


def _fold_available(grad: Tensor, weight_dtype: torch.dtype) -> bool:
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return (
        grad.is_cuda
        and torch.version.hip is None
        and grad.dtype == torch.bfloat16
        and weight_dtype == torch.bfloat16
        and _EXT_AVAILABLE
        and hasattr(_C, "k31_embedding_dw_fold")
    )


def _fold_grad_weight(ids: Tensor, grad2d: Tensor, contract: EmbeddingContract) -> Tensor:
    from rl_engine.backends.extension import _C

    out = torch.zeros(
        (contract.vocab_size, contract.hidden), dtype=torch.bfloat16, device=grad2d.device
    )
    positions = torch.arange(ids.numel(), device=ids.device)
    if contract.padding_idx is not None:
        keep = ids != contract.padding_idx
        ids, positions = ids[keep], positions[keep]
    if ids.numel() == 0:
        return out
    perm = torch.argsort(ids, stable=True)
    uniq, counts = torch.unique_consecutive(ids[perm], return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts
    _C.k31_embedding_dw_fold(
        grad2d.contiguous(),
        positions[perm].contiguous(),
        starts.contiguous(),
        counts.contiguous(),
        uniq.contiguous(),
        out,
    )
    return out


def embedding_grad_weight(
    token_ids: Tensor,
    grad_output: Tensor,
    *,
    contract: EmbeddingContract,
    weight_dtype: torch.dtype,
    dw_impl: str = "auto",
    check_ids: bool = True,
) -> Tensor:
    """Deterministic ``dW [vocab, hidden]``: FP32 left fold per row in token order, pad row 0.

    ``dw_impl="auto"`` uses the fold kernel when available (CUDA, BF16) and the reference
    reducer otherwise; both produce the same bytes. ``check_ids`` range-checks the ids (one
    device sync); the autograd path turns it off only when the forward already checked them.
    """
    from rl_engine.backends.cuda.embedding.embedding import _deterministic_embedding_grad_weight

    if dw_impl not in DW_IMPLS:
        raise ValueError(f"dw_impl must be one of {DW_IMPLS}")
    ids = token_ids.reshape(-1).to(dtype=torch.long)
    if check_ids and ids.numel():
        # Fail closed on this public entry point too (the forward may have run with
        # check_ids=False): never drop, clamp or scatter an id outside [0, vocab).
        lo, hi = torch.aminmax(ids)
        if int(lo) < 0 or int(hi) >= contract.vocab_size:
            raise ValueError(f"token ids must lie in [0, {contract.vocab_size})")
    grad2d = grad_output.reshape(ids.numel(), contract.hidden)
    use_fold = dw_impl == "fold" or (dw_impl == "auto" and _fold_available(grad2d, weight_dtype))
    if use_fold:
        if not _fold_available(grad2d, weight_dtype):
            raise RuntimeError("dw_impl='fold' needs CUDA BF16 grads and _C.k31_embedding_dw_fold")
        return _fold_grad_weight(ids.to(grad2d.device), grad2d, contract)
    rows = grad2d.float()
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
    def forward(
        ctx,
        token_ids: Tensor,
        weight: Tensor,
        contract: EmbeddingContract,
        impl: str,
        dw_impl: str,
        ids_checked: bool,
    ):
        ctx.save_for_backward(token_ids)
        ctx.contract = contract
        ctx.weight_dtype = weight.dtype
        ctx.dw_impl = dw_impl
        ctx.ids_checked = bool(ids_checked)
        if impl == "sm90":
            from rl_engine.backends.extension import _C

            # The binding also normalizes ids to contiguous int64; doing it here keeps both
            # branches visibly identical for the int32 / strided ids validate() accepts.
            ids = token_ids.to(torch.long).contiguous()
            return _C.embedding_sm90_forward(ids, weight.contiguous())
        if impl == "torch":
            return F.embedding(token_ids.long(), weight)
        raise ValueError(f"impl must be 'sm90' or 'torch', got {impl!r}")  # never fall back

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (token_ids,) = ctx.saved_tensors
        dw = None
        if ctx.needs_input_grad[1]:
            dw = embedding_grad_weight(
                token_ids,
                grad_output,
                contract=ctx.contract,
                weight_dtype=ctx.weight_dtype,
                dw_impl=ctx.dw_impl,
                check_ids=not ctx.ids_checked,  # no second sync if the forward checked them
            )
        return None, dw, None, None, None, None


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
    dw_impl: str = "auto",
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
    if dw_impl not in DW_IMPLS:
        raise ValueError(f"dw_impl must be one of {DW_IMPLS}")
    return _ContractEmbedding.apply(token_ids, weight, contract, impl, dw_impl, check_ids)


__all__ = [
    "DWEIGHT_KERNEL_ID",
    "DW_IMPLS",
    "FOLD_KERNEL_ID",
    "SM90_KERNEL_ID",
    "contract_embedding",
    "embedding_grad_weight",
]
