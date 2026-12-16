# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _is_hopper(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] == 9
    except Exception:
        return False


def _deterministic_embedding_grad_weight(
    ids: torch.Tensor,
    grad_rows: torch.Tensor,
    *,
    weight_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    vocab_size = int(weight_shape[0])
    grad_weight = torch.zeros(
        weight_shape,
        device=grad_rows.device,
        dtype=grad_rows.dtype,
    )
    if ids.numel() == 0:
        return grad_weight.to(weight_dtype)

    valid = (ids >= 0) & (ids < vocab_size)
    ids = ids[valid]
    grad_rows = grad_rows[valid]
    if ids.numel() == 0:
        return grad_weight.to(weight_dtype)

    order = torch.argsort(ids, stable=True)
    sorted_ids = ids.index_select(0, order)
    sorted_rows = grad_rows.index_select(0, order)
    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)

    max_count = int(counts.max().item())
    starts = torch.cumsum(counts, dim=0) - counts

    # Accumulate each unique id's rows in ascending occurrence order, but gather
    # only the rows that group actually owns for each slot instead of padding to
    # `max_count`. This keeps the same accumulation order/rounding as the old
    # (num_unique, max_count, hidden) padded tensor, while using O(vocab*hidden)
    # memory instead of O(num_unique*max_count*hidden) (#1085).
    acc = sorted_rows.index_select(0, starts).clone()  # slot 0 (every group has >=1)
    for slot_idx in range(1, max_count):
        active = slot_idx < counts
        rows = sorted_rows.index_select(0, starts[active] + slot_idx)
        acc[active] = acc[active] + rows

    # The old padded algorithm added a +0.0 padding slot to every group with
    # count < max_count. That leaves finite non-zero sums bitwise unchanged but
    # flips a -0.0 result to +0.0, so reproduce it (one +0.0 add per such group)
    # without materializing the (num_unique, max_count, hidden) tensor.
    padded = counts < max_count
    if bool(padded.any()):
        acc[padded] = acc[padded] + 0.0

    grad_weight[unique_ids] = acc
    return grad_weight.to(weight_dtype)


class _SM90EmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token_ids: torch.Tensor, weight: torch.Tensor, output_fp32: bool):
        ctx.save_for_backward(token_ids)
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        ctx.output_fp32 = bool(output_fp32)
        if output_fp32:
            return _C.embedding_sm90_forward_fp32(token_ids, weight.contiguous())
        return _C.embedding_sm90_forward(token_ids, weight.contiguous())

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (token_ids,) = ctx.saved_tensors
        grad_weight = None
        if ctx.needs_input_grad[1]:
            ids = token_ids.reshape(-1).to(device=grad_output.device, dtype=torch.long)
            hidden_size = int(ctx.weight_shape[1])
            grad_rows = grad_output.reshape(ids.numel(), hidden_size)
            grad_weight = _deterministic_embedding_grad_weight(
                ids,
                grad_rows,
                weight_shape=ctx.weight_shape,
                weight_dtype=ctx.weight_dtype,
            )
        record_backward(
            "embedding",
            kernel_id=(
                "rl_engine.backends.cuda.embedding.embedding."
                "_deterministic_embedding_grad_weight"
            ),
            impl="cuda_sorted_segment_dweight",
            family="cuda",
        )
        return None, grad_weight, None


class SM90EmbeddingOp(torch.nn.Module):
    """Single-card SM90 batch-invariant CUDA embedding op."""

    op_class = "elementwise"
    is_batch_invariant = True

    def __init__(self) -> None:
        super().__init__()
        if not _EXT_AVAILABLE or not hasattr(_C, "embedding_sm90_forward"):
            raise RuntimeError(
                "embedding_sm90_forward is not compiled into the extension. "
                "Rebuild on Hopper with KERNEL_ALIGN_FORCE_SM90=1."
            )
        logger.info("Successfully linked to precompiled _C.embedding_sm90_forward kernel.")

    def forward(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_sm90(token_ids, weight):
            raise RuntimeError(
                "SM90EmbeddingOp requires Hopper CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90EmbeddingFunction.apply(token_ids, weight, False)

    def forward_fp32(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_sm90(token_ids, weight):
            raise RuntimeError(
                "SM90EmbeddingOp requires Hopper CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90EmbeddingFunction.apply(token_ids, weight, True)

    @staticmethod
    def _can_use_sm90(token_ids: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            token_ids.is_cuda
            and weight.is_cuda
            and token_ids.device == weight.device
            and _is_hopper(weight.device)
            and weight.dim() == 2
            and weight.dtype in _SUPPORTED_DTYPES
        )
