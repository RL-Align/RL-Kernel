# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.embedding import _deterministic_embedding_grad_weight
from rl_engine.utils.logger import logger

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _is_sm90_or_newer(device: torch.device) -> bool:
    """Plain gather kernel is validated on SM90 and SM120."""
    try:
        return torch.cuda.get_device_capability(device)[0] in (9, 12)
    except Exception:
        return False


def _probe_embedding_kernel_runnable() -> None:
    """One-time launch probe at construction.

    The extension can expose ``embedding_sm90_forward`` yet contain only another
    arch's cubin (e.g. an ``sm_90`` build loaded on ``sm_120``). The registry only
    checks symbol presence and its fallback does not observe launch failures, so
    surface an incompatible image here: raising makes the registry fall back to
    the native op instead of failing on the first real forward.
    """
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        ids = torch.zeros(1, dtype=torch.long, device=device)
        weight = torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
        _C.embedding_sm90_forward(ids, weight)
    except RuntimeError as exc:
        message = str(exc).lower()
        if "no kernel image" in message or "invalid device function" in message:
            raise RuntimeError(
                f"embedding_sm90 kernel is not runnable on this device ({device}): {exc}"
            ) from exc
        raise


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
                "Rebuild the CUDA extension for the target arch "
                "(e.g. TORCH_CUDA_ARCH_LIST=12.0 on SM120)."
            )
        _probe_embedding_kernel_runnable()
        logger.info("Successfully linked to precompiled _C.embedding_sm90_forward kernel.")

    def forward(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_sm90(token_ids, weight):
            raise RuntimeError(
                "SM90EmbeddingOp requires SM90/SM120 CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90EmbeddingFunction.apply(token_ids, weight, False)

    def forward_fp32(self, token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self._can_use_sm90(token_ids, weight):
            raise RuntimeError(
                "SM90EmbeddingOp requires SM90/SM120 CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90EmbeddingFunction.apply(token_ids, weight, True)

    @staticmethod
    def _can_use_sm90(token_ids: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            token_ids.is_cuda
            and weight.is_cuda
            and token_ids.device == weight.device
            and _is_sm90_or_newer(weight.device)
            and weight.dim() == 2
            and weight.dtype in _SUPPORTED_DTYPES
        )
