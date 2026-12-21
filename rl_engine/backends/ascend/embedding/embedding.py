# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.embedding import (
    _deterministic_embedding_grad_weight as _shared_grad_weight,
)
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_REQUIRED_DEVICE_TYPE = "npu"
_NPU_COLLECTIVE_REQUIRED_SYMBOLS = (
    "deterministic_collective_create",
    "deterministic_collective_destroy",
    "deterministic_collective_stage",
    "deterministic_collective_reduce",
)


def _should_use_platform_npu_collective(device: torch.device, world_size: int) -> bool:
    """Deterministically select the platform NPU collective before any comms."""
    return (
        device.type == "npu"
        and device.index is not None
        and world_size in (2, 4, 8)
        and _NPU_EXT_AVAILABLE
        and _C_npu is not None
        and all(hasattr(_C_npu, symbol) for symbol in _NPU_COLLECTIVE_REQUIRED_SYMBOLS)
    )


def _is_integer_index_tensor(token_ids: torch.Tensor) -> bool:
    return not (
        token_ids.is_floating_point()
        or token_ids.is_complex()
        or token_ids.dtype == torch.bool
    )


def _validate_inputs(token_ids: torch.Tensor, weight: torch.Tensor) -> None:
    if (
        token_ids.device.type != _REQUIRED_DEVICE_TYPE
        or weight.device.type != _REQUIRED_DEVICE_TYPE
    ):
        raise RuntimeError(
            "AscendEmbeddingOp requires Ascend NPU bf16/fp16/fp32 inputs; "
            "Native/Triton fallback is forbidden"
        )
    if token_ids.device != weight.device:
        raise RuntimeError(
            f"AscendEmbeddingOp requires token_ids ({token_ids.device}) and "
            f"weight ({weight.device}) on the same device"
        )
    if not _is_integer_index_tensor(token_ids):
        raise TypeError(
            f"AscendEmbeddingOp token_ids must use an integer dtype, got {token_ids.dtype}"
        )
    if weight.dim() != 2:
        raise ValueError(
            f"AscendEmbeddingOp weight must be 2D [vocab, hidden], got {tuple(weight.shape)}"
        )
    if weight.size(0) <= 0:
        raise ValueError(
            "AscendEmbeddingOp weight must have positive vocab dimension, "
            f"got {tuple(weight.shape)}"
        )
    if weight.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"AscendEmbeddingOp requires bf16/fp16/fp32 weight, got {weight.dtype}"
        )


def _resolve_shard_bounds(
    weight_vocab_size: int,
    *,
    vocab_start_index: int | None,
    vocab_end_index: int | None,
    tp_group: Any,
    reduce_output: bool,
    deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
) -> tuple[int | None, int | None]:
    if vocab_start_index is None:
        if vocab_end_index is not None:
            raise ValueError("vocab_end_index cannot be set when vocab_start_index is None")
        if tp_group is not None:
            raise ValueError("tp_group requires vocab_start_index to be set for sharded embedding")
        if deterministic_reduce is not None:
            raise ValueError("deterministic_reduce requires vocab_start_index to be set")
        return None, None

    if isinstance(vocab_start_index, bool) or not isinstance(vocab_start_index, int):
        raise TypeError(
            f"vocab_start_index must be an int, got {type(vocab_start_index).__name__}"
        )
    if vocab_end_index is None:
        resolved_end = vocab_start_index + weight_vocab_size
    else:
        if isinstance(vocab_end_index, bool) or not isinstance(vocab_end_index, int):
            raise TypeError(
                f"vocab_end_index must be an int, got {type(vocab_end_index).__name__}"
            )
        resolved_end = vocab_end_index

    if vocab_start_index < 0 or resolved_end <= vocab_start_index:
        raise ValueError(
            "Invalid shard bounds: expected 0 <= vocab_start_index < vocab_end_index, "
            f"got [{vocab_start_index}, {resolved_end})"
        )
    if resolved_end - vocab_start_index != weight_vocab_size:
        raise ValueError(
            f"Shard span [{vocab_start_index}, {resolved_end}) has size "
            f"{resolved_end - vocab_start_index}, expected weight.shape[0]={weight_vocab_size}"
        )
    if deterministic_reduce is not None and not callable(deterministic_reduce):
        raise TypeError("deterministic_reduce must be callable")
    if not reduce_output and deterministic_reduce is not None:
        raise ValueError(
            "deterministic_reduce cannot be set when reduce_output=False; "
            "pass reduce_output=True to apply deterministic_reduce or omit it"
        )
    if reduce_output and deterministic_reduce is None:
        if tp_group is None:
            raise ValueError(
                "Sharded AscendEmbeddingOp with reduce_output=True requires either "
                "tp_group or deterministic_reduce; pass reduce_output=False to explicitly "
                "return the unreduced local shard"
            )
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "AscendEmbeddingOp tp_group reduction requires torch.distributed to be initialized"
            )
        world_size = int(dist.get_world_size(group=tp_group))
        if world_size <= 1 and vocab_start_index > 0:
            raise ValueError(
                "Sharded AscendEmbeddingOp with non-zero "
                f"vocab_start_index={vocab_start_index} and reduce_output=True requires "
                f"a multi-rank tp_group (got world_size={world_size}); pass "
                "reduce_output=False to explicitly return the unreduced local shard"
            )
    return vocab_start_index, resolved_end


def _deterministic_tp_reduce(
    tensor: torch.Tensor,
    *,
    tp_group: Any = None,
    deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    if deterministic_reduce is not None:
        reduced = deterministic_reduce(tensor)
        if not isinstance(reduced, torch.Tensor):
            raise TypeError(
                f"deterministic_reduce must return a torch.Tensor, got {type(reduced).__name__}"
            )
        if (
            reduced.shape != tensor.shape
            or reduced.dtype != tensor.dtype
            or reduced.device != tensor.device
        ):
            raise ValueError(
                "deterministic_reduce output must match input shape, dtype, and device; "
                f"expected ({tuple(tensor.shape)}, {tensor.dtype}, {tensor.device}), "
                f"got ({tuple(reduced.shape)}, {reduced.dtype}, {reduced.device})"
            )
        return reduced

    if tp_group is None:
        raise ValueError(
            "_deterministic_tp_reduce requires either tp_group or deterministic_reduce; "
            "pass reduce_output=False to explicitly return the unreduced local shard"
        )

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "AscendEmbeddingOp tp_group reduction requires torch.distributed to be initialized"
        )

    world_size = int(dist.get_world_size(group=tp_group))
    if world_size <= 1 or tensor.numel() == 0:
        return tensor

    contiguous = tensor.contiguous()

    # Select the collective primitive deterministically and uniformly across all
    # ranks BEFORE issuing any collective. Never catch-and-switch from
    # all_reduce to all_gather: a rank-local fallback would diverge ranks and
    # deadlock HCCL/Gloo.
    if _should_use_platform_npu_collective(contiguous.device, world_size):
        from rl_engine.distributed.algorithms.collectives import collective_for_group

        collective = collective_for_group(
            tp_group,
            min_size_bytes=contiguous.numel() * contiguous.element_size(),
            device=contiguous.device,
        )
        if collective is None:
            raise RuntimeError(
                "AscendEmbeddingOp expected a platform deterministic collective for "
                f"tp_group (world_size={world_size}, device={contiguous.device}), got None"
            )
        return collective.all_reduce(contiguous)

    # Deterministic transport-only AllGather (raw bytes for exact bit preservation
    # across all dtypes and backends including Gloo bf16/fp16) followed by fixed-order
    # rank reduction. Never uses non-deterministic dist.all_reduce.
    flat_bytes = contiguous.reshape(-1).view(torch.uint8)
    gathered_bytes = [torch.empty_like(flat_bytes) for _ in range(world_size)]
    dist.all_gather(gathered_bytes, flat_bytes, group=tp_group)
    gathered = [buf.view(contiguous.dtype).reshape(contiguous.shape) for buf in gathered_bytes]
    if world_size & (world_size - 1) == 0:
        level = gathered
        while len(level) > 1:
            level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
        return level[0]
    acc = gathered[0]
    for peer in gathered[1:]:
        acc = acc + peer
    return acc


def _deterministic_embedding_grad_weight(
    ids: torch.Tensor,
    grad_rows: torch.Tensor,
    *,
    weight_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    # Bitwise-identical backward by construction: the shared deterministic
    # sorted-segment dweight formula in ops/autograd is pure PyTorch. Every op
    # in it (mask, stable argsort, unique_consecutive, fixed-order accumulation)
    # is deterministic on NPU, matching the CUDA op bit for bit on identical inputs.
    return _shared_grad_weight(
        ids,
        grad_rows,
        weight_shape=weight_shape,
        weight_dtype=weight_dtype,
    )


class _AscendEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        output_fp32: bool,
        vocab_start_index: int | None,
        vocab_end_index: int | None,
        tp_group: Any,
        reduce_output: bool,
        deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(token_ids)
        ctx.weight_shape = (int(weight.shape[0]), int(weight.shape[1]))
        ctx.weight_dtype = weight.dtype
        ctx.output_fp32 = bool(output_fp32)
        ctx.vocab_start_index = vocab_start_index
        ctx.vocab_end_index = vocab_end_index

        out_dtype = torch.float32 if output_fp32 else weight.dtype
        if token_ids.numel() == 0:
            return torch.empty(
                (*token_ids.shape, weight.size(1)),
                device=weight.device,
                dtype=out_dtype,
            )

        if vocab_start_index is None:
            return _C_npu.embedding_ascend(token_ids, weight.contiguous(), bool(output_fp32))

        ids_i64 = token_ids.to(dtype=torch.int64)
        in_shard = (ids_i64 >= vocab_start_index) & (ids_i64 < vocab_end_index)
        local_ids = torch.where(in_shard, ids_i64 - vocab_start_index, 0)
        local_out = _C_npu.embedding_ascend(local_ids, weight.contiguous(), bool(output_fp32))
        local_out = local_out.masked_fill(~in_shard.unsqueeze(-1), 0)
        if reduce_output:
            return _deterministic_tp_reduce(
                local_out,
                tp_group=tp_group,
                deterministic_reduce=deterministic_reduce,
            )
        return local_out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (token_ids,) = ctx.saved_tensors
        grad_weight = None
        if ctx.needs_input_grad[1]:
            ids = token_ids.reshape(-1).to(device=grad_output.device, dtype=torch.long)
            hidden_size = int(ctx.weight_shape[1])
            if ids.numel() == 0 or hidden_size == 0:
                grad_weight = torch.zeros(
                    ctx.weight_shape,
                    device=grad_output.device,
                    dtype=ctx.weight_dtype,
                )
            else:
                grad_rows = grad_output.reshape(ids.numel(), hidden_size)
                if ctx.vocab_start_index is not None:
                    in_shard = (ids >= ctx.vocab_start_index) & (ids < ctx.vocab_end_index)
                    ids = ids[in_shard] - ctx.vocab_start_index
                    grad_rows = grad_rows[in_shard]
                if ids.numel() == 0:
                    grad_weight = torch.zeros(
                        ctx.weight_shape,
                        device=grad_output.device,
                        dtype=ctx.weight_dtype,
                    )
                else:
                    grad_weight = _deterministic_embedding_grad_weight(
                        ids,
                        grad_rows,
                        weight_shape=ctx.weight_shape,
                        weight_dtype=ctx.weight_dtype,
                    )
        record_backward(
            "embedding",
            kernel_id=(
                "rl_engine.backends.ascend.embedding.embedding."
                "_deterministic_embedding_grad_weight"
            ),
            impl="ascend_sorted_segment_dweight",
            family="ascend",
        )
        return None, grad_weight, None, None, None, None, None, None


class AscendEmbeddingOp(torch.nn.Module):
    """Batch-invariant Ascend C embedding op with optional vocab-parallel sharding.

    Forward is a pure row gather (a byte copy of weight rows), so it is
    bitwise identical to the SM90 CUDA embedding kernel on identical inputs;
    backward reuses the same sorted-segment dweight formula as the CUDA op.
    When ``vocab_start_index`` is provided, out-of-shard token IDs are safely
    masked before launching ``_C_npu.embedding_ascend``, zeroed in the partial
    output, reduced across ``tp_group`` (or via ``deterministic_reduce``) when
    ``reduce_output=True`` (or returned unreduced when ``reduce_output=False``),
    and excluded from ``grad_weight``.
    """

    op_class = "elementwise"
    is_batch_invariant = True

    def __init__(self) -> None:
        super().__init__()
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "embedding_ascend"):
            raise RuntimeError(
                "embedding_ascend is not compiled into the extension. "
                "Rebuild on an Ascend NPU host with KERNEL_ALIGN_FORCE_ASCEND=1."
            )
        logger.info("Successfully linked to precompiled _C_npu.embedding_ascend kernel.")

    def _run(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        output_fp32: bool,
        vocab_start_index: int | None,
        vocab_end_index: int | None,
        tp_group: Any,
        reduce_output: bool,
        deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        _validate_inputs(token_ids, weight)
        start, end = _resolve_shard_bounds(
            int(weight.size(0)),
            vocab_start_index=vocab_start_index,
            vocab_end_index=vocab_end_index,
            tp_group=tp_group,
            reduce_output=reduce_output,
            deterministic_reduce=deterministic_reduce,
        )
        return _AscendEmbeddingFunction.apply(
            token_ids,
            weight,
            output_fp32,
            start,
            end,
            tp_group,
            bool(reduce_output),
            deterministic_reduce,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        vocab_start_index: int | None = None,
        vocab_end_index: int | None = None,
        tp_group: Any = None,
        reduce_output: bool = True,
        deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self._run(
            token_ids,
            weight,
            output_fp32=False,
            vocab_start_index=vocab_start_index,
            vocab_end_index=vocab_end_index,
            tp_group=tp_group,
            reduce_output=reduce_output,
            deterministic_reduce=deterministic_reduce,
        )

    def forward_fp32(
        self,
        token_ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        vocab_start_index: int | None = None,
        vocab_end_index: int | None = None,
        tp_group: Any = None,
        reduce_output: bool = True,
        deterministic_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self._run(
            token_ids,
            weight,
            output_fp32=True,
            vocab_start_index=vocab_start_index,
            vocab_end_index=vocab_end_index,
            tp_group=tp_group,
            reduce_output=reduce_output,
            deterministic_reduce=deterministic_reduce,
        )

    @staticmethod
    def _can_use_ascend(token_ids: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            token_ids.device.type == _REQUIRED_DEVICE_TYPE
            and weight.device.type == _REQUIRED_DEVICE_TYPE
            and token_ids.device == weight.device
            and _is_integer_index_tensor(token_ids)
            and weight.dim() == 2
            and weight.size(0) > 0
            and weight.dtype in _SUPPORTED_DTYPES
        )
