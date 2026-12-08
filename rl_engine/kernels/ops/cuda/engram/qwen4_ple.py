# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-11 CUDA components with fixed-order first-order VJPs."""

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLECheckpointTable,
    PLEWeights,
    lookup_rows,
    validate_gate_inputs,
)


class _PLEGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, value, hidden, norm_key, norm_query, norm_conv, eps):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_gate import launch

        tensors = tuple(
            t.contiguous() for t in (key, value, hidden, norm_key, norm_query, norm_conv)
        )
        ctx.set_materialize_grads(False)
        gated, normalized = torch.empty_like(tensors[2]), torch.empty_like(tensors[2])
        kh, qh = torch.empty_like(gated), torch.empty_like(gated)
        stats = torch.empty((*gated.shape[:2], 6), device=gated.device, dtype=torch.float32)
        launch(*tensors, gated, normalized, kh, qh, stats, eps)
        ctx.save_for_backward(*tensors, gated, kh, qh, stats)
        return gated, normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, d_gated, d_normalized):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_gate import backward

        if d_gated is None and d_normalized is None:
            return (None,) * 7
        grads = backward(ctx.saved_tensors[:6], ctx.saved_tensors[6:], d_gated, d_normalized)
        return (*grads, None)


def ple_gate_cuda(
    key: Tensor,
    value: Tensor,
    hidden: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Fused forward with saved-intermediate FP32 VJP (first-order only).

    BF16/FP32 inputs, [T,C,H] keys/hidden, shared [T,H] value, [C,H] norm weights.
    Copies strided inputs to contiguous storage. Forward reductions use fixed
    per-row launch geometry. VJP treats casts as identity, evaluates derivatives
    at saved rounded intermediates, and rounds only final input gradients.
    Shared values fold streams in order; norm weights fold tokens in order.
    This named arithmetic differs from native BF16 autograd's intermediate casts.
    Separate backward calls do not provide canonical cross-microbatch reduction.
    """
    validate_gate_inputs(key, value, hidden, norm_key, norm_query, norm_conv, eps)
    if hidden.device.type != "cuda" or torch.version.hip:
        raise ValueError("PLE gate requires NVIDIA CUDA")
    if hidden.dtype not in (torch.bfloat16, torch.float32) or hidden.shape[-1] > 4096:
        raise ValueError("CUDA gate supports BF16/FP32 and hidden width <= 4096")
    with torch.cuda.device(hidden.device):
        return _PLEGate.apply(key, value, hidden, norm_key, norm_query, norm_conv, eps)


def ple_lookup_cuda(table: Tensor, indices: Tensor) -> Tensor:
    """Frozen BF16 table [R,D] + global IDs [T,N] -> embeddings [T,N*D].

    Preserves raw BF16 bits, including signed zero/NaN payloads. Strided tables
    and indices are supported. This checked eager entry point synchronizes to
    reject invalid IDs before launch; CUDA graph capture is not supported.
    CPU/offloaded tables, checkpoint-shard routing and distributed lookup remain
    the reference adapter's responsibility and are not silently copied here.
    """
    if table.ndim != 2 or min(table.shape) < 1 or table.dtype != torch.bfloat16:
        raise ValueError("table must be nonempty BF16 [rows, head_dim]")
    if indices.ndim != 2 or indices.shape[1] < 1:
        raise ValueError("indices must be [tokens, heads>0]")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32 or int64")
    if table.device.type != "cuda" or indices.device != table.device or torch.version.hip:
        raise ValueError("table and indices must reside on the same NVIDIA CUDA device")
    with torch.cuda.device(table.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("checked PLE lookup does not support CUDA graph capture")
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= table.shape[0]):
            raise ValueError("indices must be globally offset valid table rows")
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_lookup import launch

        output = torch.empty(
            (indices.shape[0], indices.shape[1] * table.shape[1]),
            dtype=table.dtype,
            device=table.device,
        )
        launch(table, indices, output)
        return output


class _PLEConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, state, lengths, dilation):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_conv import launch

        x, weight, state = (t.contiguous() for t in (x, weight, state))
        offsets = [0]
        for count in lengths:
            offsets.append(offsets[-1] + count)
        offsets = torch.tensor(offsets, device=x.device, dtype=torch.int64)
        output, new_state, z = launch(x, weight, state, offsets, lengths, dilation)
        ctx.save_for_backward(x, weight, state, offsets, z)
        ctx.lengths, ctx.dilation = lengths, dilation
        ctx.set_materialize_grads(False)
        return output, new_state

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dstate):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_conv import backward

        if dy is None and dstate is None:
            return (None,) * 5
        x, weight, state, offsets, z = ctx.saved_tensors
        grads = backward(x, weight, state, offsets, ctx.lengths, ctx.dilation, z, dy, dstate)
        return (*grads, None, None)


def _validate_conv_grid(lengths: tuple[int, ...], reach: int) -> None:
    # CUDA grid.y/grid.z are limited to 65535. Backward includes history rows.
    if max(lengths) + reach > 65535 or len(lengths) > 65535:
        raise ValueError(
            "PLE convolution supports at most 65535 requests and "
            "65535 tokens plus history per request; split long sequences into chunks"
        )


def ple_conv_cuda(
    x: Tensor,
    weight: Tensor,
    lengths: tuple[int, ...],
    *,
    dilation: int = 3,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Packed depthwise conv + SiLU with differentiable, non-mutating history.

    FP32 tap accumulation without FMA, activation cast before SiLU. FP32 VJP
    with fixed tap/request/token folds and final activation-dtype gradient casts.
    CUDA graph capture is not supported by this metadata-building entry point.
    """
    if x.ndim != 3 or min(x.shape[1:]) < 1:
        raise ValueError("x must be [tokens, streams>0, hidden>0]")
    if x.device.type != "cuda" or torch.version.hip:
        raise ValueError("PLE convolution requires NVIDIA CUDA")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("CUDA convolution supports BF16/FP32")
    if weight.ndim != 3 or weight.shape[:2] != x.shape[1:] or weight.shape[-1] < 1:
        raise ValueError("weight must be [streams, hidden, taps>0]")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight must match input dtype/device")
    if type(dilation) is not int or dilation < 1:
        raise ValueError("dilation must be a positive integer")
    if (
        not isinstance(lengths, tuple)
        or not lengths
        or any(type(n) is not int or n < 0 for n in lengths)
        or sum(lengths) != x.shape[0]
    ):
        raise ValueError("lengths must be a nonempty tuple partitioning input tokens")
    reach = (weight.shape[-1] - 1) * dilation
    _validate_conv_grid(lengths, reach)
    shape = (len(lengths), reach, *x.shape[1:])
    if state is None:
        state = x.new_zeros(shape)
    if state.shape != shape or state.dtype != x.dtype or state.device != x.device:
        raise ValueError("state must match request count, history length, dtype/device")
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("checked PLE convolution does not support CUDA graph capture")
        return _PLEConv.apply(x, weight, state, lengths, dilation)


def ple_forward_cuda(
    hidden: Tensor,
    indices: Tensor,
    weights: PLEWeights,
    lengths: tuple[int, ...],
    *,
    dilation: int = 3,
    eps: float = 1e-6,
    state: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """BF16 PLE operator from global IDs, with reused deterministic projections.

    Host/sharded tables explicitly use the synchronous checkpoint lookup adapter;
    same-device tables use the bit-preserving CUDA gather. This is a local operator
    API, not distributed PLE transport or a VeOmni/vLLM registration. Forward and
    state arithmetic are shared for prefill/decode. Cross-microbatch parameter
    reduction still requires the framework's canonical backward session.
    """
    if hidden.ndim != 3 or min(hidden.shape[1:]) < 1:
        raise ValueError("hidden must be [tokens, streams>0, hidden>0]")
    if hidden.device.type != "cuda" or torch.version.hip or hidden.dtype != torch.bfloat16:
        raise ValueError("full CUDA PLE requires NVIDIA BF16 hidden")
    if indices.ndim != 2 or indices.shape[0] != hidden.shape[0]:
        raise ValueError("indices and hidden must have the same token count")
    if isinstance(weights.table, PLECheckpointTable):
        table_dtype = weights.table.shards[0].dtype
    else:
        table_dtype = weights.table.dtype
    if table_dtype != torch.bfloat16:
        raise ValueError("full CUDA PLE requires a BF16 table")
    with torch.cuda.device(hidden.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("checked PLE forward does not support CUDA graph capture")
        if isinstance(weights.table, Tensor) and weights.table.device == hidden.device:
            embed = ple_lookup_cuda(weights.table, indices.to(hidden.device))
        else:
            embed = lookup_rows(weights.table, indices, device=hidden.device)
        tokens, streams, width = hidden.shape
        for name, shape in (
            ("key", (streams * width, embed.shape[1])),
            ("value", (width, embed.shape[1])),
            ("norm_key", (streams, width)),
            ("norm_query", (streams, width)),
            ("norm_conv", (streams, width)),
        ):
            tensor = getattr(weights, name)
            if (
                tensor.shape != shape
                or tensor.dtype != hidden.dtype
                or tensor.device != hidden.device
            ):
                raise ValueError(f"{name} must have shape {shape} and match hidden dtype/device")
        if mask is not None and (
            mask.shape != hidden.shape[:1]
            or mask.dtype != torch.bool
            or mask.device != hidden.device
        ):
            raise ValueError("mask must be bool [T] on the hidden device")
        from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton

        if tokens:
            key = deterministic_gemm_triton(embed, weights.key.t()).reshape_as(hidden)
            value = deterministic_gemm_triton(embed, weights.value.t())
        else:
            # No arithmetic rows: preserve zero-sized autograd edges without a zero-grid launch.
            key = F.linear(embed, weights.key).reshape_as(hidden)
            value = F.linear(embed, weights.value)
        gated, normalized = ple_gate_cuda(
            key, value, hidden, weights.norm_key, weights.norm_query, weights.norm_conv, eps=eps
        )
        if mask is not None:
            gated = gated * mask[:, None, None]
            normalized = normalized * mask[:, None, None]
        conv, new_state = ple_conv_cuda(
            normalized, weights.conv, lengths, dilation=dilation, state=state
        )
        return hidden + (gated + conv), new_state
