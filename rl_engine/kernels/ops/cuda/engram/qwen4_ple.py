# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-11 CUDA components with fixed-order first-order VJPs."""

from itertools import accumulate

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
    def forward(ctx, key, value, hidden, norm_key, norm_query, norm_conv, eps, save):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_gate import launch

        tensors = tuple(
            t.contiguous() for t in (key, value, hidden, norm_key, norm_query, norm_conv)
        )
        ctx.set_materialize_grads(False)
        gated, normalized = torch.empty_like(tensors[2]), torch.empty_like(tensors[2])
        kh = qh = stats = None
        if save:
            kh, qh = torch.empty_like(gated), torch.empty_like(gated)
            stats = torch.empty((*gated.shape[:2], 6), device=gated.device, dtype=torch.float32)
        launch(*tensors, gated, normalized, kh, qh, stats, eps)
        if save:
            ctx.save_for_backward(*tensors, gated, kh, qh, stats)
        return gated, normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, d_gated, d_normalized):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_gate import backward

        if d_gated is None and d_normalized is None:
            return (None,) * 8
        grads = backward(ctx.saved_tensors[:6], ctx.saved_tensors[6:], d_gated, d_normalized)
        return (*grads, None, None)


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
        args = (key, value, hidden, norm_key, norm_query, norm_conv)
        save = torch.is_grad_enabled() and any(t.requires_grad for t in args)
        return _PLEGate.apply(*args, eps, save)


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


def _make_offsets(lengths, device):
    return torch.tensor(list(accumulate(lengths, initial=0)), device=device, dtype=torch.int64)


class _PLEConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, state, lengths, dilation, save, offsets):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_conv import launch

        x, weight, state = (t.contiguous() for t in (x, weight, state))
        output, new_state, z = launch(x, weight, state, offsets, lengths, dilation, save=save)
        if save:
            ctx.save_for_backward(x, weight, state, offsets, z)
        ctx.lengths, ctx.dilation = lengths, dilation
        ctx.set_materialize_grads(False)
        return output, new_state

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dstate):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_conv import backward

        if dy is None and dstate is None:
            return (None,) * 7
        x, weight, state, offsets, z = ctx.saved_tensors
        grads = backward(x, weight, state, offsets, ctx.lengths, ctx.dilation, z, dy, dstate)
        return (*grads, None, None, None, None)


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
    """Checked eager convolution. Use PLEDecodePlan for CUDA graph capture."""
    return _ple_conv_cuda(x, weight, lengths, dilation=dilation, state=state, offsets=None)


def _ple_conv_cuda(
    x: Tensor,
    weight: Tensor,
    lengths: tuple[int, ...],
    *,
    offsets,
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
        if offsets is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("checked PLE convolution does not support CUDA graph capture")
            offsets = _make_offsets(lengths, x.device)
        save = torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, state))
        return _PLEConv.apply(x, weight, state, lengths, dilation, save, offsets)


def _project_frozen(embed, weight):
    """Tile output channels only. The frozen embedding needs no gradient."""
    from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton

    # Tree merge grid.y is ceil(M*N/256). For T>32, the Qwen4 key
    # weight gradient alone has 2048*8192 elements, one block too many.
    limit = 65535 * 256
    rows = max(
        embed.shape[0],
        (
            embed.shape[1]
            if weight.requires_grad and torch.is_grad_enabled() and embed.shape[0] > 32
            else 1
        ),
    )
    if rows * weight.shape[0] <= limit:
        return deterministic_gemm_triton(embed, weight.t())
    if rows > limit:
        raise ValueError("split PLE tokens into smaller chunks")
    width = max(1, min(limit // rows, (weight.shape[0] + 1) // 2))
    return torch.cat(
        [deterministic_gemm_triton(embed, part.t()) for part in weight.split(width)], dim=1
    )


def _wide_weight_grad(dy: Tensor, embed: Tensor) -> Tensor:
    """Frozen projection VJP. Forward has checked the int32 product and grid limits."""
    from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel

    k, m = dy.shape
    n = embed.shape[1]
    if not k:
        return embed.new_zeros((m, n))
    # Compact unusual views before taking the transpose so the kernel's int32
    # offsets stay bounded by numel. Ordinary contiguous inputs need no copy.
    a = dy.contiguous().t()
    b = embed.contiguous()
    out = embed.new_empty((m, n), dtype=torch.bfloat16)
    # Only output tiling changes. Each dot walks K in the original 32-element
    # blocks and rounds once, at the final store.
    _det_gemm_fp32_kernel[((m + 31) // 32, (n + 63) // 64)](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=32,
        BLOCK_N=64,
        BLOCK_K=32,
        PROMOTE_INPUTS=True,
    )
    return out


def _wide_project(embed: Tensor, weight: Tensor) -> Tensor:
    """Specialize one short Qwen4 tile, preserving the shared FP32 K loop."""
    from rl_engine.backends.shared.triton.gemm import det_gemm as gemm

    m, k = embed.shape
    n = weight.shape[0]
    if not (
        1 <= m <= 16
        and k == 2048
        and n in (2048, 8192)
        and embed.is_contiguous()
        and weight.is_contiguous()
    ):
        return gemm._triton_gemm_fp32(embed, weight.t())
    b = weight.t()
    out = embed.new_empty((m, n), dtype=torch.float32)
    gemm._det_gemm_fp32_kernel[(1, n // 64)](
        embed,
        b,
        out,
        m,
        n,
        k,
        *embed.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=16,
        BLOCK_N=64,
        BLOCK_K=32,
        PROMOTE_INPUTS=True,
        num_warps=4,
        num_stages=4,
    )
    return out


class _WideProjection(torch.autograd.Function):
    """Reuse the fixed FP32 GEMM for both directions, with a frozen left operand."""

    @staticmethod
    def forward(ctx, embed, weight):
        if embed.requires_grad:
            raise ValueError("PLE table rows must be frozen")
        # The shared FP32 kernel uses signed 32-bit stride products.
        if max(embed.numel(), weight.numel(), embed.shape[0] * weight.shape[0]) >= 2**31:
            raise ValueError("split wide PLE projections into smaller chunks")
        if max(weight.shape) > 65535 * 64:
            raise ValueError("wide projection exceeds the GEMM grid limit")
        ctx.save_for_backward(embed)
        if not embed.shape[0]:
            return embed.new_empty((0, weight.shape[0]), dtype=torch.float32)
        return _wide_project(embed, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        (embed,) = ctx.saved_tensors
        with torch.cuda.device(embed.device):
            return None, _wide_weight_grad(dy, embed)


def _wide_branch(embed, hidden, weights, lengths, dilation, eps, state, mask, offsets=None):
    # Round the convolution input even for prefill. Otherwise the same row
    # would change precision when it crosses a BF16 cache boundary.
    for t in (weights.conv, state):
        if t is not None and (t.device != hidden.device or t.dtype != hidden.dtype):
            raise ValueError("conv and history must match hidden dtype/device")
    key = _WideProjection.apply(embed, weights.key).reshape_as(hidden)
    value = _WideProjection.apply(embed, weights.value)
    x = hidden.float()
    gated, norm = ple_gate_cuda(
        key,
        value,
        x,
        weights.norm_key.float(),
        weights.norm_query.float(),
        weights.norm_conv.float(),
        eps=eps,
    )
    if mask is not None:
        gated = gated * mask[:, None, None]
        norm = norm * mask[:, None, None]
    out, history = _ple_conv_cuda(
        norm.bfloat16().float(),
        weights.conv.float(),
        lengths,
        offsets=offsets,
        dilation=dilation,
        state=None if state is None else state.float(),
    )
    return (x + (gated + out)).bfloat16(), history.bfloat16()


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
    """Shared training and inference arithmetic, including the BF16 cache boundary."""
    return _forward(
        hidden,
        indices,
        weights,
        lengths,
        dilation=dilation,
        eps=eps,
        state=state,
        mask=mask,
        wide=True,
    )


def _forward(
    hidden: Tensor,
    indices: Tensor,
    weights: PLEWeights,
    lengths: tuple[int, ...],
    *,
    dilation: int = 3,
    eps: float = 1e-6,
    state: Tensor | None = None,
    mask: Tensor | None = None,
    wide: bool,
    plan=None,
) -> tuple[Tensor, Tensor]:
    """BF16 PLE operator from global IDs, with reused deterministic projections.

    The default keeps projections, gate, convolution and residual
    arithmetic in FP32, except the BF16 convolution cache boundary. This changes
    output bytes relative to the legacy wide=False tree. Training and decode must
    always select the same profile.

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
        if plan is not None:
            embed = plan._lookup(indices)
        elif torch.cuda.is_current_stream_capturing():
            raise RuntimeError("checked PLE forward does not support CUDA graph capture")
        elif isinstance(weights.table, Tensor) and weights.table.device == hidden.device:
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

        if wide:
            return _wide_branch(
                embed,
                hidden,
                weights,
                lengths,
                dilation,
                eps,
                state,
                mask,
                None if plan is None else plan._offsets,
            )
        if tokens:
            key = _project_frozen(embed, weights.key).reshape_as(hidden)
            value = _project_frozen(embed, weights.value)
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


def _mapped_address(table: Tensor) -> int:
    """Resolve a pinned allocation through the CUDA driver once, outside capture."""
    if table.is_cuda:
        return table.data_ptr()
    if table.device.type != "cpu" or not table.is_pinned():
        raise ValueError("decode needs a CUDA or mapped pinned CPU table")
    import ctypes
    import sys

    driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    address = ctypes.c_uint64()
    # CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3. Registered memory may have
    # a different device address, so never assume the host pointer is valid.
    rc = driver.cuPointerGetAttribute(ctypes.byref(address), 3, ctypes.c_uint64(table.data_ptr()))
    if rc or not address.value:
        raise ValueError(f"pinned PLE shard is not CUDA mapped (driver status {rc})")
    return address.value


class PLEDecodePlan:
    """Fixed-layout rollout. Construct and warm up outside capture on the capture stream.

    Keep the plan, table storage and static graph inputs alive and unmodified in
    shape/placement until the last replay completes. One in-flight call per plan.
    Check invalid_ids on device or at the scheduler boundary before committing
    output or history. A bad ID produces a zero embedding and an invalid flag.
    """

    def __init__(
        self,
        weights: PLEWeights,
        lengths: tuple[int, ...],
        heads: int,
        *,
        dilation: int = 3,
        eps: float = 1e-6,
    ):
        device = weights.key.device
        if device.type != "cuda" or torch.version.hip:
            raise ValueError("PLE decode requires NVIDIA CUDA")
        if (
            not isinstance(lengths, tuple)
            or not lengths
            or any(type(n) is not int or n < 0 for n in lengths)
            or type(heads) is not int
            or heads < 1
            or not 0 < sum(lengths) * heads < 2**31
        ):
            raise ValueError("expected a fixed, nonempty packed decode layout")
        table = weights.table
        if isinstance(table, PLECheckpointTable):
            shards, span, rows = table.shards, table.rows_per_shard, table.logical_rows
        else:
            if table.ndim != 2:
                raise ValueError("expected a two-dimensional PLE table")
            shards, span, rows = (table,), table.shape[0], table.shape[0]
        width = shards[0].shape[1]
        if (
            not rows
            or not 0 < width <= 4096
            or any(
                t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device not in (device, torch.device("cpu"))
                for t in shards
            )
        ):
            raise ValueError("expected contiguous BF16 shards on CPU or the target GPU")
        self._weights, self._lengths = weights, lengths
        self._rows, self._span, self._width = rows, span, width
        self._eps, self._dilation = eps, dilation
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare decode outside capture")
            self._offsets = _make_offsets(lengths, device)
            self._ptrs = torch.tensor(
                [_mapped_address(t) for t in shards], dtype=torch.int64, device=device
            )
            self._embed = torch.empty(
                (sum(lengths), heads * width), device=device, dtype=torch.bfloat16
            )
            self._invalid = torch.empty((sum(lengths), heads), device=device, dtype=torch.bool)
            self._stream = (
                torch.cuda.Stream(device=device) if any(not t.is_cuda for t in shards) else None
            )

    def _lookup(self, ids):
        from rl_engine.backends.shared.triton.embedding.qwen4_ple_lookup import launch_mapped

        if (
            ids.shape != self._invalid.shape
            or ids.device != self._embed.device
            or ids.dtype != torch.int64
            or not ids.is_contiguous()
        ):
            raise ValueError("expected static contiguous CUDA int64 [tokens, heads] IDs")
        args = (self._ptrs, ids, self._embed, self._invalid, self._rows, self._span, self._width)
        if self._stream is None:
            launch_mapped(*args)
        else:
            caller = torch.cuda.current_stream()
            self._stream.wait_stream(caller)
            with torch.cuda.stream(self._stream):
                launch_mapped(*args)
            caller.wait_stream(self._stream)
        return self._embed

    @torch.no_grad()
    def __call__(self, hidden, indices, *, state=None, mask=None):
        """Return residual, new history and per-ID error flags, overwritten on replay."""
        if hidden.device != self._embed.device:
            raise ValueError("hidden must be on the plan device")
        y, h = _forward(
            hidden,
            indices,
            self._weights,
            self._lengths,
            dilation=self._dilation,
            eps=self._eps,
            state=state,
            mask=mask,
            wide=True,
            plan=self,
        )
        return y, h, self._invalid
