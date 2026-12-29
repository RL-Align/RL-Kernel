# SPDX-License-Identifier: Apache-2.0
"""INK-10 / INK-16 batch-invariant short convolutions on packed rows (INK-56).

Semantics follow Miles' TorchTitan ``ShortConv``
(``miles/backends/torchtitan_utils/models/inkling2/layers.py``): a causal
depthwise convolution with a residual tap, scaled by ``(K + 1) ** -0.5``
(static, INK-10) or ``(2K + 1) ** -0.5`` (dynamic K/V, INK-16), where the
dynamic kernel is ``static_w[lag] + F.linear(dynamic_input, weight_proj)``
per token and per head. Documents restart where ``positions`` restart.

Unlike the older ``[batch, time, hidden]`` contracts in ``short_conv.py`` and
``dynamic_kv_conv.py`` (kept as references), these entry points take packed
``[tokens, channels]`` rows, optional ``cu_seqlens`` chunks with a carried
state (chunked prefill / decode), return the next state, and differentiate
through the state. Every element is computed with the same FP32 expression
whatever the packing, so a full buffer, a chunked prefill and a decode step
give bit-identical rows.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.inkling2_ws1.conv import (
    KERNEL_ID,
    ConvSpec,
    _seq_ids,
    short_conv_backward,
    short_conv_forward,
)
from rl_engine.backends.shared.triton.inkling2_ws1.conv_indexed import (
    short_conv_forward_indexed,
    short_conv_forward_indexed_pair,
)

KERNEL_SIZE = 4


def short_conv_scale(kernel_size: int, *, dynamic: bool) -> float:
    return (2 * kernel_size + 1) ** -0.5 if dynamic else (kernel_size + 1) ** -0.5


class _PackedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, state, weight, static_w, coef, positions, cu_seqlens, seq_ids, spec):
        out, next_state = short_conv_forward(
            spec, x, positions, seq_ids, cu_seqlens, state, weight, static_w, coef
        )
        ctx.spec = spec
        ctx.save_for_backward(x, state, weight, static_w, coef, positions, cu_seqlens, seq_ids)
        ctx.set_materialize_grads(False)
        return out, next_state

    @staticmethod
    def backward(ctx, grad_out, grad_next):
        x, state, weight, static_w, coef, positions, cu_seqlens, seq_ids = ctx.saved_tensors
        spec: ConvSpec = ctx.spec
        if grad_out is None:
            grad_out = torch.zeros_like(x)
        need_state = state is not None and ctx.needs_input_grad[1]
        grad_x, grad_state, tap_grad, grad_coef = short_conv_backward(
            spec,
            grad_out,
            grad_next,
            x,
            positions,
            seq_ids,
            cu_seqlens,
            state,
            weight,
            static_w,
            coef,
            need_state_grad=need_state,
        )
        grad_weight = grad_static = grad_c = None
        if weight is not None and ctx.needs_input_grad[2]:
            # Miles: weight.squeeze(1).to(x.dtype).float(); tap lag reads column K-1-lag.
            grad_weight = (
                tap_grad.flip(0).t().to(x.dtype).to(weight.dtype).reshape(weight.shape).contiguous()
            )
        if static_w is not None and ctx.needs_input_grad[3]:
            grad_static = tap_grad.to(static_w.dtype)
        if coef is not None and ctx.needs_input_grad[4]:
            grad_c = grad_coef.to(coef.dtype)
        return grad_x, grad_state, grad_weight, grad_static, grad_c, None, None, None, None


def _check_common(x, positions, cu_seqlens, state, kernel_size):
    if x.ndim != 2 or not x.is_cuda:
        raise ValueError("short-conv input must be a CUDA [tokens, channels] tensor")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("short-conv input must be BF16, FP16 or FP32")
    if positions.shape != x.shape[:1] or positions.device != x.device:
        raise ValueError("positions must be [tokens] on the input device")
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must be int32 or int64")
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.device != x.device:
            raise ValueError("cu_seqlens must be a [num_seqs + 1] tensor on the input device")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise TypeError("cu_seqlens must be int32 or int64")
    if state is not None:
        if cu_seqlens is None:
            raise ValueError("a carried state needs cu_seqlens")
        expected = (cu_seqlens.numel() - 1, kernel_size - 1, x.shape[1])
        if tuple(state.shape) != expected or state.dtype != x.dtype or state.device != x.device:
            raise ValueError(f"state must be {expected} in the input dtype and device")


def _run(x, positions, cu_seqlens, state, weight, static_w, coef, *, kernel_size, heads):
    dynamic = static_w is not None
    spec = ConvSpec(
        x,
        kernel_size=kernel_size,
        dynamic=dynamic,
        heads=heads,
        cu_seqlens=cu_seqlens,
        state=state,
        scale=short_conv_scale(kernel_size, dynamic=dynamic),
    )
    x = x.contiguous()
    positions = positions.contiguous()
    seq_ids = None
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.contiguous()
        seq_ids = _seq_ids(cu_seqlens, x.shape[0])
    if state is not None:
        state = state.contiguous()
    return _PackedShortConv.apply(
        x, state, weight, static_w, coef, positions, cu_seqlens, seq_ids, spec
    )


def inkling_short_conv(
    x: torch.Tensor,
    positions: torch.Tensor,
    weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INK-10 static short convolution (Miles ``ShortConv(dynamic=False)``).

    ``x`` is ``[T, C]``; ``weight`` is ``[C, 1, K]`` or ``[C, K]`` (tap
    ``K - 1`` multiplies the current row) and is rounded to ``x.dtype`` as Miles
    does. Without ``cu_seqlens`` the buffer is one chunk with no history;
    with it, ``state[n, j]`` holds the input ``j + 1`` rows before chunk ``n``.
    Returns ``(out [T, C], next_state [N, K-1, C])``.
    """
    kernel_size = weight.shape[-1]
    _check_common(x, positions, cu_seqlens, state, kernel_size)
    if weight.shape not in ((x.shape[1], 1, kernel_size), (x.shape[1], kernel_size)):
        raise ValueError("static short-conv weight must be [C, 1, K] or [C, K]")
    if weight.device != x.device or not weight.is_floating_point():
        raise ValueError("static short-conv weight must be a floating tensor on the input device")
    w = weight.reshape(x.shape[1], kernel_size)
    if not w.is_contiguous():
        w = w.contiguous()
    return _run(x, positions, cu_seqlens, state, w, None, None, kernel_size=kernel_size, heads=1)


def dynamic_conv_coefficients(dynamic_input: torch.Tensor, weight_proj: torch.Tensor):
    """``F.linear(dynamic_input.bf16, weight_proj.bf16)`` on the pinned det-GEMM tile (INK-09)."""
    from rl_engine.models.inkling2.qkv_projection import _FixedFP32Linear

    if dynamic_input.dtype != torch.bfloat16:
        dynamic_input = dynamic_input.to(torch.bfloat16)
    return _FixedFP32Linear.apply(dynamic_input, weight_proj.to(torch.bfloat16))


def inkling_dynamic_kv_conv(
    x: torch.Tensor,
    positions: torch.Tensor,
    static_w: torch.Tensor,
    weight_proj: torch.Tensor,
    dynamic_input: torch.Tensor,
    *,
    heads: int,
    cu_seqlens: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INK-16 dynamic K/V convolution, coefficient generation included.

    ``static_w`` is ``[K, C]`` (used in FP32), ``weight_proj`` is
    ``[heads * K, D]`` and ``dynamic_input`` is ``[T, D]`` (the K or V layer
    input). Coefficients are the BF16 ``dynamic_input @ weight_proj.T`` from
    :func:`dynamic_conv_coefficients`; everything else as
    :func:`inkling_short_conv`.
    """
    kernel_size = static_w.shape[0]
    _check_common(x, positions, cu_seqlens, state, kernel_size)
    if static_w.shape != (kernel_size, x.shape[1]) or static_w.device != x.device:
        raise ValueError("static_w must be [K, C] on the input device")
    if weight_proj.shape[0] != heads * kernel_size:
        raise ValueError("weight_proj must be [heads * K, D]")
    if dynamic_input.shape != (x.shape[0], weight_proj.shape[1]):
        raise ValueError("dynamic_input must be [T, D] matching weight_proj")
    coef = dynamic_conv_coefficients(dynamic_input, weight_proj)
    return inkling_dynamic_conv_with_coefficients(
        x, positions, static_w, coef, heads=heads, cu_seqlens=cu_seqlens, state=state
    )


def inkling_dynamic_conv_with_coefficients(
    x: torch.Tensor,
    positions: torch.Tensor,
    static_w: torch.Tensor,
    coef: torch.Tensor,
    *,
    heads: int,
    cu_seqlens: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic convolution with precomputed ``coef [T, heads * K]`` coefficients."""
    kernel_size = static_w.shape[0]
    _check_common(x, positions, cu_seqlens, state, kernel_size)
    if coef.shape != (x.shape[0], heads * kernel_size) or coef.device != x.device:
        raise ValueError("coefficients must be [T, heads * K] on the input device")
    if x.shape[1] % heads:
        raise ValueError("channels must divide into heads")
    return _run(
        x,
        positions,
        cu_seqlens,
        state,
        None,
        static_w.contiguous(),
        coef.contiguous(),
        kernel_size=kernel_size,
        heads=heads,
    )


_SEQ_IDS_LAST: list = []


def _cached_seq_ids(cu_seqlens: torch.Tensor, tokens: int) -> torch.Tensor:
    """``_seq_ids`` once per layout: a forward calls the in-place convolution 192 times with the
    same ``cu_seqlens`` object, and each ``_seq_ids`` is three tiny launches. Keyed on the tensor
    object itself (held alive here), so a new layout never sees an old answer."""
    if _SEQ_IDS_LAST:
        cu, n, ids = _SEQ_IDS_LAST[0]
        if cu is cu_seqlens and n == tokens:
            return ids
    ids = _seq_ids(cu_seqlens, tokens)
    _SEQ_IDS_LAST[:] = [(cu_seqlens, tokens, ids)]
    return ids


def _run_indexed(
    x, positions, cu_seqlens, state_ref, weight, static_w, coef, *, kernel_size, heads, launch=None
):
    """Inference-only: the carried state is ``pool[rows]`` of ``state_ref = (pool, rows, keep)``,
    read where ``keep`` is non-zero (``None``: everywhere) and rewritten in place."""
    if torch.is_grad_enabled() and (x.requires_grad or coef is not None and coef.requires_grad):
        raise RuntimeError("the in-place state convolution is inference only")
    pool, rows, keep = state_ref
    if cu_seqlens is None or rows.numel() != cu_seqlens.numel() - 1:
        raise ValueError("an indexed state needs cu_seqlens with one row per sequence")
    if pool.dtype != x.dtype or pool.device != x.device:
        raise ValueError("the state pool must be in the input dtype and device")
    dynamic = static_w is not None
    spec = ConvSpec(
        x,
        kernel_size=kernel_size,
        dynamic=dynamic,
        heads=heads,
        cu_seqlens=cu_seqlens,
        state=pool,
        scale=short_conv_scale(kernel_size, dynamic=dynamic),
    )
    cu = cu_seqlens.contiguous()
    return short_conv_forward_indexed(
        spec,
        x.contiguous(),
        positions.contiguous(),
        _cached_seq_ids(cu, x.shape[0]),
        cu,
        pool,
        rows,
        keep,
        weight,
        static_w,
        coef,
        launch=launch,
    )


def inkling_short_conv_indexed(x, positions, weight, *, cu_seqlens, state_ref, launch=None):
    """``inkling_short_conv`` with the state read from and written to a pool in place;
    returns only ``out``."""
    kernel_size = weight.shape[-1]
    _check_common(x, positions, cu_seqlens, None, kernel_size)
    w = weight.reshape(x.shape[1], kernel_size).contiguous()
    return _run_indexed(
        x,
        positions,
        cu_seqlens,
        state_ref,
        w,
        None,
        None,
        kernel_size=kernel_size,
        heads=1,
        launch=launch,
    )


def inkling_dynamic_conv_with_coefficients_indexed(
    x, positions, static_w, coef, *, heads, cu_seqlens, state_ref, launch=None
):
    """``inkling_dynamic_conv_with_coefficients`` with an in-place pooled state; returns ``out``."""
    kernel_size = static_w.shape[0]
    _check_common(x, positions, cu_seqlens, None, kernel_size)
    if coef.shape != (x.shape[0], heads * kernel_size) or x.shape[1] % heads:
        raise ValueError("coefficients must be [T, heads * K] and channels divide into heads")
    return _run_indexed(
        x,
        positions,
        cu_seqlens,
        state_ref,
        None,
        static_w.contiguous(),
        coef.contiguous(),
        kernel_size=kernel_size,
        heads=heads,
        launch=launch,
    )


def _run_indexed_pair(
    xs, positions, cu_seqlens, state_refs, weights, static_ws, coefs, *, kernel_size, heads, launch
):
    """Two streams of one visit through the in-place convolution in one launch pair."""
    if torch.is_grad_enabled() and any(x.requires_grad for x in xs):
        raise RuntimeError("the in-place state convolution is inference only")
    (pool0, rows, keep), (pool1, rows1, keep1) = state_refs
    if rows1 is not rows or keep1 is not keep:
        raise ValueError("both streams must address the same rows")
    if cu_seqlens is None or rows.numel() != cu_seqlens.numel() - 1:
        raise ValueError("an indexed state needs cu_seqlens with one row per sequence")
    if any(
        p.dtype != x.dtype or p.device != x.device for p, x in zip((pool0, pool1), xs, strict=True)
    ):
        raise ValueError("the state pools must be in the input dtype and device")
    dynamic = static_ws[0] is not None
    spec = ConvSpec(
        xs[0],
        kernel_size=kernel_size,
        dynamic=dynamic,
        heads=heads,
        cu_seqlens=cu_seqlens,
        state=pool0,
        scale=short_conv_scale(kernel_size, dynamic=dynamic),
    )
    cu = cu_seqlens.contiguous()
    return short_conv_forward_indexed_pair(
        spec,
        (xs[0].contiguous(), xs[1].contiguous()),
        positions.contiguous(),
        _cached_seq_ids(cu, xs[0].shape[0]),
        cu,
        (pool0, pool1),
        rows,
        keep,
        weights,
        static_ws,
        coefs,
        launch=launch,
    )


def inkling_short_conv_indexed_pair(xs, positions, weights, *, cu_seqlens, state_refs, launch=None):
    """``inkling_short_conv_indexed`` for the k and v streams in one launch; returns two outputs."""
    kernel_size = weights[0].shape[-1]
    for x in xs:
        _check_common(x, positions, cu_seqlens, None, kernel_size)
    ws = tuple(
        w.reshape(x.shape[1], kernel_size).contiguous() for w, x in zip(weights, xs, strict=True)
    )
    return _run_indexed_pair(
        xs, positions, cu_seqlens, state_refs, ws, (None, None), (None, None),
        kernel_size=kernel_size, heads=1, launch=launch,
    )  # fmt: skip


def inkling_dynamic_conv_with_coefficients_indexed_pair(
    xs, positions, static_ws, coefs, *, heads, cu_seqlens, state_refs, launch=None
):
    """The dynamic-tap form of ``inkling_short_conv_indexed_pair``."""
    kernel_size = static_ws[0].shape[0]
    for x, coef in zip(xs, coefs, strict=True):
        _check_common(x, positions, cu_seqlens, None, kernel_size)
        if coef.shape != (x.shape[0], heads * kernel_size) or x.shape[1] % heads:
            raise ValueError("coefficients must be [T, heads * K] and channels divide into heads")
    return _run_indexed_pair(
        xs, positions, cu_seqlens, state_refs, (None, None),
        tuple(w.contiguous() for w in static_ws), tuple(c.contiguous() for c in coefs),
        kernel_size=kernel_size, heads=heads, launch=launch,
    )  # fmt: skip


def short_conv_rows(
    x: torch.Tensor,
    history: torch.Tensor,
    positions: torch.Tensor,
    kernel: torch.Tensor,
    *,
    dynamic: torch.Tensor | None = None,
    heads: int = 1,
) -> torch.Tensor:
    """Row-history form: each row carries its own ``history [N, K-1, C]`` (decode).

    Same arguments as the strict model's ``ops.short_conv``: static ``kernel``
    ``[C, 1, K]``, or ``static_w [K, C]`` plus BF16 ``dynamic [N, heads * K]``.
    Each row is its own chunk, so the rows are bit-identical to the same
    tokens inside a full packed buffer.
    """
    rows = x.shape[0]
    cu = torch.arange(rows + 1, device=x.device, dtype=torch.int32)
    if dynamic is None:
        out, _ = inkling_short_conv(x, positions, kernel, cu_seqlens=cu, state=history)
    else:
        out, _ = inkling_dynamic_conv_with_coefficients(
            x, positions, kernel, dynamic, heads=heads, cu_seqlens=cu, state=history
        )
    return out


def miles_short_conv_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    static_w: torch.Tensor | None = None,
    coef: torch.Tensor | None = None,
    heads: int = 1,
) -> torch.Tensor:
    """Eager transcription of Miles ``ShortConv.forward`` (one packed buffer, no state).

    ``coef`` is the already-projected BF16 ``[T, heads * K]`` dynamic kernel.
    """
    import torch.nn.functional as F

    x_f = x.float()
    dynamic = static_w is not None
    if static_w is not None:
        assert coef is not None
        width = static_w.shape[0]
        dyn = coef.float().view(x.shape[0], heads, width)
        static = static_w.float()
        head_dim = x.shape[-1] // heads
    else:
        assert weight is not None
        width = weight.shape[-1]
        static = weight.reshape(x.shape[1], width).to(x.dtype).float()
    acc = x_f
    for lag in range(width):
        # Miles writes F.pad(x_f[:-lag], ...); padding first also handles T < lag.
        shifted = x_f if lag == 0 else F.pad(x_f, (0, 0, lag, 0))[: x.shape[0]]
        shifted = shifted * (positions >= lag).unsqueeze(-1)
        if dynamic:
            kernel = static[lag] + dyn[:, :, lag].repeat_interleave(head_dim, dim=-1)
        else:
            kernel = static[:, width - 1 - lag]
        acc = acc + shifted * kernel
    return (acc * short_conv_scale(width, dynamic=dynamic)).to(x.dtype)


__all__ = [
    "KERNEL_ID",
    "KERNEL_SIZE",
    "dynamic_conv_coefficients",
    "inkling_dynamic_conv_with_coefficients",
    "inkling_dynamic_kv_conv",
    "inkling_short_conv",
    "miles_short_conv_reference",
    "short_conv_rows",
    "short_conv_scale",
]
