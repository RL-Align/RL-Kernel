# SPDX-License-Identifier: Apache-2.0
"""Row-invariant operators of the INK-56 strict Inkling 2 model.

Every operator here gives each token row a result that depends only on that
row's inputs (plus, for the short convolution, the row's own causal history):
no split-K, no shape-dependent kernel choice, no reduction whose tree depends
on the number of rows. Reductions use the fixed pair tree of
``rl_engine.ops.norm.fixed_tree`` or explicit left folds; GEMMs use the pinned
64x64x32 FP32-accumulation Triton tile of ``det_gemm`` (inputs promoted to
FP32, no TF32). Arithmetic and cast points follow Miles' TorchTitan Inkling 2
model (``miles/backends/torchtitan_utils/models/inkling2``).
"""

from __future__ import annotations

import os
from typing import Any, Callable

import torch

from rl_engine.models.inkling2.norm_clip import inkling_l2_clip_strict, inkling_rmsnorm
from rl_engine.models.inkling2.relative_bias import project_relative_logits_strict
from rl_engine.ops.norm.fixed_tree import fixed_sum_last

from .weights import ControllerWeights

GEMM_KERNEL_ID = "rl_engine.triton.det_gemm_fp32[64x64x32,no-split-k,ieee]"
GEMM_BACKEND_ENV = "RL_KERNEL_INKLING2_GEMM_BACKEND"


def gemm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` with FP32 accumulation; arbitrary strides, no operand copies."""
    import triton

    from rl_engine.backends.shared.triton.gemm.det_gemm import (
        _BLOCK_K,
        _BLOCK_M,
        _BLOCK_N,
        _det_gemm_fp32_kernel,
    )

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"GEMM shape mismatch {tuple(a.shape)} @ {tuple(b.shape)}")
    if not a.is_cuda or a.device != b.device:
        raise RuntimeError("strict GEMM requires operands on one CUDA device")
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return c
    grid = (triton.cdiv(m, _BLOCK_M), triton.cdiv(n, _BLOCK_N))
    _det_gemm_fp32_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        PROMOTE_INPUTS=True,
    )
    return c


# Dense-linear GEMM backends (``det_linear`` forward and backward, which also
# covers the router, the experts and the LM head). Each takes ``a`` [M, K] and
# ``b`` [K, N] with arbitrary strides (``b`` is usually ``weight.t()``) and
# returns ``a @ b`` in FP32. A backend must give every output row a value that
# depends only on that row: no split-K, no tile or kernel choice that depends
# on M. Training and inference must select the same backend. The attention
# reference always uses ``gemm_fp32`` (det): its padding invariance relies on
# the sequential K order of that kernel.
_GEMM_BACKENDS: dict[str, tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], str]] = {
    "det": (gemm_fp32, GEMM_KERNEL_ID),
}
# Optional per-backend linear ops that return ``det_linear``'s three products
# already in the requested dtype (the cast done in the kernel epilogue):
# ``forward(x, w, out_dtype)``, ``input_grad(grad, w, dtype)`` and
# ``weight_grad(grad, x, dtype)``. They must give exactly the values of the
# backend's ``fn(...).to(dtype)``: the same FP32 accumulation, rounded once.
_LINEAR_OPS: dict[str, Any] = {}


def register_gemm_backend(
    name: str,
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    kernel_id: str,
    *,
    linear: Any = None,
) -> None:
    """Make ``fn`` selectable with ``RL_KERNEL_INKLING2_GEMM_BACKEND=<name>``.

    ``linear`` optionally gives ``det_linear`` fused-cast ops for this backend;
    its ``kernel_id`` (when present) replaces ``kernel_id`` in the evidence.
    """
    if not kernel_id:
        raise ValueError("GEMM backend needs a kernel_id")
    if linear is not None:
        kernel_id = getattr(linear, "kernel_id", kernel_id)
        _LINEAR_OPS[name] = linear
    else:
        _LINEAR_OPS.pop(name, None)
    _GEMM_BACKENDS[name] = (fn, kernel_id)


def _register_tc() -> None:
    """ink56-moe-kernels' tensor-core backend under its env-contract name ``tc``.

    ``det_linear`` uses its fused-cast ops (BF16 straight from the epilogue);
    the values equal ``fast_gemm_fp32(...).to(dtype)``.
    """
    from rl_engine.models.inkling2.dense_linear import (
        FAST_GEMM_KERNEL_ID,
        FAST_LINEAR_OPS,
        fast_gemm_fp32,
    )

    register_gemm_backend("tc", fast_gemm_fp32, FAST_GEMM_KERNEL_ID, linear=FAST_LINEAR_OPS)


def _backend_name() -> str:
    from .arith import backend_names

    name = backend_names()["gemm"]
    if name == "tc" and name not in _GEMM_BACKENDS:
        _register_tc()
    return name


def _linear_gemm() -> tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], str]:
    name = _backend_name()
    try:
        return _GEMM_BACKENDS[name]
    except KeyError:
        # No silent fallback: an unknown backend is a configuration error.
        raise KeyError(
            f"{GEMM_BACKEND_ENV}={name!r} is not registered: {sorted(_GEMM_BACKENDS)}"
        ) from None


def _linear_ops() -> Any:
    """The selected backend's fused-cast linear ops, or None."""
    name = _backend_name()
    _linear_gemm()  # same error for an unknown backend
    return _LINEAR_OPS.get(name)


def gemm_kernel_id() -> str:
    """Kernel id of the dense-linear GEMM backend selected right now."""
    return _linear_gemm()[1]


def linear_gemm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in FP32 through the selected dense-linear backend."""
    return _linear_gemm()[0](a, b)


class _DetMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return gemm_fp32(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        da = db = None
        if ctx.needs_input_grad[0]:
            da = gemm_fp32(grad, b.t()).to(a.dtype)
        if ctx.needs_input_grad[1]:
            db = gemm_fp32(a.t(), grad).to(b.dtype)
        return da, db


def det_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable ``a @ b`` with an FP32 result through the pinned GEMM tile."""
    return _DetMatmul.apply(a, b)


class _DetLinear(torch.autograd.Function):
    """``x @ w.T`` accumulated in FP32, one cast to ``out_dtype``."""

    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        ctx.save_for_backward(x, weight)
        ops = _linear_ops()
        ctx.ops = ops
        if ops is not None:
            return ops.forward(x, weight, out_dtype)
        return linear_gemm_fp32(x, weight.t()).to(out_dtype)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        ops = ctx.ops
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if ops is not None:
                dx = ops.input_grad(grad, weight, x.dtype)
            else:
                dx = linear_gemm_fp32(grad, weight).to(x.dtype)
        if ctx.needs_input_grad[1]:
            if ops is not None:
                dw = ops.weight_grad(grad, x, weight.dtype)
            else:
                dw = linear_gemm_fp32(grad.t(), x).to(weight.dtype)
        return dx, dw, None


def det_linear(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """BF16 linear (Miles ``F.linear`` / ``Linear``): FP32 accumulate, one cast."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("strict linear expects BF16 input and weight")
    return _DetLinear.apply(x, weight, out_dtype)


class PackedWeights:
    """``torch.cat`` of weight groups, held in buffers that are refreshed in place.

    For an engine that sees every weight update: it must call :meth:`refresh` after
    each one, outside any graph capture, or the buffers keep the old values.  A
    buffer never moves, so a captured graph that reads it sees the refreshed values.
    """

    def __init__(self, groups: list[list[torch.Tensor]]):
        self.groups = [list(g) for g in groups]
        with torch.inference_mode(False), torch.no_grad():  # writable in any mode
            self.buffers = [
                g[0].new_empty((sum(w.shape[0] for w in g), *g[0].shape[1:])) for g in self.groups
            ]
        self.refresh()

    def refresh(self) -> None:
        with torch.no_grad():
            for group, buffer in zip(self.groups, self.buffers, strict=True):
                torch.cat(group, out=buffer)


def det_linear_multi(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    out_dtype: torch.dtype = torch.bfloat16,
    cat: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Several linears on one input as one GEMM over the concatenated weights.

    Output columns are independent in every registered backend (fixed tile, K
    order per element), so each result equals ``det_linear(x, w)`` bit for bit;
    only ``dX`` is reduced in one GEMM. The weights are concatenated on every
    call unless the caller passes ``cat``, their concatenation: an engine may
    update a weight in place through a different tensor object
    (``param.data.copy_``) that no cache here could see, so only the engine can
    keep one current (:class:`PackedWeights`).
    """
    if cat is None or (torch.is_grad_enabled() and any(w.requires_grad for w in weights)):
        cat = torch.cat(weights)
    out = det_linear(x, cat, out_dtype)
    widths = [w.shape[0] for w in weights]
    if out.is_cuda and not out.requires_grad:
        from rl_engine.backends.shared.triton.inkling2_ws1.column_split import column_split

        parts = column_split(out, widths)  # the four copies below in one launch
        if parts is not None:
            return parts
    return [part.contiguous() for part in out.split(widths, dim=1)]


def fold_last(values: torch.Tensor) -> torch.Tensor:
    """Left fold over a short last axis (route slots): ``((v0 + v1) + v2) + ...``."""
    acc = values[..., 0]
    for i in range(1, values.shape[-1]):
        acc = acc + values[..., i]
    return acc


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype=torch.bfloat16):
    """``F.rms_norm(x.float(), weight.float(), eps).to(out_dtype)`` with the row Triton kernel."""
    return inkling_rmsnorm(x, weight, eps=eps, out_dtype=out_dtype)


def l2_clip(x, *, threshold: float, scale=None, output_scale=None) -> torch.Tensor:
    """Miles ``QKL2Clip``: FP32 scale, fixed-tree head norm, clip, cast; optional tau.

    One fused Triton kernel (ink56-ops-kernels), bit-identical to ``inkling_l2_clip``.
    """
    return inkling_l2_clip_strict(x, threshold=threshold, scale=scale, output_scale=output_scale)


def relative_logits(r: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """``einsum('thd,de->the', r, proj.bf16)``: FP32 channel-order fold, one BF16 cast.

    Triton kernel of ink56-ops-kernels with ``exact=True`` (bit-identical to the
    eager fold of ``project_relative_logits``) for the released geometry
    (d_rel 16, extent 1024); other geometries run that eager fold directly.
    """
    if r.shape[-1] == 16 and proj.shape == (16, 1024):
        return project_relative_logits_strict(r, proj, exact=True)
    # Other geometries (small test models): the same channel-order fold, eager.
    w = proj.to(r.dtype).float()
    rf = r.float()
    out = rf[..., 0:1] * w[0]
    for channel in range(1, w.shape[0]):
        out = out + rf[..., channel : channel + 1] * w[channel]
    return out.to(r.dtype)


def message_controller(
    destination: torch.Tensor, message: torch.Tensor, weights: ControllerWeights, eps: float
) -> torch.Tensor:
    """Miles ``MessageController``: ``(1 - tanh(forget)) * dst + tanh(gain) * msg`` in FP32."""
    pair = torch.stack((destination.float(), message.float()), dim=1)
    normalized = rmsnorm(pair, None, eps, out_dtype=torch.float32)
    hidden = det_linear(normalized.flatten(1).bfloat16(), weights.down)
    gain = det_linear(hidden, weights.gain).float()
    forget = det_linear(hidden, weights.forget).float()
    return (1.0 - torch.tanh(forget)) * destination.float() + torch.tanh(gain) * message.float()


def short_conv(
    x: torch.Tensor,
    history: torch.Tensor,
    positions: torch.Tensor,
    kernel: torch.Tensor,
    *,
    dynamic: torch.Tensor | None = None,
    heads: int = 1,
) -> torch.Tensor:
    """Miles ``ShortConv`` for packed rows with an explicit causal history.

    ``x`` is ``[N, C]``; ``history`` is ``[N, taps - 1, C]`` where slot
    ``lag - 1`` holds the input ``lag`` rows back in the same document (any
    finite value where ``positions < lag``: it is masked to zero exactly as
    Miles masks with ``positions >= lag``). Static kernels are
    ``[C, 1, taps]`` (tap ``taps - 1`` is the current row); dynamic ones are
    ``static_w [taps, C]`` plus per-token per-head ``dynamic [N, heads * taps]``.
    The residual tap starts the FP32 accumulator; lags are added newest first,
    then the result is scaled by ``(taps + 1) ** -0.5`` (``(2 taps + 1) ** -0.5``
    for dynamic) and cast once to the input dtype.
    """
    xf = x.float()
    if dynamic is None:
        taps = kernel.shape[-1]
        static = kernel.squeeze(1).to(x.dtype).float()
        scale = (taps + 1) ** -0.5
    else:
        taps = kernel.shape[0]
        static = kernel.float()
        coeff = dynamic.float().view(x.shape[0], heads, taps)
        head_dim = x.shape[-1] // heads
        scale = (2 * taps + 1) ** -0.5
    acc = xf
    for lag in range(taps):
        shifted = xf if lag == 0 else history[:, lag - 1].float()
        # Miles multiplies by the mask; a select gives the same value for finite
        # history and keeps stale engine rows (possibly NaN) out of the result.
        shifted = torch.where((positions >= lag).unsqueeze(-1), shifted, 0.0)
        if dynamic is None:
            tap = static[:, taps - 1 - lag]
        else:
            tap = static[lag] + coeff[:, :, lag].repeat_interleave(head_dim, dim=-1)
        acc = acc + shifted * tap
    return (acc * scale).to(x.dtype)


def route(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    select: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid top-k router; returns (expert ids [N, k] int64, route weights [N, k] FP32).

    Logits are a BF16 GEMM with an FP32 result (Miles ``HiMidLoLinear``).
    The bias only orders experts; ties keep the lower expert ID (stable
    descending sort). Selected unbiased scores are normalized by a left-fold
    sum plus 1e-20 and multiplied by ``route_scale``.

    ``select`` (routing replay) maps the router's own ids to the ids to use; the weights are
    then this call's scores of those ids. Ids it returns unchanged give unchanged bits.
    """
    logits = det_linear(x, weight, out_dtype=torch.float32)
    scores = torch.sigmoid(logits)
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.shape[-1] <= 1024
        and not scores.requires_grad  # the fused kernel has no backward
    ):
        from rl_engine.backends.shared.triton.inkling2_ws1.router_topk import route_topk_weights

        ids, weights = route_topk_weights(scores.detach(), bias, top_k, route_scale)
        if select is None:
            return ids, weights
    else:
        choice = scores.detach() + bias.float()
        ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :top_k]
    if select is not None:
        ids = select(ids)
    selected = scores.gather(1, ids)
    weights = selected / (fold_last(selected) + 1e-20).unsqueeze(-1) * route_scale
    return ids, weights


def softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Miles ``SoftcappedSwiGLU`` on interleaved ``[..., 2F]`` rows (even = gate, odd = up)."""
    gate = gate_up[..., 0::2].float()
    up = gate_up[..., 1::2].float()
    capped_gate = gate_cap * torch.tanh(gate / gate_cap)
    capped_up = up_cap * torch.tanh(up / up_cap)
    return (capped_gate * torch.sigmoid(gate) * capped_up).to(gate_up.dtype)


def lm_head_logits(hidden: torch.Tensor, unembed: torch.Tensor, valid: int, cap: float):
    """FP32 logits over the valid vocabulary, then ``cap * tanh(x / cap)``."""
    raw = det_linear(hidden, unembed[:valid], out_dtype=torch.float32)
    return cap * torch.tanh(raw / cap)


def selected_logprob(capped_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Batch-invariant Triton selected-token log-softmax (temperature 1, ignore -100).

    The eager target-range check (a host sync) runs only with
    ``RL_KERNEL_INKLING2_STRICT_DEBUG=1``; the kernel call is the same either way.
    """
    from rl_engine.models.inkling2.lm_head_logprob import selected_logprob as _selected

    if os.environ.get("RL_KERNEL_INKLING2_STRICT_DEBUG") == "1":
        return _selected(capped_logits, targets)
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )

    return TritonBatchInvariantLogpOp()(capped_logits, targets, ignore_index=-100)


__all__ = [
    "GEMM_BACKEND_ENV",
    "GEMM_KERNEL_ID",
    "det_linear",
    "det_linear_multi",
    "PackedWeights",
    "det_matmul",
    "gemm_fp32",
    "gemm_kernel_id",
    "linear_gemm_fp32",
    "register_gemm_backend",
    "fixed_sum_last",
    "fold_last",
    "l2_clip",
    "lm_head_logits",
    "message_controller",
    "relative_logits",
    "rmsnorm",
    "route",
    "selected_logprob",
    "short_conv",
    "softcapped_swiglu",
]
