# SPDX-License-Identifier: Apache-2.0
"""INK-13 per-token attention sink and output gate, Triton forward/backward.

    out[t, h, d] = (context * sigmoid(gate)) * sigmoid(lse[t, h] - sink[t, h])

Sigmoid is ``1 / (1 + expf(-x))`` with an IEEE division, the same expression
as PyTorch's CUDA sigmoid, so the forward is bit-identical to
``apply_attention_sink_gate``. One program per token row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import LAUNCH_OPTS, mul_rn, require_cuda


@triton.jit
def _sigmoid(x):
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _sink_gate_fwd_kernel(C, LSE, SINK, GATE, OUT, NH, HD, BH: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BH)
    dd = tl.arange(0, BD)
    hmask = hh < NH
    m2 = hmask[:, None] & (dd[None, :] < HD)
    offs = t * NH * HD + hh[:, None] * HD + dd[None, :]
    c = tl.load(C + offs, mask=m2, other=0.0).to(tl.float32)
    g = tl.load(GATE + offs, mask=m2, other=0.0).to(tl.float32)
    lse = tl.load(LSE + t * NH + hh, mask=hmask, other=0.0)
    sink = tl.load(SINK + t * NH + hh, mask=hmask, other=0.0).to(tl.float32)
    scale = _sigmoid(lse - sink)
    out = mul_rn(mul_rn(c, _sigmoid(g)), scale[:, None])
    tl.store(OUT + offs, out, mask=m2)


@triton.jit
def _sink_gate_bwd_kernel(
    C,
    LSE,
    SINK,
    GATE,
    DOUT,
    DC,
    DGATE,
    DLSE,
    DSINK,
    NH,
    HD,
    BH: tl.constexpr,
    BD: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BH)
    dd = tl.arange(0, BD)
    hmask = hh < NH
    m2 = hmask[:, None] & (dd[None, :] < HD)
    offs = t * NH * HD + hh[:, None] * HD + dd[None, :]
    c = tl.load(C + offs, mask=m2, other=0.0).to(tl.float32)
    g = tl.load(GATE + offs, mask=m2, other=0.0).to(tl.float32)
    dy = tl.load(DOUT + offs, mask=m2, other=0.0).to(tl.float32)
    lse = tl.load(LSE + t * NH + hh, mask=hmask, other=0.0)
    sink = tl.load(SINK + t * NH + hh, mask=hmask, other=0.0).to(tl.float32)
    scale = _sigmoid(lse - sink)
    sg = _sigmoid(g)
    da = dy * scale[:, None]
    tl.store(DC + offs, (da * sg).to(DC.dtype.element_ty), mask=m2)
    tl.store(DGATE + offs, (da * c * (1.0 - sg) * sg).to(DGATE.dtype.element_ty), mask=m2)
    dscale = tl.sum(mul_rn(dy, c * sg), axis=1)
    dz = dscale * (1.0 - scale) * scale
    tl.store(DLSE + t * NH + hh, dz, mask=hmask)
    tl.store(DSINK + t * NH + hh, (-dz).to(DSINK.dtype.element_ty), mask=hmask)


def _cfg(heads: int, dim: int) -> dict:
    return {
        "BH": triton.next_power_of_2(heads),
        "BD": triton.next_power_of_2(dim),
        "num_warps": 4,
    }


class _SinkGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, context, lse, sink, gate):  # type: ignore[override]
        tokens, heads, dim = context.shape
        out = torch.empty((tokens, heads, dim), device=context.device, dtype=torch.float32)
        if tokens:
            _sink_gate_fwd_kernel[(tokens,)](
                context, lse, sink, gate, out, heads, dim, **_cfg(heads, dim), **LAUNCH_OPTS
            )
        ctx.save_for_backward(context, lse, sink, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        context, lse, sink, gate = ctx.saved_tensors
        tokens, heads, dim = context.shape
        dc = torch.empty_like(context)
        dgate = torch.empty_like(gate)
        dlse = torch.empty_like(lse)
        dsink = torch.empty_like(sink)
        if tokens:
            _sink_gate_bwd_kernel[(tokens,)](
                context,
                lse,
                sink,
                gate,
                grad_out.contiguous(),
                dc,
                dgate,
                dlse,
                dsink,
                heads,
                dim,
                **_cfg(heads, dim),
                **LAUNCH_OPTS,
            )
        return dc, dlse, dsink, dgate


def attention_sink_gate_triton(
    context: torch.Tensor,
    lse: torch.Tensor,
    sink_logits: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Differentiable fused epilogue; FP32 ``[T, H, D]`` output.

    The caller validates shapes. ``gate_logits`` may be ``[T, H, D]`` or
    ``[T, H*D]``; the gradient is returned in the shape it was given.
    """
    require_cuda(context, lse, sink_logits, gate_logits)
    gate = gate_logits.contiguous()
    gate3 = gate.view(context.shape)
    out = _SinkGateFunction.apply(
        context.contiguous(), lse.contiguous(), sink_logits.contiguous(), gate3
    )
    return out
