# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 dense MLPs with unmerged LoRA (RFC #1015 row 17).

Released arithmetic
-------------------
* Pro ``MLP`` (block 0 video FFN 4096 -> 24576, condition streams 4096 -> 16320):
  ``fc2(gelu(fc1(x)))``, exact-erf GELU on the bf16 hidden, no bias.
* Mini ``GatedMLP`` (4096 -> 2 x 10880): ``gate, up = fc1(x).chunk(2)`` (gate first),
  ``bf16(silu(gate32) * up32)``, then ``fc2``.

The activations are PyTorch's own elementwise kernels (``F.gelu``, ``F.silu`` and
their ``aten`` backward ops), the exact ops the released modules run. An
elementwise op computes each element from that element alone, so it is batch-,
position- and packing-invariant as it stands; per the reuse rule nothing is
re-implemented. (A Triton GELU is *not* bitwise: Triton's bundled libdevice
``erf`` uses different coefficients from the CUDA 13.0 ``__nv_erff`` PyTorch is
compiled against, about 1.4% of bf16 outputs differ for ``|x / sqrt 2| >= 1.003``.)

GEMMs (``gemm=``)
-----------------
Every product is main's fixed-config, no-split-K Triton GEMM
(``det_gemm._det_gemm_fp32_kernel``: 64x64x32 tiles, one program per output tile,
K walked in order, fp32 accumulate), so each output row is independent of the
other rows (batch-, position- and packing-invariant):

* ``"tc"`` (default): bf16 operands on tensor cores. Deterministic and invariant on a
  given GPU. The in-MMA addition order is the architecture's, so equal bytes across
  GPUs are not guaranteed; in the row 17 gate the forward digests did match between
  B200 and H100 (3 of 3 shapes). Products with an fp32 operand (the LoRA ``z`` /
  ``dz`` terms) use ``"ieee"``.
* ``"ieee"``: operands widened to fp32, ``fma`` in k order (no tensor cores).
  Deterministic and invariant on a given GPU, but not portable: in the row 17 gate
  every ``ieee`` digest (and every LoRA ``dA`` digest, which goes through this path)
  differed between B200 and H100. Forward at T = 3072 costs 6-9x cuBLAS on B200 and
  39-59x on H100.
* ``"torch"``: ``F.linear`` (cuBLAS), the released GEMM. Bitwise the released module
  but not batch-invariant; forward only, no LoRA. Used to show that the strict path
  differs from the release only in its GEMMs.

Main's CUDA ``det_gemm`` (cuBLASLt no-split-K / native SM90 kernel) is SM90-only and
needs the compiled extension, so it is not a B200 path; its Triton sibling above is.

LoRA (``h3-parallel-lora`` arithmetic, unmerged)
-----------------------------------------------
``y = bf16(x W^T + s * ((x A^T) B^T))`` with frozen ``W``, trainable ``A [r, K]`` and
``B [N, r]``: ``z = x A^T`` stays fp32, base and low-rank terms are fp32 GEMM outputs
added in fp32, one rounding. Backward: ``dz = s * dy B``, ``dB = s * dy^T z``,
``dA = dz^T x``, ``dx = dy W + dz A``; token sums run in ascending token order.

Backward
--------
``d_act = dy W2 (+ LoRA)`` (fp32) -> activation VJP in fp32
(``aten.gelu_backward`` / ``aten.silu_backward``) -> ``d_h``. With ``gemm="tc"``
``d_h`` is rounded to bf16 for the tensor-core GEMMs (the precision eager autograd
uses); with ``"ieee"`` it stays fp32. Parameter gradients are computed only when
autograd asks for them.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
import triton
from torch import Tensor

from rl_engine.backends.shared.triton.gemm import det_gemm as _det_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward

Gemm = Literal["tc", "ieee", "torch"]
Kind = Literal["gelu", "swiglu"]
F32 = torch.float32
BF = torch.bfloat16
GEMM_CONTRACT = {
    "tc": "rlkernel.det_gemm.triton_fp32acc.64x64x32.bf16-tensorcore",
    "ieee": "rlkernel.det_gemm.triton_fp32acc.64x64x32.ieee",
    "torch": "torch.nn.functional.linear(cuBLAS)",
}


class LoRA(NamedTuple):
    """Unmerged adapter ``W + scale * B A``: ``a`` is ``[r, K]``, ``b`` is ``[N, r]``."""

    a: Tensor
    b: Tensor
    scale: float


# ----------------------------------------------------------------------------- GEMM


def mm(a: Tensor, b: Tensor, gemm: Gemm) -> Tensor:
    """``a [M, K] @ b [K, N]`` -> fp32 through main's fixed-order Triton GEMM (any strides)."""
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"GEMM K mismatch: {k} vs {k2}")
    if not a.is_cuda or a.device != b.device:
        raise ValueError(f"GEMM operands must share one GPU, got {a.device} and {b.device}")
    c = torch.empty((m, n), device=a.device, dtype=F32)
    if m == 0 or n == 0:
        return c
    if k == 0:
        return c.zero_()
    promote = gemm == "ieee" or a.dtype != BF or b.dtype != BF
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _det_gemm._det_gemm_fp32_kernel[grid](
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
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=32,
        PROMOTE_INPUTS=promote,
    )
    return c


def _linear32(x: Tensor, weight: Tensor, lora: LoRA | None, gemm: Gemm) -> tuple[Tensor, Tensor]:
    """``x W^T (+ s (x A^T) B^T)`` in fp32; returns ``(y32, z)`` (``z`` empty without LoRA)."""
    y = mm(x, weight.t(), gemm)
    if lora is None:
        return y, y.new_empty(0)
    z = mm(x, lora.a.t(), gemm)
    low = mm(z, lora.b.t(), "ieee")
    return y + lora.scale * low, z


# ----------------------------------------------------------------------------- activations


def gelu(h: Tensor) -> Tensor:
    """Exact-erf GELU of the bf16 hidden: ``F.gelu`` itself (the released op)."""
    return F.gelu(h)


def swiglu(h: Tensor) -> Tensor:
    """``bf16(silu(gate32) * up32)`` with ``gate, up = h.chunk(2, -1)`` (gate first)."""
    gate, up = h.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(h.dtype)


def _act_fwd(kind: Kind, h: Tensor) -> Tensor:
    return gelu(h) if kind == "gelu" else swiglu(h)


def _act_bwd(kind: Kind, d: Tensor, h: Tensor) -> Tensor:
    """fp32 VJP of the activation at the bf16 hidden ``h`` (eager autograd's ops)."""
    d = d.float()
    if kind == "gelu":
        return torch.ops.aten.gelu_backward(d, h.float(), approximate="none")
    gate, up = h.float().chunk(2, dim=-1)
    d_gate = torch.ops.aten.silu_backward(d * up, gate)
    return torch.cat([d_gate, d * F.silu(gate)], dim=-1)


# ----------------------------------------------------------------------------- autograd


def _lora_backward(dy, x, z, lora: LoRA, gemm: Gemm, need_a: bool, need_b: bool, need_x: bool):
    """Returns ``(dx_low32, dA, dB)`` of one LoRA linear for ``dy [T, N]`` and ``x [T, K]``."""
    dz = lora.scale * mm(dy, lora.b, gemm)  # [T, r]
    dx_low = mm(dz, lora.a, "ieee") if need_x else None
    d_a = mm(dz.t(), x, "ieee").to(lora.a.dtype) if need_a else None
    d_b = (lora.scale * mm(dy.t(), z, "ieee")).to(lora.b.dtype) if need_b else None
    return dx_low, d_a, d_b


class _DenseMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2, a1, b1, a2, b2, kind, gemm, s1, s2):
        lora1 = LoRA(a1, b1, s1) if a1 is not None else None
        lora2 = LoRA(a2, b2, s2) if a2 is not None else None
        hidden = x.shape[-1]
        x2 = x.contiguous().view(-1, hidden)
        h32, z1 = _linear32(x2, w1, lora1, gemm)
        h = h32.to(BF)
        act = _act_fwd(kind, h)
        o32, z2 = _linear32(act, w2, lora2, gemm)
        ctx.save_for_backward(x2, w1, w2, a1, b1, a2, b2, h, act, z1, z2)
        ctx.meta = (kind, gemm, s1, s2, x.shape)
        return o32.to(x.dtype).view(*x.shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x2, w1, w2, a1, b1, a2, b2, h, act, z1, z2 = ctx.saved_tensors
        kind, gemm, s1, s2, x_shape = ctx.meta
        nx, nw1, nw2, na1, nb1, na2, nb2 = ctx.needs_input_grad[:7]
        dy = grad.contiguous().view(-1, w2.shape[0])
        if gemm == "tc" and dy.dtype != BF:
            dy = dy.to(BF)
        # fc2
        d_act = mm(dy, w2, gemm)
        d_w2 = mm(dy.t(), act, gemm).to(w2.dtype) if nw2 else None
        d_a2 = d_b2 = None
        if a2 is not None:
            low, d_a2, d_b2 = _lora_backward(dy, act, z2, LoRA(a2, b2, s2), gemm, na2, nb2, True)
            d_act = d_act + low
        # activation
        d_h = _act_bwd(kind, d_act, h)
        if gemm == "tc":
            d_h = d_h.to(BF)
        # fc1
        d_x = mm(d_h, w1, gemm) if nx else None
        d_w1 = mm(d_h.t(), x2, gemm).to(w1.dtype) if nw1 else None
        d_a1 = d_b1 = None
        if a1 is not None:
            low, d_a1, d_b1 = _lora_backward(d_h, x2, z1, LoRA(a1, b1, s1), gemm, na1, nb1, nx)
            if nx:
                d_x = d_x + low
        if d_x is not None:
            d_x = d_x.to(x2.dtype).view(x_shape)
        record_backward(
            "vidu_s3_dense_mlp",
            kernel_id=(
                "rl_engine.backends.shared.triton.gemm.det_gemm._det_gemm_fp32_kernel"
                f"+torch.ops.aten.{'gelu' if kind == 'gelu' else 'silu'}_backward"
            ),
            impl=f"det_gemm_fp32acc_{gemm}_fp32_activation_vjp_unmerged_lora",
            family="triton",
        )
        return d_x, d_w1, d_w2, d_a1, d_b1, d_a2, d_b2, None, None, None, None


def _check(x: Tensor, w1: Tensor, w2: Tensor, kind: Kind, lora1, lora2, gemm: Gemm) -> None:
    if kind not in ("gelu", "swiglu"):
        raise ValueError(f"kind must be 'gelu' or 'swiglu', got {kind!r}")
    if gemm not in GEMM_CONTRACT:
        raise ValueError(f"gemm must be one of {tuple(GEMM_CONTRACT)}, got {gemm!r}")
    for name, t in (("x", x), ("fc1", w1), ("fc2", w2)):
        if not t.is_cuda or t.dtype != BF:
            raise TypeError(f"{name} must be a bf16 CUDA tensor")
    operands = [("fc1", w1), ("fc2", w2)]
    for name, lora in (("lora1", lora1), ("lora2", lora2)):
        if lora is not None:
            operands += [(f"{name}.a", lora.a), (f"{name}.b", lora.b)]
    for name, t in operands:
        if t.device != x.device:
            raise ValueError(f"{name} must be on {x.device} like x, got {t.device}")
    hidden = x.shape[-1]
    if w1.dim() != 2 or w1.shape[1] != hidden:
        raise ValueError(f"fc1 must be [F, {hidden}], got {tuple(w1.shape)}")
    inner = w1.shape[0] // (2 if kind == "swiglu" else 1)
    if kind == "swiglu" and w1.shape[0] % 2:
        raise ValueError("SwiGLU fc1 must have an even output width (gate, up)")
    if w2.dim() != 2 or w2.shape[1] != inner:
        raise ValueError(f"fc2 must be [N, {inner}], got {tuple(w2.shape)}")
    for lora, (n_out, k_in) in ((lora1, w1.shape), (lora2, w2.shape)):
        if lora is None:
            continue
        if gemm == "torch":
            raise ValueError("gemm='torch' is the released reference path; it takes no LoRA")
        if lora.a.dim() != 2 or not lora.a.is_floating_point() or not lora.b.is_floating_point():
            raise ValueError("LoRA A and B must be floating-point matrices")
        r = lora.a.shape[0]
        if lora.a.shape != (r, k_in) or lora.b.shape != (n_out, r):
            raise ValueError(
                f"LoRA must be A [r, {k_in}] and B [{n_out}, r], got "
                f"{tuple(lora.a.shape)} and {tuple(lora.b.shape)}"
            )


def dense_mlp(
    x: Tensor,
    fc1: Tensor,
    fc2: Tensor,
    *,
    kind: Kind,
    lora1: LoRA | None = None,
    lora2: LoRA | None = None,
    gemm: Gemm = "tc",
) -> Tensor:
    """Pro GELU FFN (``kind="gelu"``) or Mini SwiGLU ``GatedMLP`` (``kind="swiglu"``)."""
    _check(x, fc1, fc2, kind, lora1, lora2, gemm)
    if gemm == "torch":
        if torch.is_grad_enabled() and any(t.requires_grad for t in (x, fc1, fc2)):
            raise RuntimeError("gemm='torch' is forward-only (it is not batch-invariant)")
        return F.linear(_act_fwd(kind, F.linear(x, fc1)), fc2)
    return _DenseMLPFn.apply(
        x,
        fc1,
        fc2,
        lora1.a if lora1 else None,
        lora1.b if lora1 else None,
        lora2.a if lora2 else None,
        lora2.b if lora2 else None,
        kind,
        gemm,
        float(lora1.scale) if lora1 else 0.0,
        float(lora2.scale) if lora2 else 0.0,
    )


def gelu_mlp(x: Tensor, fc1: Tensor, fc2: Tensor, **kw) -> Tensor:
    """Pro dense FFN: ``fc2(gelu(fc1(x)))``, exact erf, no bias."""
    return dense_mlp(x, fc1, fc2, kind="gelu", **kw)


def swiglu_mlp(x: Tensor, fc1: Tensor, fc2: Tensor, **kw) -> Tensor:
    """Mini ``GatedMLP``: gate-first chunk, fp32 SiLU product, bf16 hidden."""
    return dense_mlp(x, fc1, fc2, kind="swiglu", **kw)


def contract(gemm: Gemm) -> dict[str, str]:
    return {
        "gemm": GEMM_CONTRACT[gemm],
        "activation": "torch eager (F.gelu / F.silu, aten backward)",
    }
