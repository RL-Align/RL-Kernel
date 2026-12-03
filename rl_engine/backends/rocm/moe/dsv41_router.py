# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 MoE router on Triton (ROCm): gate GEMM, top-6 / hash routing and the dX backward.

The ROCm counterpart of the CUDA release's ``csrc/cuda/router/dsv4_router.cu``
(``rl_engine/kernels/ops/cuda/router`` on ``main``). Byte-equal to the golden
``rl_engine.reference.moe.dsv41_router`` (``route_topk``, ``route_backward_logits``,
``route_backward_dx``):

* every slot is a scalar computed in the golden's order; the six-slot sums are written out
  as ``((((w0 + w1) + w2) + w3) + w4) + w5``;
* ``exp`` / ``log1p`` are libdevice (``expf`` / ``log1pf``, the functions ``torch.exp`` and
  ``torch.log1p`` call), ``sqrt`` and every division are correctly rounded
  (``sqrt_rn`` / ``div_rn``), and the kernels are compiled with ``enable_fp_fusion=False``,
  so no multiply-add is contracted;
* top-6 picks the largest key and breaks ties to the smallest expert id (the golden's
  stable descending sort), NaN keys count as ``-1e30``.

The gate logits run on the batch-invariant Triton GEMM (``dsv41_bf16_linear.gemm``, FP32
out); the router itself is row-local, so routing is batch-invariant.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from torch import Tensor

from rl_engine.backends.rocm.gemm.dsv41_bf16_linear import gemm

TOP_K = 6
NAN_KEY = -1e30


@triton.jit
def _sqrt_softplus(x):
    """``sqrt(max(x, 0) + log1p(exp(-|x|)))`` (the golden ``sqrt_softplus``)."""
    return tl.sqrt_rn(tl.maximum(x, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(x))))


@triton.jit
def _pick(key, avail, e, BE: tl.constexpr):
    """Largest available key, ties to the smallest id; returns ``(id, avail without it)``."""
    mx = tl.max(tl.where(avail, key, -float("inf")), axis=0)
    idx = tl.min(tl.where(avail & (key == mx), e, BE), axis=0)
    return idx, avail & (e != idx)


@triton.jit
def _nan_to_zero(w):
    return tl.where(w != w, 0.0, w)


@triton.jit(do_not_specialize=["rows"])
def _topk_kernel(
    L,
    BIAS,
    TID2EID,
    INPUT_IDS,
    W,
    IDS,
    rows,
    c,
    BIAS_VL,
    image_id,
    E: tl.constexpr,
    BE: tl.constexpr,
    HASH: tl.constexpr,
    VL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = L + row * E
    if HASH:
        tok = tl.load(INPUT_IDS + row).to(tl.int64)
        id0 = tl.load(TID2EID + tok * 6 + 0).to(tl.int32)
        id1 = tl.load(TID2EID + tok * 6 + 1).to(tl.int32)
        id2 = tl.load(TID2EID + tok * 6 + 2).to(tl.int32)
        id3 = tl.load(TID2EID + tok * 6 + 3).to(tl.int32)
        id4 = tl.load(TID2EID + tok * 6 + 4).to(tl.int32)
        id5 = tl.load(TID2EID + tok * 6 + 5).to(tl.int32)
    else:
        e = tl.arange(0, BE)
        valid = e < E
        s = _sqrt_softplus(tl.load(base + e, mask=valid, other=0.0))
        b = tl.load(BIAS + e, mask=valid, other=0.0)
        if VL:
            # image-span tokens (raw id == image_id) pick experts by bias_vl, the rest by bias
            is_image = tl.load(INPUT_IDS + row).to(tl.int64) == image_id
            b = tl.where(is_image, tl.load(BIAS_VL + e, mask=valid, other=0.0), b)
        key = s + b
        key = tl.where(key != key, -1e30, key)
        avail = valid
        id0, avail = _pick(key, avail, e, BE)
        id1, avail = _pick(key, avail, e, BE)
        id2, avail = _pick(key, avail, e, BE)
        id3, avail = _pick(key, avail, e, BE)
        id4, avail = _pick(key, avail, e, BE)
        id5, avail = _pick(key, avail, e, BE)
    w0 = _nan_to_zero(_sqrt_softplus(tl.load(base + id0)))
    w1 = _nan_to_zero(_sqrt_softplus(tl.load(base + id1)))
    w2 = _nan_to_zero(_sqrt_softplus(tl.load(base + id2)))
    w3 = _nan_to_zero(_sqrt_softplus(tl.load(base + id3)))
    w4 = _nan_to_zero(_sqrt_softplus(tl.load(base + id4)))
    w5 = _nan_to_zero(_sqrt_softplus(tl.load(base + id5)))
    total = ((((w0 + w1) + w2) + w3) + w4) + w5
    f = tl.div_rn(c, tl.where(total > 0, total, 1.0))
    out = W + row * 6
    tl.store(out + 0, w0 * f)
    tl.store(out + 1, w1 * f)
    tl.store(out + 2, w2 * f)
    tl.store(out + 3, w3 * f)
    tl.store(out + 4, w4 * f)
    tl.store(out + 5, w5 * f)
    ids = IDS + row * 6
    tl.store(ids + 0, id0.to(tl.int32))
    tl.store(ids + 1, id1.to(tl.int32))
    tl.store(ids + 2, id2.to(tl.int32))
    tl.store(ids + 3, id3.to(tl.int32))
    tl.store(ids + 4, id4.to(tl.int32))
    tl.store(ids + 5, id5.to(tl.int32))


@triton.jit
def _slot_terms(L, IDS, row, k: tl.constexpr, E: tl.constexpr):
    """Logit, score and finite-masked weight of slot ``k``."""
    x = tl.load(L + row * E + tl.load(IDS + row * 6 + k).to(tl.int64))
    s = _sqrt_softplus(x)
    return x, s, tl.where(s == s, s, 0.0)


@triton.jit
def _sigmoid(x):
    """``1 / (1 + exp(-x))`` for ``x >= 0``, else ``e / (1 + e)`` with ``e = exp(x)``."""
    e = libdevice.exp(x)
    pos = tl.div_rn(1.0, 1.0 + libdevice.exp(-x))
    neg = tl.div_rn(e, 1.0 + e)
    return tl.where(x >= 0, pos, neg)


@triton.jit
def _slot_dx(x, s, d, c, g, total, positive):
    cd = c * d
    dw = tl.where(positive, tl.div_rn(cd - g, tl.where(positive, total, 1.0)), cd)
    live = (s == s) & (s > 0) & (s != float("inf"))
    two_s = tl.where(live, s * 2.0, 1.0)
    dx = tl.div_rn(dw * _sigmoid(x), two_s)
    return tl.where(live, dx, 0.0)


@triton.jit(do_not_specialize=["rows"])
def _bwd_logits_kernel(L, IDS, DW, DSEL, rows, c, E: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x0, s0, w0 = _slot_terms(L, IDS, row, 0, E)
    x1, s1, w1 = _slot_terms(L, IDS, row, 1, E)
    x2, s2, w2 = _slot_terms(L, IDS, row, 2, E)
    x3, s3, w3 = _slot_terms(L, IDS, row, 3, E)
    x4, s4, w4 = _slot_terms(L, IDS, row, 4, E)
    x5, s5, w5 = _slot_terms(L, IDS, row, 5, E)
    total = ((((w0 + w1) + w2) + w3) + w4) + w5
    positive = total > 0
    f = tl.div_rn(c, tl.where(positive, total, 1.0))
    d0 = tl.load(DW + row * 6 + 0)
    d1 = tl.load(DW + row * 6 + 1)
    d2 = tl.load(DW + row * 6 + 2)
    d3 = tl.load(DW + row * 6 + 3)
    d4 = tl.load(DW + row * 6 + 4)
    d5 = tl.load(DW + row * 6 + 5)
    g = (
        (((d0 * (w0 * f) + d1 * (w1 * f)) + d2 * (w2 * f)) + d3 * (w3 * f)) + d4 * (w4 * f)
    ) + d5 * (w5 * f)
    out = DSEL + row * 6
    tl.store(out + 0, _slot_dx(x0, s0, d0, c, g, total, positive))
    tl.store(out + 1, _slot_dx(x1, s1, d1, c, g, total, positive))
    tl.store(out + 2, _slot_dx(x2, s2, d2, c, g, total, positive))
    tl.store(out + 3, _slot_dx(x3, s3, d3, c, g, total, positive))
    tl.store(out + 4, _slot_dx(x4, s4, d4, c, g, total, positive))
    tl.store(out + 5, _slot_dx(x5, s5, d5, c, g, total, positive))


@triton.jit(do_not_specialize=["rows"])
def _bwd_dx_kernel(
    DSEL, IDS, GATE, DX, rows, H: tl.constexpr, BH: tl.constexpr, OUT_FP32: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = h < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for k in tl.static_range(6):
        d = tl.load(DSEL + row * 6 + k)
        expert = tl.load(IDS + row * 6 + k).to(tl.int64)
        w = tl.load(GATE + expert * H + h, mask=mask, other=0.0).to(tl.float32)
        acc = acc + d * w
    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(DX + row * H + h, out, mask=mask)


def _check_logits(logits: Tensor) -> None:
    if logits.dtype != torch.float32 or logits.dim() != 2:
        raise TypeError("router logits must be FP32 [T, E]")
    if logits.device.type != "cuda":
        raise ValueError("the DSv4.1 router kernels need a GPU")
    if logits.shape[1] < TOP_K:
        raise ValueError(f"top-{TOP_K} routing needs at least {TOP_K} experts")


def gate_logits(x: Tensor, gate_weight: Tensor) -> Tensor:
    """FP32 ``[T, E]`` gate logits on the batch-invariant Triton GEMM."""
    if x.dtype != torch.bfloat16 or gate_weight.dtype != torch.bfloat16:
        raise TypeError("the DSv4.1 gate GEMM takes BF16 x and BF16 weights")
    return gemm(x, gate_weight, transpose_b=True, out_dtype=torch.float32)


def route_topk_triton(
    logits: Tensor,
    bias: Tensor | None,
    routed_scaling_factor: float,
    *,
    input_ids: Tensor | None = None,
    tid2eid: Tensor | None = None,
    bias_vl: Tensor | None = None,
    image_token_id: int | None = None,
) -> tuple[Tensor, Tensor]:
    """``(weights FP32 [T, 6], ids int32 [T, 6])``; hash routing when ``tid2eid`` is given.

    Vision (scored layers only): with ``bias_vl`` and ``image_token_id`` both set, a row whose
    ``input_ids`` entry is ``image_token_id`` selects its experts by ``s + bias_vl`` instead of
    ``s + bias``; the weights still come from the unbiased scores. Either one unset (the
    default) is the text-only kernel, byte for byte. Hash layers ignore both.
    """
    _check_logits(logits)
    logits = logits.contiguous()
    rows, experts = logits.shape
    weights = torch.empty(rows, TOP_K, dtype=torch.float32, device=logits.device)
    ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=logits.device)
    hashed = tid2eid is not None
    vl = bias_vl is not None and image_token_id is not None and not hashed
    bias_vl_arg = logits  # never read unless vl
    if hashed:
        if input_ids is None:
            raise ValueError("hash routing requires input_ids")
        if tid2eid.dim() != 2 or tid2eid.shape[1] != TOP_K:
            raise ValueError("tid2eid must be [vocab, 6]")
        if input_ids.shape != (rows,):
            raise ValueError(f"input_ids must be [{rows}]")
        table = tid2eid.contiguous()
        tokens = input_ids.contiguous()
        bias_arg = logits  # never read
    else:
        if bias is None:
            raise ValueError("scored routing requires the correction bias")
        if bias.shape != (experts,):
            raise ValueError(f"bias must be [{experts}]")
        bias_arg = bias.to(torch.float32).contiguous()
        table = tokens = ids  # never read
        if vl:
            if input_ids is None or input_ids.shape != (rows,):
                raise ValueError(f"vision routing needs input_ids [{rows}]")
            if bias_vl.shape != (experts,):
                raise ValueError(f"bias_vl must be [{experts}]")
            bias_vl_arg = bias_vl.to(torch.float32).contiguous()
            tokens = input_ids.contiguous()
    if rows:
        with torch.cuda.device(logits.device):
            _topk_kernel[(rows,)](
                logits,
                bias_arg,
                table,
                tokens,
                weights,
                ids,
                rows,
                float(routed_scaling_factor),
                bias_vl_arg,
                int(image_token_id) if vl else 0,
                E=experts,
                BE=triton.next_power_of_2(experts),
                HASH=hashed,
                VL=vl,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return weights, ids


def route_backward_logits_triton(
    logits: Tensor, ids: Tensor, d_weights: Tensor, routed_scaling_factor: float
) -> Tensor:
    """``dL/dx`` at the six selected logits, FP32 ``[T, 6]`` (slot order)."""
    _check_logits(logits)
    rows = logits.shape[0]
    if ids.shape != (rows, TOP_K) or d_weights.shape != (rows, TOP_K):
        raise ValueError(f"ids and d_weights must be [{rows}, {TOP_K}]")
    dsel = torch.empty(rows, TOP_K, dtype=torch.float32, device=logits.device)
    if rows:
        with torch.cuda.device(logits.device):
            _bwd_logits_kernel[(rows,)](
                logits.contiguous(),
                ids.to(torch.int32).contiguous(),
                d_weights.to(torch.float32).contiguous(),
                dsel,
                rows,
                float(routed_scaling_factor),
                E=logits.shape[1],
                num_warps=1,
                enable_fp_fusion=False,
            )
    return dsel


def route_backward_dx_triton(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    gate_weight: Tensor,
    routed_scaling_factor: float,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``dL/dX`` ``[T, H]`` through the frozen BF16 gate ``[E, H]``."""
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out_dtype must be FP32 or BF16, got {out_dtype}")
    if gate_weight.dim() != 2 or gate_weight.shape[0] != logits.shape[1]:
        raise ValueError("gate_weight must be [E, H] for logits [T, E]")
    dsel = route_backward_logits_triton(logits, ids, d_weights, routed_scaling_factor)
    rows = logits.shape[0]
    hidden = gate_weight.shape[1]
    dx = torch.empty(rows, hidden, dtype=out_dtype, device=logits.device)
    if rows and hidden:
        bh = 1024
        with torch.cuda.device(logits.device):
            _bwd_dx_kernel[(rows, triton.cdiv(hidden, bh))](
                dsel,
                ids.to(torch.int32).contiguous(),
                gate_weight.contiguous(),
                dx,
                rows,
                H=hidden,
                BH=bh,
                OUT_FP32=out_dtype == torch.float32,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return dx
