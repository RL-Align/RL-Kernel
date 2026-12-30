# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden Vidu S3 operators (RFC #1015 rows 15-20, 25-26).

Each function spells out the released arithmetic: where values are cast,
which dtype each product is formed in, and the order of every reduction that
the strict kernels must reproduce. The functions are eager PyTorch and run on
CPU or CUDA. They are a *reference*, not a strict kernel: GEMMs go through the
default PyTorch backend, so cross-device or cross-library bit equality is not
claimed here.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

# ----------------------------------------------------------------------------- norms


def rms_norm(
    x: Tensor, weight: Tensor | None, *, eps: float = 1e-6, weight_in_fp32: bool
) -> Tensor:
    """Vidu RMSNorm; ``weight=None`` is the non-affine sandwich norm (row 16).

    ``weight_in_fp32=True`` (Mini): ``F.rms_norm(x.float(), weight.float()).to(dtype)``.
    ``weight_in_fp32=False`` (Pro): normalize in fp32, cast, then multiply by the
    bf16 weight in the activation dtype.
    """
    if weight_in_fp32:
        w = weight.float() if weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), w, eps=eps).to(x.dtype)
    fp32 = x.float()
    normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return normalized if weight is None else normalized * weight.to(x.dtype)


# ----------------------------------------------------------------------------- timestep / AdaLN


def _silu(x: Tensor, fp32: bool) -> Tensor:
    return F.silu(x.float()).to(x.dtype) if fp32 else F.silu(x)


def timestep_embedding(
    time: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor, *, fp32_silu: bool
) -> Tensor:
    """Sinusoidal + MLP embedding (row 25).

    ``time`` is the bf16 tensor the released code builds, so ``time * 1000``
    rounds in bf16 (0.953125 -> 952, 0.75 -> 752) before the fp32 phase.
    """
    index = torch.arange(128, device=time.device, dtype=torch.float32)
    frequency = torch.exp(-math.log(10000) * index / 128)
    phase = (time * 1000).float()[:, None] * frequency
    features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(w1.dtype)
    hidden = F.linear(features, w1, b1)
    hidden = _silu(hidden, fp32_silu)
    return F.linear(hidden, w2, b2)


class AdaLNRow(NamedTuple):
    attn_scale: Tensor  # 1 + s
    attn_gate: Tensor  # tanh(g)
    mlp_scale: Tensor  # 1 + ms
    mlp_gate: Tensor  # tanh(mg)


def adaln(time_embedding: Tensor, weight: Tensor, bias: Tensor, *, fp32_silu: bool) -> AdaLNRow:
    """4-way AdaLN (row 15): chunk order attn_scale, attn_gate, mlp_scale, mlp_gate; no shift."""
    t = _silu(time_embedding, fp32_silu)
    s, g, ms, mg = F.linear(t, weight, bias).chunk(4, dim=-1)
    return AdaLNRow(1 + s, g.tanh(), 1 + ms, mg.tanh())


def adaln_table(
    embeddings: tuple[Tensor, ...], weight: Tensor, bias: Tensor, *, fp32_silu: bool
) -> Tensor:
    """``[steps, 4, hidden]`` table, built once like ``precompute_adaln`` (CPU, bf16)."""
    return torch.stack(
        [torch.cat(adaln(e, weight, bias, fp32_silu=fp32_silu), dim=0) for e in embeddings]
    )


def final_scale_table(embeddings: tuple[Tensor, ...], weight: Tensor, bias: Tensor) -> Tensor:
    """Final layer ``1 + Linear(SiLU(t))`` per step; SiLU in the activation dtype."""
    return torch.cat([1 + F.linear(F.silu(e), weight, bias) for e in embeddings])


def modulate(x: Tensor, scale: Tensor, *, weight_in_fp32: bool, eps: float = 1e-6) -> Tensor:
    """``norm(x) * scale`` in the activation dtype."""
    return rms_norm(x, None, eps=eps, weight_in_fp32=weight_in_fp32) * scale


def gated_residual(
    x: Tensor, y: Tensor, gate: Tensor, *, weight_in_fp32: bool, eps: float = 1e-6
) -> Tensor:
    """Sandwich residual ``x + norm(y) * gate``; both ops round to bf16."""
    return x + rms_norm(y, None, eps=eps, weight_in_fp32=weight_in_fp32) * gate


# ----------------------------------------------------------------------------- dense MLPs (row 17)


def gelu_mlp(x: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    """Pro dense FFN: exact-erf GELU in the activation dtype, no bias."""
    return F.linear(F.gelu(F.linear(x, fc1)), fc2)


def swiglu_mlp(x: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
    """Mini ``GatedMLP``: ``gate, up = fc1(x).chunk(2)`` (gate first), SiLU in fp32."""
    gate, up = F.linear(x, fc1).chunk(2, dim=-1)
    return F.linear((F.silu(gate.float()) * up.float()).to(x.dtype), fc2)


# ----------------------------------------------------------------------------- MoE (rows 18-20)


def fma_f32(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Correctly rounded FP32 ``fma(a, b, c)`` (what ``tl.fma`` / ``__fmaf_rn`` compute).

    The product of two FP32 values is exact in float64; ``p + c`` is not always, and
    rounding it to float64 and then to FP32 can land on an FP32 midpoint the exact sum
    is not on (double rounding). TwoSum keeps the float64 error term, which breaks
    such ties in the right direction. Works on any device.

    The correction is a constant for autograd (``torch.nextafter`` has no backward in
    every supported PyTorch), so the gradient is that of ``a * b + c``.
    """
    p = a.double() * b.double()
    cd = c.double()
    s = p + cd
    bb = s - p
    err = (p - (s - bb)) + (cd - bb)
    r = s.float()
    with torch.no_grad():
        d = s - r.double()
        toward = torch.where(d > 0, torch.full_like(r, math.inf), torch.full_like(r, -math.inf))
        other = torch.nextafter(r, toward)
        midpoint = (d != 0) & ((other.double() - s).abs() == d.abs())
        wrong_side = midpoint & (err != 0) & ((err > 0) == (d > 0))
        step = other - r  # exact: neighbouring FP32 values
    return torch.where(wrong_side, r + step, r)


class Routing(NamedTuple):
    weights: Tensor  # [tokens, top_k] fp32, unbiased scores renormalized
    indices: Tensor  # [tokens, top_k] int64, selected with expert_bias
    logits: Tensor  # [tokens, experts] fp32 (provenance)
    margin: Tensor | None = None  # [tokens] fp32, key_k - key_{k+1} (near-tie provenance)


def slot_sum(scores: Tensor) -> Tensor:
    """``[T, K]`` FP32 -> ``[T, 1]`` in the order the released router's ``sum`` uses.

    The released ``weights.sum(-1)`` on a contiguous CUDA ``[T, 8]`` FP32 tensor adds
    ``((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`` (vector lanes of four, then a
    halving tree), the same at every T measured on B200 (torch 2.13). On CPU torch folds
    left instead, so the order is spelled out here. Other K fold left in slot order.
    """
    if scores.shape[-1] == 8:
        a = [scores[:, i] + scores[:, i + 4] for i in range(4)]
        return ((a[0] + a[2]) + (a[1] + a[3]))[:, None]
    total = scores[:, 0]
    for k in range(1, scores.shape[-1]):
        total = total + scores[:, k]
    return total[:, None]


def selection_order(keys: Tensor) -> Tensor:
    """Experts by ``key`` descending, ties to the lower expert id, NaN first.

    ``torch.topk`` on CUDA returns tied keys in an implementation-defined order (B200,
    torch 2.13: not by id), and the combine accumulates in slot order, so a tie inside
    the top-k changes output bits. The strict contract therefore fixes the order with a
    stable descending sort; it equals ``topk`` whenever the top-k+1 keys are distinct.
    """
    return keys.sort(dim=-1, descending=True, stable=True).indices


def router(x: Tensor, proj: Tensor, gate: Tensor, expert_bias: Tensor, top_k: int) -> Routing:
    """``gelu(proj x)`` in bf16, fp32 gate, sigmoid, biased top-k, unbiased renorm (no eps)."""
    features = F.gelu(F.linear(x, proj))
    logits = F.linear(features.float(), gate.float())
    return route_from_logits(logits, expert_bias, top_k)


def route_from_logits(logits: Tensor, expert_bias: Tensor, top_k: int) -> Routing:
    """Selection half of the router; TP callers all-reduce ``logits`` first."""
    scores = logits.sigmoid()
    keys = scores + expert_bias
    order = selection_order(keys)
    indices = order[:, :top_k]
    weights = scores.gather(-1, indices)
    if top_k < keys.shape[-1]:
        ranked = keys.gather(-1, order[:, : top_k + 1])
        margin = ranked[:, top_k - 1] - ranked[:, top_k]
    else:
        margin = torch.full((keys.shape[0],), math.inf, device=keys.device)
    return Routing(weights / slot_sum(weights), indices, logits, margin)


class _ExpertGemms(torch.autograd.Function):
    """One expert: ``bf16(gelu(bf16(rows.f32 @ fc1.f32)).f32 @ fc2.f32)``.

    The arithmetic is exactly the eager ``.float()`` / ``matmul`` / ``.to`` chain, forward
    and backward. The difference is what autograd keeps: the eager chain saves an fp32 copy
    of both expert weights per call (24 GB for a 256-expert Pro block, per chunk and step),
    this function keeps the bf16 weights (the parameters themselves, no copy) and the bf16
    pre-activation, and repeats the fp32 casts in backward.
    """

    @staticmethod
    def forward(ctx, rows: Tensor, w1: Tensor, w2: Tensor) -> Tensor:  # type: ignore[override]
        dtype = rows.dtype
        pre = torch.matmul(rows.float(), w1.float()).to(dtype)
        hidden = F.gelu(pre)
        out = torch.matmul(hidden.float(), w2.float()).to(dtype)
        ctx.save_for_backward(rows, pre, w1, w2)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # type: ignore[override]
        rows, pre, w1, w2 = ctx.saved_tensors
        dtype = rows.dtype
        need_rows, need_w1, need_w2 = ctx.needs_input_grad
        w1f, w2f = w1.float(), w2.float()
        grad_m2 = grad_out.float()
        grad_hidden = grad_m2.mm(w2f.t()).to(dtype)
        grad_pre = torch.ops.aten.gelu_backward(grad_hidden, pre)
        grad_m1 = grad_pre.float()
        grad_rows = grad_m1.mm(w1f.t()).to(dtype) if need_rows else None
        grad_w1 = rows.float().t().mm(grad_m1).to(w1.dtype) if need_w1 else None
        grad_w2 = F.gelu(pre).float().t().mm(grad_m2).to(w2.dtype) if need_w2 else None
        return grad_rows, grad_w1, grad_w2


def route_replay(logits: Tensor, indices: Tensor) -> Routing:
    """R3 replay arm: keep the recorded expert ids, recompute the weights from ``logits``."""
    weights = logits.sigmoid().gather(-1, indices)
    return Routing(weights / slot_sum(weights), indices, logits, None)


def route_backward(logits: Tensor, indices: Tensor, d_weights: Tensor) -> Tensor:
    """``dL/dlogits`` FP32 ``[T, E]`` for frozen ``indices`` (the selection has no gradient).

    With ``s`` the selected sigmoid scores, ``S`` their :func:`slot_sum` and ``w = s / S``:
    ``dot = sum_k g_k w_k`` folded left in slot order, ``ds_k = (g_k - dot) / S``, and
    ``dL/dlogit_k = (ds_k * (1 - s_k)) * s_k`` (ATen's sigmoid_backward order).
    """
    s = logits.sigmoid().gather(-1, indices)
    total = slot_sum(s)
    w = s / total
    g = d_weights.float()
    dot = g[:, 0] * w[:, 0]
    for k in range(1, g.shape[-1]):
        dot = dot + g[:, k] * w[:, k]
    ds = (g - dot[:, None]) / total
    d_logits = torch.zeros_like(logits, dtype=torch.float32)
    return d_logits.scatter_(-1, indices, (ds * (1 - s)) * s)


class ExpertLoRA(NamedTuple):
    """Per-expert unmerged LoRA on both expert GEMMs (``[E, in, r]`` / ``[E, r, out]``, bf16).

    ``u = bf16(fp32(x @ a[e]) * scale)``; the GEMM output is ``bf16(x @ W[e] + u @ b[e])``
    with one FP32 accumulator (the LoRA rank continues the K loop of the base GEMM).
    """

    a1: Tensor
    b1: Tensor
    a2: Tensor
    b2: Tensor
    scale: float


def _lora_gemm(x: Tensor, w: Tensor, a: Tensor | None, b: Tensor | None, scale: float) -> Tensor:
    acc = torch.matmul(x.float(), w.float())
    if a is not None and b is not None:
        u = (torch.matmul(x.float(), a.float()) * scale).to(x.dtype)
        acc = acc + torch.matmul(u.float(), b.float())
    return acc.to(x.dtype)


def expert_mlp(
    x: Tensor, fc1: Tensor, fc2: Tensor, routing: Routing, lora: ExpertLoRA | None = None
) -> Tensor:
    """Per-route expert outputs ``[tokens, top_k, hidden]`` (bf16).

    Weights are stored ``[experts, in, out]``. Each GEMM accumulates in fp32 and
    stores bf16; GELU (exact erf) runs in bf16 between them, as in the released
    grouped kernel. ``lora`` adds :class:`ExpertLoRA` deltas inside each GEMM.
    """
    tokens, top_k = routing.indices.shape
    out = x.new_empty((tokens, top_k, fc2.shape[-1]))
    flat = routing.indices.reshape(-1)
    rows = x.repeat_interleave(top_k, dim=0)
    result = out.view(tokens * top_k, -1)
    for expert in torch.unique(flat).tolist():
        sel = (flat == expert).nonzero(as_tuple=True)[0]
        if lora is None:
            result[sel] = _ExpertGemms.apply(rows[sel], fc1[expert], fc2[expert])
            continue
        h = F.gelu(_lora_gemm(rows[sel], fc1[expert], lora.a1[expert], lora.b1[expert], lora.scale))
        result[sel] = _lora_gemm(h, fc2[expert], lora.a2[expert], lora.b2[expert], lora.scale)
    return out


def combine(values: Tensor, weights: Tensor) -> Tensor:
    """fp32 ``fma(value, weight, acc)`` in top-k slot order, one cast at the end.

    ``values`` is ``[tokens, top_k, hidden]`` bf16, ``weights`` ``[tokens, top_k]`` fp32;
    ``acc`` starts at +0. Each fma is correctly rounded (:func:`fma_f32`), like the
    released ``combine_routes`` (``tl.fma``, fp fusion off).
    """
    acc = torch.zeros(values.shape[0], values.shape[-1], dtype=torch.float32, device=values.device)
    for slot in range(values.shape[1]):
        acc = fma_f32(values[:, slot].float(), weights[:, slot : slot + 1].float(), acc)
    return acc.to(values.dtype)


COMBINE_TREE_THREADS = 256
COMBINE_TREE_VEC = 8


def combine_backward(
    dout: Tensor, values: Tensor, weights: Tensor, *, d_values_dtype: torch.dtype = torch.bfloat16
) -> tuple[Tensor, Tensor]:
    """``(d_values [T, K, H], d_weights [T, K] fp32)`` of :func:`combine`.

    ``d_values[t, k] = cast(fp32(dout[t]) * w[t, k])``. ``d_weights[t, k]`` sums the FP32
    products ``dout[t, h] * values[t, k, h]`` in one pinned order: partial ``c`` (of 256)
    owns columns ``2048 j + 8 c + i`` and adds them for ``j`` ascending, ``i = 0..7``;
    the 256 partials then meet in a halving tree (``c += c + 128``, ..., ``c += c + 1``).
    ``H`` must be a multiple of 2048.
    """
    tokens, top_k, hidden = values.shape
    span = COMBINE_TREE_THREADS * COMBINE_TREE_VEC
    if hidden % span:
        raise ValueError(f"combine_backward needs H % {span} == 0, got {hidden}")
    g = dout.float()
    d_values = (g[:, None, :] * weights.float()[:, :, None]).to(d_values_dtype)
    prod = (g[:, None, :] * values.float()).view(
        tokens, top_k, hidden // span, COMBINE_TREE_THREADS, COMBINE_TREE_VEC
    )
    acc = prod[..., 0, :, 0]
    for j in range(hidden // span):
        for i in range(COMBINE_TREE_VEC):
            if j or i:
                acc = acc + prod[..., j, :, i]
    width = COMBINE_TREE_THREADS
    while width > 1:
        width //= 2
        acc = acc[..., :width] + acc[..., width : 2 * width]
    return d_values, acc[..., 0]


def dispatch_backward(d_rows: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    """``dL/dx`` from per-slot row gradients ``[T, K, H]``: slot 0 copied, + slots in order."""
    acc = d_rows[:, 0].float()
    for slot in range(1, d_rows.shape[1]):
        acc = acc + d_rows[:, slot].float()
    return acc.to(out_dtype)


def moe(
    x: Tensor, proj: Tensor, gate: Tensor, expert_bias: Tensor, fc1: Tensor, fc2: Tensor, top_k: int
) -> tuple[Tensor, Routing]:
    routing = router(x, proj, gate, expert_bias, top_k)
    return combine(expert_mlp(x, fc1, fc2, routing), routing.weights), routing


# ----------------------------------------------------------------------------- attention / flow


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Non-causal, unmasked attention, scale ``1/sqrt(D)``; ``[T, H, D]`` layout, fp32 math."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("thd,shd->hts", q.float(), k.float()) * scale
    probs = scores.softmax(dim=-1)
    return torch.einsum("hts,shd->thd", probs, v.float()).to(q.dtype)


def euler_step_pro(video: Tensor, velocity: Tensor, t: float, next_t: float) -> Tensor:
    """Pro: fp32 latent, fp32 velocity, ``x + (next_t - t) * v``."""
    return video + (next_t - t) * velocity.float()


def euler_step_mini(video: Tensor, velocity_bf16: Tensor, t: float, next_t: float) -> Tensor:
    """Mini: ``x + v * (s - t)`` where ``v`` is bf16, so the product rounds to bf16 first."""
    return video + velocity_bf16 * (next_t - t)


def chunk_noise(
    generator: torch.Generator, tokens: int, channels: int, *, bf16_round: bool
) -> Tensor:
    """One chunk's ``[tokens, channels]`` fp32 draw from the sealed CPU generator."""
    noise = torch.randn((tokens, channels), generator=generator, device="cpu", dtype=torch.float32)
    return noise.to(torch.bfloat16).float() if bf16_round else noise


def renoise_head(tokens: Tensor, t: float, seed: int) -> Tensor:
    """``renoise_avatar_head``: own CPU generator seeded ``(seed + 1) % 2**64``."""
    rng = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**64))
    noise = torch.randn(tokens.shape, generator=rng, device="cpu", dtype=torch.float32)
    return (1 - t) * tokens + t * noise.to(tokens.device)
