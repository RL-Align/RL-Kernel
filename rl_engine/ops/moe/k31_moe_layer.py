# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reduced Kimi-K3.1 MoE layer for the router / R3 ablation (RFC #924 item 48).

    router -> 16 routed + 2 shared experts -> fixed-order combine -> LM head -> selected logp

The router is the real one (896 experts, hidden 7168, sigmoid, top-16, noaux_tc bias). The
expert MLPs and the LM head are reduced (``K31MoEConfig.ffn`` and ``vocab``) because the full
expert weights are ~118 GB. Gate weights ride into the experts as ``p_s`` (the P5 routed-expert
contract), so the combine is an unweighted fixed-order sum; the two shared experts are two
extra rows with ``p_s = 1`` that follow the 16 routed slots.

Strict stack (every piece batch invariant and run-to-run identical)::

    router   k31_router_forward (FMA gate GEMM, packed-key top-16, slot-order weights)
    experts  Sm90FusedMoeMlp (MXFP8 x MXFP4 WGMMA; repo mxfp8_act_quant on its input)
    combine  k31_moe_combine (csrc/cuda/moe/k31_moe_combine.cu, ascending slot, FP32)
    head     selected_logprob (DeepGEMM bf16, tile-merge logp)

Ablation switches (one factor at a time, everything else fixed):

    router="native"    cuBLAS F.linear + ``topk(sorted=False)`` (the NeMo ``KimiK3Gate``)
    replay_ids=ids     R3: the rollout's ids replace the top-16 selection; the gate weights of
                       the replayed ids are recomputed from this run's logits
    expert="bf16"      BF16-activation reference experts (torch, per expert) with optional
                       MXFP8 activation quantization (``quant=True``) at both act-quant sites
    order=...          combine order: slot | expert_id | ep_rank | ep_rank_bf16
    slot_perm=...      permutation of the 16 slots of the same expert set

The backward is explicit (no autograd across kernels): head -> experts (dx, dp_s) -> router.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.k31_router import K31RouterContract
from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda
from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda
from rl_engine.kernels.ops.pytorch.moe.k31_combine import ep_rank_combine
from rl_engine.kernels.ops.pytorch.router.dsv4_router import _sum_slots
from rl_engine.kernels.ops.pytorch.router.k31_router import _denominator, sigmoid_score
from rl_engine.moe.backends.sm90_fused_mlp import PROFILE as SM90_PROFILE
from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp
from rl_engine.moe.contract import GATE_CLAMP_MAX, UP_CLAMP_MAX, UP_CLAMP_MIN, ExpertBatch
from rl_engine.moe.mx_format import MXTensor, mx_dequantize, mx_quantize
from rl_engine.ops.router.k31_router import (
    k31_gate_logits,
    k31_router_backward_dx,
    k31_router_forward,
)

ROUTED, SHARED, TOPK, HIDDEN = 896, 2, 16, 7168
SLOTS = TOPK + SHARED
ORDERS = ("slot", "expert_id", "ep_rank", "ep_rank_bf16")


@dataclass(frozen=True)
class K31MoEConfig:
    """Reductions: ``ffn`` (real model 3072) and ``vocab`` (real 163840)."""

    ffn: int = 256
    vocab: int = 32768
    seed: int = 0
    ep_size: int = 8  # simulated expert-parallel ranks for order="ep_rank"
    logit_std: float = 1.5  # std of the gate logits (sets how many routing near-ties exist)
    head_logit_std: float = 3.0  # target std of the LM-head logits (set by calibration)


@dataclass
class Run:
    """Outputs of one forward (+ backward) at every boundary of the layer."""

    logits: Tensor  # FP32 [T, 896]
    ids: Tensor  # int32 [T, 16] slot order
    weights: Tensor  # FP32 [T, 16]
    ex_ids: Tensor  # int64 [T, 18] expert ids sorted ascending
    ex_hash: Tensor  # int64 [T, 18] content hash of each expert's output row, same order
    out: Tensor  # BF16 [T, H] combined MoE output
    logp: Tensor  # FP32 [T]
    dx: Tensor | None  # FP32 [n, H] dL/dx of sum(logp) (first n tokens), or None


# --------------------------------------------------------------------------- routing glue


def strict_weights_for_ids(
    logits: Tensor, ids: Tensor, routed_scaling_factor: float = 1.0
) -> Tensor:
    """Strict gate weights of given ids (the golden ``route_topk`` tail): slot-order sum."""
    s = sigmoid_score(logits).gather(1, ids.long())
    w = torch.where(torch.isnan(s), torch.zeros_like(s), s)
    c = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=logits.device)
    f = c / _denominator(_sum_slots(w))
    return w * f[:, None]


def native_route(
    x: Tensor, weight: Tensor, bias: Tensor, scale: float = 1.0, replay_ids: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """NeMo ``KimiK3Gate``: cuBLAS FP32 logits, ``topk(sorted=False)`` (or replayed ids)."""
    logits = F.linear(x.float(), weight, None)
    scores = logits.sigmoid()
    if replay_ids is None:
        idx = (scores + bias.unsqueeze(0)).topk(TOPK, dim=-1, sorted=False)[1]
    else:
        idx = replay_ids.long()
    w = scores.gather(1, idx)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return w * scale, idx.int(), logits


def native_router_dx(
    x: Tensor, weight: Tensor, bias: Tensor, ids: Tensor, dw: Tensor, scale: float = 1.0
) -> Tensor:
    """Autograd dX through the native gate for fixed ``ids`` (FP32 ``[T, H]``)."""
    xx = x.float().detach().requires_grad_(True)
    with torch.enable_grad():
        w, _, _ = native_route(xx, weight, bias, scale, replay_ids=ids)
        (w * dw).sum().backward()
    return xx.grad


def cutoff_gap(logits: Tensor, bias: Tensor) -> Tensor:
    """FP64 gap between the 16th and 17th key (``sigmoid(logit) + bias``), per token."""
    key = torch.sigmoid(logits.double()) + bias.double()
    top = key.topk(TOPK + 1, dim=-1).values
    return top[:, TOPK - 1] - top[:, TOPK]


def native_slot_perm(logits: Tensor, bias: Tensor, ids: Tensor) -> Tensor:
    """Column permutation ``p`` with ``ids.gather(1, p)`` = the order of ``topk(sorted=False)``.

    Falls back to the strict order for a token whose unsorted set differs (exact key ties).
    """
    key = torch.sigmoid(logits) + bias.unsqueeze(0)
    un = key.topk(TOPK, dim=-1, sorted=False)[1]
    match = (ids.long().unsqueeze(1) == un.unsqueeze(2)).int().argmax(dim=2)  # slot of each un
    same = ids.long().sort(1).values.eq(un.sort(1).values).all(1, keepdim=True)
    ident = torch.arange(TOPK, device=ids.device).expand_as(match)
    return torch.where(same, match, ident)


# --------------------------------------------------------------------------- reference experts


class Bf16RefExperts:
    """BF16-activation expert MLPs (torch, one cuBLAS call per expert), autograd backward.

    Same math as the strict path (clamp-SwiGLU * p_s, one BF16 round), but the activation is not
    MX-quantized unless ``quant`` (both act-quant sites, straight-through backward). Weights are
    the exact BF16 expansion of the MXFP4 weights.
    """

    def __init__(self, w1: MXTensor, w2: MXTensor, chunk: int = 64) -> None:
        self.w1 = self._expand(w1, chunk)
        self.w2 = self._expand(w2, chunk)

    @staticmethod
    def _expand(w: MXTensor, chunk: int) -> Tensor:
        e = w.shape[0]
        parts = []
        for lo in range(0, e, chunk):
            hi = min(e, lo + chunk)
            sub = MXTensor(w.codes[lo:hi], w.scales[lo:hi], w.elem_format, (hi - lo, *w.shape[1:]))
            parts.append(mx_dequantize(sub).to(torch.bfloat16))
        return torch.cat(parts)

    @staticmethod
    def _act(x: Tensor, quant: bool) -> Tensor:
        if not quant:
            return x
        xq = mx_dequantize(mxfp8_act_quant_fwd_cuda(x.detach())).to(x.dtype)
        return x + (xq - x).detach()  # straight-through

    def run(self, x_rows: Tensor, offsets: Tensor, p_s: Tensor, quant: bool):
        """``(y_rows BF16 [M, H], backward(dy_rows) -> (dx FP32 [M, H], dp_s FP32 [M]))``."""
        ffn = self.w2.shape[2]
        xs = x_rows.detach().requires_grad_(True)
        ps = p_s.detach().requires_grad_(True)
        bounds = offsets.tolist()
        ys = []
        with torch.enable_grad():
            for e in range(len(bounds) - 1):
                lo, hi = bounds[e], bounds[e + 1]
                if lo == hi:
                    continue
                z = F.linear(self._act(xs[lo:hi], quant), self.w1[e])
                g = z[:, :ffn].float().clamp(max=GATE_CLAMP_MAX)
                u = z[:, ffn:].float().clamp(min=UP_CLAMP_MIN, max=UP_CLAMP_MAX)
                h = ((g * torch.sigmoid(g)) * u * ps[lo:hi, None]).to(torch.bfloat16)
                ys.append(F.linear(self._act(h, quant), self.w2[e]))
            y = torch.cat(ys)

        def backward(dy_rows: Tensor):
            y.backward(dy_rows.to(torch.bfloat16))
            return xs.grad.float(), ps.grad

        return y.detach(), backward


# --------------------------------------------------------------------------- the layer


class K31ReducedMoE:
    """Frozen reduced layer; see the module docstring."""

    def __init__(self, cfg: K31MoEConfig | None = None, device: str = "cuda") -> None:
        self.cfg = cfg or K31MoEConfig()
        self.device = device
        self.contract = K31RouterContract()
        g = torch.Generator(device=device).manual_seed(self.cfg.seed)
        self.gate_w = (
            torch.randn(ROUTED, HIDDEN, generator=g, device=device)
            * (self.cfg.logit_std / HIDDEN**0.5)
        ).contiguous()
        self.bias = torch.randn(ROUTED, generator=g, device=device) * 5e-3
        self.w1 = self._mx_weights(g, 2 * self.cfg.ffn, HIDDEN, 1.0 / HIDDEN**0.5)
        self.w2 = self._mx_weights(g, HIDDEN, self.cfg.ffn, 1.0 / self.cfg.ffn**0.5)
        self.shared_ids = torch.arange(ROUTED, ROUTED + SHARED, device=device)
        self.backend = Sm90FusedMoeMlp()
        self._ref: Bf16RefExperts | None = None
        self.head = self._calibrated_head(g)
        self._hash_mul = (
            torch.randint(1, 2**31, (HIDDEN,), generator=g, device=device, dtype=torch.int64) * 2
            + 1
        )

    # ---------------------------------------------------------------- construction
    def _mx_weights(self, g, n: int, k: int, scale: float, chunk: int = 32) -> MXTensor:
        experts = ROUTED + SHARED
        codes, scales = [], []
        for lo in range(0, experts, chunk):
            m = min(chunk, experts - lo)
            w = torch.randn(m, n, k, generator=g, device=self.device) * scale
            q = mx_quantize(w, "e2m1")
            codes.append(q.codes)
            scales.append(q.scales)
            del w, q
        return MXTensor(torch.cat(codes), torch.cat(scales), "e2m1", (experts, n, k))

    def _calibrated_head(self, g) -> Tensor:
        """BF16 head ``[V, H]`` scaled so the logits have ``head_logit_std`` on a probe batch."""
        x, _ = self.make_tokens(256, seed=10_000 + self.cfg.seed)
        out = self.forward(x, None, grad=False, with_logp=False).out.float()
        head = torch.randn(self.cfg.vocab, HIDDEN, generator=g, device=self.device)
        std = (out @ head.T).std().item()
        return (head * (self.cfg.head_logit_std / std)).to(torch.bfloat16).contiguous()

    def ref_experts(self) -> Bf16RefExperts:
        if self._ref is None:
            self._ref = Bf16RefExperts(self.w1, self.w2)
        return self._ref

    def make_tokens(self, tokens: int, seed: int = 0) -> tuple[Tensor, Tensor]:
        """BF16 normalised-activation-like hidden states and selected-token ids."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(tokens, HIDDEN, generator=g, device=self.device).bfloat16()
        t = torch.randint(0, self.cfg.vocab, (tokens,), generator=g, device=self.device)
        return x, t

    # ---------------------------------------------------------------- stages
    def route(
        self, x: Tensor, router: str, replay_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``(weights, ids, logits)``; with ``replay_ids`` the selection is replaced (R3)."""
        scale = self.contract.routed_scaling_factor
        if router == "native":
            return native_route(x, self.gate_w, self.bias, scale, replay_ids)
        if router != "strict":
            raise ValueError("router must be 'strict' or 'native'")
        if replay_ids is not None:  # R3: no selection, the gate GEMM and the replayed weights
            logits = k31_gate_logits(x, self.gate_w)
            ids = replay_ids.int().contiguous()
            return strict_weights_for_ids(logits, ids, scale), ids, logits
        return k31_router_forward(x, self.gate_w, self.bias, self.contract)

    def _dispatch(self, ids16: Tensor, w16: Tensor):
        t = ids16.shape[0]
        all_ids = torch.cat([ids16.long(), self.shared_ids.expand(t, -1)], 1)
        flat = all_ids.reshape(-1)
        _, perm = torch.sort(flat, stable=True)
        m = perm.numel()
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(m, device=perm.device)
        counts = torch.bincount(flat, minlength=ROUTED + SHARED)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()
        p_s = torch.cat([w16.float(), w16.new_ones(t, SHARED).float()], 1).reshape(-1)[perm]
        return all_ids, perm // SLOTS, inv.view(t, SLOTS), offsets, p_s

    def _order_inv(self, inv: Tensor, all_ids: Tensor, order: str) -> Tensor:
        if order == "expert_id":
            return inv.gather(1, torch.argsort(all_ids, dim=1, stable=True))
        return inv

    def _combine(self, rows, inv, all_ids, order, out_dtype):
        if order in ("ep_rank", "ep_rank_bf16"):
            per_rank = -(-(ROUTED + SHARED) // self.cfg.ep_size)
            # BF16 partials only where the rows are BF16 expert outputs (the forward combine).
            part = (
                torch.bfloat16
                if order == "ep_rank_bf16" and rows.dtype == torch.bfloat16
                else torch.float32
            )
            return ep_rank_combine(rows, inv, all_ids, per_rank, out_dtype, part)
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        return k31_moe_combine_cuda(rows, self._order_inv(inv, all_ids, order), out_dtype)

    def _row_hash(self, y_rows: Tensor) -> Tensor:
        out = torch.empty(y_rows.shape[0], dtype=torch.int64, device=y_rows.device)
        for lo in range(0, y_rows.shape[0], 2048):
            blk = y_rows[lo : lo + 2048].contiguous().view(torch.int16).long()
            out[lo : lo + 2048] = (blk * self._hash_mul).sum(1)
        return out

    # ---------------------------------------------------------------- forward / backward
    def forward(
        self,
        x: Tensor,
        targets: Tensor | None,
        *,
        router: str = "strict",
        replay_ids: Tensor | None = None,
        expert: str = "mx",
        quant: bool = False,
        order: str = "slot",
        slot_perm: Tensor | None = None,
        grad: bool = False,
        with_logp: bool = True,
        hash_rows: bool = False,
    ) -> Run:
        """One pass over ``x`` ``[T, 7168]`` BF16 (``grad``: also dL/dx of ``sum(logp)``)."""
        from rl_engine.kernels.ops.cuda.logprob_dsv4.dsv4_logprob import selected_logprob

        with torch.no_grad():
            w16, ids16, logits = self.route(x, router, replay_ids)
            if slot_perm is not None:  # same set, different slot order
                ids_c, w_c = ids16.gather(1, slot_perm), w16.gather(1, slot_perm)
            else:
                ids_c, w_c = ids16, w16
            all_ids, token, inv, offsets, p_s = self._dispatch(ids_c, w_c)
            x_rows = x.index_select(0, token)
            if expert == "mx":
                x_q = mxfp8_act_quant_fwd_cuda(x_rows)
                batch = ExpertBatch(
                    x=x_rows,
                    expert_offsets=offsets,
                    p_s=p_s,
                    w1=self.w1,
                    w2=self.w2,
                    lora=None,
                    output_slot=token.int(),
                    numeric_profile=SM90_PROFILE,
                )
                y_rows = self.backend.forward(batch, x_q)
            elif expert == "bf16":
                y_rows, bf16_bwd = self.ref_experts().run(x_rows, offsets, p_s, quant)
            else:
                raise ValueError("expert must be 'mx' or 'bf16'")
            out = self._combine(y_rows, inv, all_ids, order, torch.bfloat16)
            if hash_rows:
                ex_ids, ex_hash = self._canonical_rows(all_ids, inv, y_rows)
            else:
                ex_ids = ex_hash = torch.empty(0, device=x.device, dtype=torch.int64)
        logp = torch.empty(0, device=x.device)
        dx = None
        if with_logp:
            leaf = out.detach().requires_grad_(grad)
            with torch.enable_grad() if grad else torch.no_grad():
                logp, _ = selected_logprob(leaf, self.head, targets)
                if grad:
                    logp.sum().backward()
            logp = logp.detach()
        if grad and with_logp:
            with torch.no_grad():
                dy_rows = leaf.grad.index_select(0, token)
                if expert == "mx":
                    dx_rows, dp = self.backend.backward(batch, x_q, dy_rows)
                else:
                    dx_rows, dp = bf16_bwd(dy_rows)
                dx_exp = self._combine(dx_rows, inv, all_ids, order, torch.float32)
                dp_slots = dp[inv][:, :TOPK]
                if slot_perm is not None:
                    dp_slots = torch.zeros_like(dp_slots).scatter_(1, slot_perm, dp_slots)
                dx = dx_exp + self._router_dx(x, router, logits, ids16, dp_slots)
        return Run(logits, ids_c, w_c, ex_ids, ex_hash, out, logp, dx)

    def _router_dx(self, x, router, logits, ids, dw) -> Tensor:
        scale = self.contract.routed_scaling_factor
        if router == "native":
            return native_router_dx(x, self.gate_w, self.bias, ids, dw, scale)
        return k31_router_backward_dx(logits, ids, dw, self.gate_w, self.contract)

    def _canonical_rows(self, all_ids: Tensor, inv: Tensor, y_rows: Tensor):
        """Per token, the 18 (expert id, row hash) pairs sorted by expert id."""
        h = self._row_hash(y_rows)[inv]
        order = torch.argsort(all_ids, dim=1, stable=True)
        return all_ids.gather(1, order), h.gather(1, order)

    def forward_chunked(
        self,
        x: Tensor,
        targets: Tensor,
        batch: int,
        *,
        grad_tokens: int = 0,
        replay_ids: Tensor | None = None,
        **kw,
    ) -> Run:
        """Decode-style rollout: ``batch`` tokens at a time, concatenated.

        ``grad_tokens``: the first that many tokens also run the backward (batches are cut at
        that boundary), ``replay_ids`` is sliced per chunk.
        """
        parts = []
        for lo in range(0, x.shape[0], batch):
            hi = min(x.shape[0], lo + batch)
            parts.append(
                self.forward(
                    x[lo:hi],
                    targets[lo:hi],
                    replay_ids=None if replay_ids is None else replay_ids[lo:hi],
                    grad=lo < grad_tokens,
                    **kw,
                )
            )
        return concat_runs(parts)


def concat_runs(parts: list[Run]) -> Run:
    dxs = [p.dx for p in parts if p.dx is not None]
    return Run(
        logits=torch.cat([p.logits for p in parts]),
        ids=torch.cat([p.ids for p in parts]),
        weights=torch.cat([p.weights for p in parts]),
        ex_ids=torch.cat([p.ex_ids for p in parts]),
        ex_hash=torch.cat([p.ex_hash for p in parts]),
        out=torch.cat([p.out for p in parts]),
        logp=torch.cat([p.logp for p in parts]),
        dx=torch.cat(dxs) if dxs else None,
    )
