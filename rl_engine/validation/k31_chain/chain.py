# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Generic K-layer Kimi-K3.1 text chain on real checkpoint tensors (RFC #924 item 27).

One layer implementation runs in two modes over the same boundary store:

* **train**: packed varlen prefill of whole requests (``KDA`` via ``kda_recurrent``, ``DSA`` over
  the packed key table), optional autograd for the selected-token logp (``run_train_backward``);
* **rollout**: per-request chunked prefill followed by token-by-token decode batched across
  requests, KDA state in the #967 hybrid cache pools (``kda_decode_`` in place), DSA latent KV and
  FP8 indexer keys in the #967 paged cache, q/k/v conv windows (CUDA ``k31_kda_short_conv``) in
  chain-owned pools keyed by the same slots.

Operators are injected through :class:`Ops`: :class:`StrictOps` is the contract; ablation rows
subclass it and change exactly one operator; :class:`HFOps` is a plain transcription of the public
Kimi-K3 text code (``modeling_kimi_linear.py``) used as the *reference contract* (never claimed
equal).

Transcribed rules (file:line of ``modeling_kimi_linear.py`` in the public K3 repo):
RMSNorm 226-239 (fp32 stats, ``weight * x.to(dtype)``), SituAndMul 64-85, MLA 335-474 (NoPE: no
rotation, ``q_rot``/``k_rot`` concatenated; output gate ``sigmoid(g_proj(x))``), KDA 477-663,
MoE gate 666-759 (fp32 gate GEMM, sigmoid scores, bias only for the choice, renormalise), sparse
MoE block 762-838 (latent down/up + ``routed_expert_norm``, shared experts added), decoder layer
with AttnRes 973-1046, ``_apply_attn_res`` 1075-1087, model forward 1138-1224. K3.1-only parts
that are not public (DSA indexer, ``dsa`` layer wiring) are assumptions labelled ``ASSUMPTION``
below.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.ops.activation.situ_glu import situ_glu
from rl_engine.ops.attention.dsa_topk import dsa_topk_select, packed_causal_ranges
from rl_engine.ops.attention.k31_hybrid_cache import K31HybridCacheConfig, K31HybridStateCache
from rl_engine.ops.linear_attn.k31_short_conv import K31_SHORT_CONV_PROFILE
from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv as cuda_short_conv
from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv_decode_
from rl_engine.ops.linear_attn.kda import kda_decode_, kda_profile, kda_recurrent
from rl_engine.ops.norm.attn_res import attn_res_mix
from rl_engine.ops.norm.k31_attn_res_history import attn_res_history_commit
from rl_engine.ops.router.k31_router import k31_gate_logits
from rl_engine.validation.k31_chain.boundaries import (
    BoundaryMeta,
    BoundaryStore,
    DriftReport,
    compare_stores,
    emit_trace,
)
from rl_engine.validation.k31_chain.config import DIMS, contracts, layer_schedule
from rl_engine.validation.k31_chain.ops import (
    det_linear,
    gated_rmsnorm_tree,
    indexer_quantize_k,
    indexer_quantize_q,
)
from rl_engine.validation.k31_chain.ops import kda_short_conv as torch_short_conv
from rl_engine.validation.k31_chain.ops import kda_short_conv_step as torch_short_conv_step
from rl_engine.validation.k31_chain.ops import (
    layernorm_tree,
    sparse_attention_ref,
    sparse_attention_ref_autograd,
    strict_rmsnorm,
)
from rl_engine.validation.k31_chain.weights import ChainWeights, fixture_token_ids

CT = contracts()
DET_ID = "rlkernel.det_gemm.cublaslt_nosplitk.v1"


class StopForward(Exception):
    """Raised by ``stop_at`` to hand back an intermediate tensor (expert calibration)."""

    def __init__(self, value: Tensor):
        super().__init__("stop")
        self.value = value


# --------------------------------------------------------------------------- operator sets


@contextmanager
def _blas(lib: str):
    prev = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(lib)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(prev)


class StrictOps:
    """The strict contract: every operator is bitwise row/batch invariant."""

    name = "strict"
    reference_dsa = False
    #: ablation row injected into the ROLLOUT side only (``train_side`` ops stay strict)
    rollout_only = True

    # --- metadata -------------------------------------------------------------------------
    def meta(self, op: str) -> BoundaryMeta:
        table = {
            "linear": (DET_ID, "det-gemm-nosplitk-bf16"),
            "rmsnorm": ("rl_engine._C.rmsnorm_forward", "rmsnorm-row-tree-v1"),
            "attn_res": ("attn_res_mix.cuda", "attn-res-cuda-v1"),
            "situ": ("situ_glu.cuda", "situ-glu-cuda-v1"),
            "kda": ("kda_recurrent.cuda", kda_profile("cuda")),
            "conv": ("k31_kda_short_conv.cuda", K31_SHORT_CONV_PROFILE),
            "gnorm": ("k31_chain.gated_rmsnorm_tree", "gated-rmsnorm-tree-fp32-v1"),
            "router": ("k31_router.cuda", "k31-router-top16-v1"),
            "combine": ("k31_chain.combine_slot_order", "moe-combine-slot-order-fp32-v1"),
            "topk": ("dsa_topk.stable_cuda", "k31-dsa-topk-2048-v1"),
            "indexer": ("deepgemm.fp8_mqa_logits+stable", "k31-indexer-fp8-deepgemm-v1"),
            "sparse": ("k31_chain.sparse_attention_ref", "sparse-attn-tree-fp32-v1"),
            "lmhead": ("fused_linear_logp_sm90", "cuda-det-gemm-linear-logp-sm90-contract-v2"),
            "torch": ("torch.elementwise", "torch-fp32-elementwise"),
            "history": ("k31_attn_res_history.cuda", "k31-attn-res-history-v1"),
        }
        impl, prof = table[op]
        return BoundaryMeta(impl, prof)

    # --- dense / norm / activation ----------------------------------------------------------
    def linear(self, x: Tensor, w: Tensor) -> Tensor:
        return det_linear(x, w)

    def rmsnorm(self, x: Tensor, w: Tensor, eps: float) -> Tensor:
        return strict_rmsnorm(x, w, eps)

    # --- AttnRes block history (item 28) ----------------------------------------------------
    def commit_layer(self, li: int) -> bool:
        """True when the prefix entering layer ``li`` is committed as a block summary."""
        return li % DIMS.block == 0  # modeling_kimi_linear.py:995 (0-based layer index)

    def commit(self, hist: Optional[Tensor], prefix: Tensor) -> Tensor:
        """Append ``prefix`` to the stacked history ``[T, k, H]`` (fixed slot order)."""
        return attn_res_history_commit(hist, prefix)

    def gather(self, hist: Tensor) -> Tensor:
        """The history exactly as the mix reads it (strict: commit order)."""
        return hist

    def attn_res(self, prefix: Tensor, hist: Tensor, nw: Tensor, pw: Tensor) -> Tensor:
        return attn_res_mix(prefix.contiguous(), hist, nw, pw, contract=CT["attn_res"])

    def situ(self, gate_up: Tensor) -> Tensor:
        return situ_glu(
            gate_up.contiguous(),
            beta=DIMS.situ_beta,
            linear_beta=DIMS.situ_linear_beta,
            impl="cuda",
        )

    # --- MoE ---------------------------------------------------------------------------------
    def router(self, x: Tensor, gate_f32: Tensor, bias: Tensor, mask: Tensor):
        """Real gate GEMM, then mask BOTH the logits and the choice bias of excluded experts."""
        from rl_engine.kernels.ops.cuda.router.k31_router import k31_route_topk_cuda

        logits = k31_gate_logits(x, gate_f32)
        ninf = float("-inf")
        masked = logits.masked_fill(~mask, ninf)
        bias_m = bias.masked_fill(~mask, ninf)
        w, ids = k31_route_topk_cuda(masked, bias_m, CT["router"].routed_scaling_factor)
        return w, ids, logits

    def combine(self, out: Tensor, w: Tensor, ids: Tensor) -> Tensor:
        """Fixed router-rank slot order 0..15, FP32 sequential adds, one BF16 rounding."""
        acc = out[:, 0].float() * w[:, 0:1]
        for s in range(1, out.shape[1]):
            acc = acc + out[:, s].float() * w[:, s : s + 1]
        return acc.to(out.dtype)

    # --- KDA ---------------------------------------------------------------------------------
    def conv_prefill(self, x, w, cu, initial_state=None):
        """q/k/v short conv, packed prefill: the CUDA kernel (fails closed without the symbol).

        ``initial_state`` / the returned final state use the kernel layout ``[N, C, W - 1]``.
        """
        return cuda_short_conv(x, w, torch.tensor(cu, dtype=torch.int32), initial_state)

    def conv_decode(self, x, w, pool, slots):
        """One decode token per sequence; the chain owns the (unique, in-range) slots."""
        return kda_short_conv_decode_(x, w, pool, slots, check_slots=False)

    def kda_train(self, q, k, v, g, beta, A_log, dt_bias, cu):
        cu_t = torch.tensor(cu, dtype=torch.int32, device=q.device)
        return kda_recurrent(
            q, k, v, g, beta, A_log, dt_bias, cu_t, contract=CT["kda"], impl="cuda"
        )

    def kda_serve(self, q, k, v, g, beta, A_log, dt_bias, pool, slots, cu):
        self.state_roundtrip(pool, slots)
        cu_t = torch.tensor(cu, dtype=torch.int64, device=q.device)
        return kda_decode_(
            q, k, v, g, beta, A_log, dt_bias, pool, slots, contract=CT["kda"], impl="cuda",
            cu_seqlens=cu_t,
        )  # fmt: skip

    def state_roundtrip(self, pool: Tensor, slots: Tensor) -> None:
        """Strict: the FP32 state stays FP32 between calls (A2 overrides)."""

    # --- DSA ---------------------------------------------------------------------------------
    def dsa_logits(self, q8, w_eff, k8, ksc, ks, ke) -> Tensor:
        from rl_engine.kernels.ops.cuda.indexer import select

        return select.indexer_logits_prefill(q8, w_eff, k8, ksc, ks, ke)

    def dsa_topk(self, scores: Tensor, starts: Tensor, ends: Tensor) -> Tensor:
        return dsa_topk_select(scores, starts, ends, contract=CT["dsa"], impl="cuda")

    def dsa_attend(self, q4, K, V, idx, scale, cu, grad=False) -> Tensor:
        fn = sparse_attention_ref_autograd if grad else sparse_attention_ref
        return fn(q4, K, V, idx, scale=scale)


class HFOps(StrictOps):
    """Transcription of the public K3 text code (the *reference contract*, not strict)."""

    name = "hf_reference"
    reference_dsa = True

    def meta(self, op: str) -> BoundaryMeta:
        return BoundaryMeta(f"hf.{op}", f"hf-transcription-{op}")

    def linear(self, x, w):
        with _blas("cublas"):
            return F.linear(x, w)

    def rmsnorm(self, x, w, eps):  # modeling_kimi_linear.py:232-239
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return w * xf.to(x.dtype)

    def commit(self, hist, prefix):  # modeling_kimi_linear.py:996-997 (torch.cat)
        p = prefix.unsqueeze(1)
        return p.contiguous() if hist is None else torch.cat([hist, p], dim=1)

    def attn_res(self, prefix, hist, nw, pw):  # modeling_kimi_linear.py:1075-1087
        v = torch.cat((hist, prefix.unsqueeze(1)), dim=1)
        vf = v.float()
        k = vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + DIMS.eps)
        sw = nw.float() * pw.float()
        probs = (k * sw).sum(-1).softmax(-1).unsqueeze(1)
        return torch.matmul(probs, vf).squeeze(1).to(v.dtype)

    def situ(self, gate_up):  # modeling_kimi_linear.py:64-85
        d = gate_up.shape[-1] // 2
        gate, up = gate_up[..., :d].float(), gate_up[..., d:].float()
        beta, lb = DIMS.situ_beta, DIMS.situ_linear_beta
        a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        up = lb * torch.tanh(up / lb)
        return (a * up).to(gate_up.dtype)

    def router(self, x, gate_f32, bias, mask):  # modeling_kimi_linear.py:703-759
        logits = F.linear(x.float(), gate_f32)
        scores = logits.sigmoid()
        choice = scores + bias.unsqueeze(0)
        choice = choice.masked_fill(~mask, float("-inf"))
        _, ids = torch.topk(choice, k=DIMS.top_k, dim=-1, sorted=False)
        w = scores.gather(1, ids)
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w, ids.to(torch.int32), logits

    def combine(self, out, w, ids):  # modeling_kimi_linear.py:868-875
        return (out.float() * w.unsqueeze(-1)).sum(dim=1).to(out.dtype)

    def conv_prefill(self, x, w, cu, initial_state=None):
        """Torch stand-in (the golden before the CUDA kernel); state layout ``[N, C, W - 1]``."""
        init = None if initial_state is None else initial_state.transpose(1, 2)
        y, fin = torch_short_conv(x, w, cu, init)
        return y, fin.transpose(1, 2).contiguous()

    def conv_decode(self, x, w, pool, slots):
        return torch_short_conv_step(x, w, pool.transpose(1, 2), slots)

    def kda_train(self, q, k, v, g, beta, A_log, dt_bias, cu):
        from rl_engine.reference.linear_attn.kda import kda_sequence_reference

        cu_t = torch.tensor(cu, dtype=torch.int64, device=q.device)
        o, _ = kda_sequence_reference(
            q, k, v, g, beta, A_log, dt_bias, cu_t, CT["kda"], compute_dtype=torch.float32
        )
        return o.to(q.dtype)

    def dsa_attend(self, q4, K, V, idx, scale, cu, grad=False):
        """ASSUMPTION: dense eager attention (bf16 matmuls, fp32 softmax) restricted to the keys
        of ``idx`` (global ids); K3.1's exact DSA kernel is not public."""
        t, h, _ = q4.shape
        out = torch.zeros(t, h, V.shape[-1], dtype=torch.float32, device=q4.device)
        for a, b in zip(cu[:-1], cu[1:]):
            ln = b - a
            sel = torch.zeros(ln, ln, dtype=torch.bool, device=q4.device)
            loc = idx[a:b].long() - a
            valid = idx[a:b] >= 0
            sel.scatter_(1, loc.clamp(min=0), valid)
            qh, kh, vh = (x[a:b].transpose(0, 1) for x in (q4, K, V))
            s = torch.matmul(qh, kh.transpose(-1, -2)) * scale
            s = s.float().masked_fill(~sel.unsqueeze(0), float("-inf"))
            p = s.softmax(-1).to(q4.dtype)
            out[a:b] = torch.matmul(p, vh).transpose(0, 1).float()
        return out

    def dsa_select_ref(self, qi, wi, ki, cu, topk):
        """ASSUMPTION: bf16 indexer inputs, fp32 ``sum_h w_h relu(q_h . k)``, ``torch.topk``."""
        t = qi.shape[0]
        idx = torch.full((t, topk), -1, dtype=torch.int32, device=qi.device)
        for a, b in zip(cu[:-1], cu[1:]):
            ln = b - a
            dots = torch.einsum("thd,sd->tsh", qi[a:b].float(), ki[a:b].float()).relu()
            sc = (dots * wi[a:b].unsqueeze(1)).sum(-1)
            causal = torch.tril(torch.ones(ln, ln, dtype=torch.bool, device=qi.device))
            sc = sc.masked_fill(~causal, float("-inf"))
            kk = min(topk, ln)
            vals, ids = torch.topk(sc, kk, dim=1)
            ids = torch.where(vals > float("-inf"), ids, -1).to(torch.int32)
            idx[a:b, :kk] = ids
        return idx


# --- ablation rows (one operator changed, applied to the ROLLOUT side unless stated) -------


class A1TopkTies(StrictOps):
    """A1: native ``torch.topk`` tie rule in the DSA selector."""

    name = "A1_torch_topk"

    def dsa_topk(self, scores, starts, ends):
        out = torch.empty(scores.shape[0], DIMS.topk, dtype=torch.int32, device=scores.device)
        cols = torch.arange(scores.shape[1], device=scores.device)
        for i in range(0, scores.shape[0], 256):
            s, e = starts[i : i + 256, None], ends[i : i + 256, None]
            valid = (cols[None] >= s) & (cols[None] < e)
            kk = min(DIMS.topk, scores.shape[1])
            pick = torch.topk(scores[i : i + 256].masked_fill(~valid, -math.inf), kk, dim=1)
            ok = valid.gather(1, pick.indices)
            res = torch.where(ok, pick.indices - s, -1).to(torch.int32)
            out[i : i + 256] = F.pad(res, (0, DIMS.topk - kk), value=-1)
        return out


class A2Fp16State(StrictOps):
    """A2: KDA recurrent state round-trips through FP16 between calls (chunks / decode steps)."""

    name = "A2_fp16_state"

    def state_roundtrip(self, pool, slots):
        pool[slots] = pool[slots].half().float()


class A3DefaultGemm(StrictOps):
    """A3: default cuBLAS GEMM (no no-split-K contract) for every dense projection."""

    name = "A3_default_gemm"
    rollout_only = False  # both sides use the native GEMM; only the batch shape differs

    def linear(self, x, w):
        with _blas("cublas"):
            return F.linear(x, w)


class A4ArrivalCombine(StrictOps):
    """A4: MoE combine accumulates in expert-id (arrival) order instead of router-rank order."""

    name = "A4_arrival_combine"

    def combine(self, out, w, ids):
        order = torch.argsort(ids, dim=1)
        o = out.gather(1, order.unsqueeze(-1).expand(-1, -1, out.shape[-1]))
        ww = w.gather(1, order)
        acc = o[:, 0].float() * ww[:, 0:1]
        for s in range(1, o.shape[1]):
            acc = acc + o[:, s].float() * ww[:, s : s + 1]
        return acc.to(out.dtype)


class A5Bf16AttnRes(StrictOps):
    """A5: AttnRes score / softmax / weighted sum accumulate in BF16."""

    name = "A5_bf16_attnres"

    def attn_res(self, prefix, hist, nw, pw):
        v = torch.cat((hist, prefix.unsqueeze(1)), dim=1)
        keys = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + DIMS.eps)
        sw = nw * pw
        probs = (keys * sw).sum(-1).softmax(-1).unsqueeze(1)
        return torch.matmul(probs, v).squeeze(1)


ABLATIONS = {
    "A1": A1TopkTies,
    "A2": A2Fp16State,
    "A3": A3DefaultGemm,
    "A4": A4ArrivalCombine,
    "A5": A5Bf16AttnRes,
}


# --------------------------------------------------------------------------- fixture


@dataclass
class Fixture:
    lengths: tuple
    inputs: List[Tensor]  # per request [L] int64 (device)
    targets: List[Tensor]  # per request [L] next-token ids
    cu: List[int]  # canonical packed boundaries

    @property
    def total(self) -> int:
        return self.cu[-1]

    @property
    def n(self) -> int:
        return len(self.lengths)


def build_fixture(weights: ChainWeights, lengths: Sequence[int], seed: int = 20261207) -> Fixture:
    ids = fixture_token_ids(lengths, weights.embed_window, seed)
    dev = weights.device
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + int(n))
    return Fixture(
        tuple(int(n) for n in lengths),
        [i[:-1].to(dev) for i in ids],
        [i[1:].to(dev) for i in ids],
        cu,
    )


# --------------------------------------------------------------------------- batches


@dataclass
class Seg:
    """The packed segments of one forward call."""

    lengths: List[int]
    pos: Tensor  # int64 [T] canonical rows
    starts: List[int]  # tokens of each segment already cached (0 in train)
    reqs: List[int]

    @property
    def cu(self) -> List[int]:
        out = [0]
        for n in self.lengths:
            out.append(out[-1] + n)
        return out

    @property
    def total(self) -> int:
        return sum(self.lengths)


@dataclass
class Rollout:
    cache: K31HybridStateCache
    handles: Dict[int, object]
    conv: Dict[int, Dict[str, Tensor]]
    kda_slots: Dict[int, int]


@dataclass
class RunResult:
    store: BoundaryStore
    logp: Tensor  # [total] fp32 (zeros for rows not run)
    seconds: float = 0.0
    tokens: int = 0
    extra: dict = field(default_factory=dict)


class K31Chain:
    """K-layer chain; ``ops`` selects the operator contract (strict / ablation / reference)."""

    def __init__(
        self,
        weights: ChainWeights,
        ops: Optional[StrictOps] = None,
        *,
        trace_history: bool = False,
        offload_store: Optional[bool] = None,
    ):
        """``trace_history`` adds the AttnRes block-history boundaries (item 28); ``offload_store``
        keeps boundary tensors in host memory (default: chains deeper than four layers)."""
        self.w = weights
        self.ops = ops or StrictOps()
        self.num_layers = weights.num_layers
        self.trace_history = bool(trace_history)
        self.offload = self.num_layers > 4 if offload_store is None else bool(offload_store)
        #: slots of the zero-padded history boundary: embedding + one per completed block + 1
        self.max_blocks = self.num_layers // DIMS.block + 2
        self.schedule = layer_schedule(self.num_layers)
        self._stop: Optional[tuple] = None
        #: when a list, every op boundary appends ``((layer, group, name, op), cuda_event)``
        self.timer: Optional[list] = None
        self._prep()

    def _prep(self):
        for lw in self.w.layers:
            t = lw.t
            if lw.kind == "kda":
                for s in "qkv":
                    t[f"conv_{s}"] = t[f"self_attn.{s}_conv1d.weight"].reshape(-1, DIMS.conv_width)
            if lw.mlp == "moe" and "gate_f32" not in t:
                t["gate_f32"] = t["block_sparse_moe.gate.weight"].float().contiguous()

    # ----------------------------------------------------------------------------- recording
    def _rec(self, store, seg, li, group, name, t, op):
        if self.timer is not None:  # profiling: a CUDA event at every op boundary (no host sync)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.timer.append(((li, group, name, op), ev))
        if store is not None:
            store.put(li, group, name, t, seg.pos, self.ops.meta(op))

    # ----------------------------------------------------------------------------- layer
    def _rec_history(self, store, seg, li, hist, op):
        """The block history as the mix reads it, zero padded to ``max_blocks`` slots so every
        run (strict or ablated, any number of committed blocks) fills one fixed-shape boundary."""
        t = hist.reshape(hist.shape[0], -1)
        pad = self.max_blocks * DIMS.hidden - t.shape[1]
        self._rec(store, seg, li, "attnres", "history", F.pad(t, (0, pad)), op)

    def run_layer(self, li, prefix, hist, seg: Seg, rt: Optional[Rollout], store, grad=False):
        """One decoder layer. ``hist`` is the stacked block history ``[T, k, H]`` (or ``None``
        before the first commit): ``block_residual`` of modeling_kimi_linear.py:973-1046."""
        lw, ops, D = self.w.layers[li], self.ops, DIMS
        rec = lambda g, n, t, op: self._rec(store, seg, li, g, n, t, op)  # noqa: E731
        h = prefix
        if hist is not None:  # modeling_kimi_linear.py:987 (block_residual.shape[1] > 0)
            h = ops.attn_res(
                prefix, ops.gather(hist), lw["self_attention_res_norm.weight"],
                lw["self_attention_res_proj.weight"],
            )  # fmt: skip
            rec("attnres", "attn_mix", h, "attn_res")
        if ops.commit_layer(li):  # modeling_kimi_linear.py:995-998
            if self.trace_history:
                rec("attnres", "block_commit", prefix, "history")
            hist = ops.commit(hist, prefix)
            prefix = None
        if self.trace_history and hist is not None:
            self._rec_history(store, seg, li, ops.gather(hist), "history")
        x = ops.rmsnorm(h, lw["input_layernorm.weight"], D.eps)
        rec("norm", "input_norm", x, "rmsnorm")
        a = (
            self._kda_block(li, lw, x, seg, rt, store, grad)
            if lw.kind == "kda"
            else self._dsa_block(li, lw, x, seg, rt, store, grad)
        )
        rec("attention", "attn_out", a, "linear")
        prefix = a if prefix is None else prefix + a
        rec("attnres", "prefix_attn", prefix, "torch")
        m = ops.attn_res(
            prefix, ops.gather(hist), lw["mlp_res_norm.weight"], lw["mlp_res_proj.weight"]
        )  # fmt: skip
        rec("attnres", "mlp_mix", m, "attn_res")
        xn = ops.rmsnorm(m, lw["post_attention_layernorm.weight"], D.eps)
        rec("norm", "post_norm", xn, "rmsnorm")
        if self._stop == (li, "router_input"):
            raise StopForward(xn)
        mo = (
            self._dense_mlp(li, lw, xn, seg, store)
            if lw.mlp == "dense"
            else self._moe(li, lw, xn, seg, store)
        )
        prefix = prefix + mo
        rec("attnres", "layer_out", prefix, "torch")
        return prefix, hist

    # ----------------------------------------------------------------------------- KDA
    def _kda_block(self, li, lw, x, seg, rt, store, grad):
        ops, D = self.ops, DIMS
        rec = lambda g, n, t, op: self._rec(store, seg, li, g, n, t, op)  # noqa: E731
        T = x.shape[0]
        W = lambda n: lw[f"self_attn.{n}.weight"]  # noqa: E731
        raw = {}
        for s in "qkv":
            raw[s] = ops.linear(x, W(f"{s}_proj"))
            rec("attention", f"{s}_proj", raw[s], "linear")
        conv = {}
        slots = None
        if rt is not None:
            slots = torch.tensor(
                [rt.kda_slots[r] for r in seg.reqs], dtype=torch.int64, device=x.device
            )
        for s in "qkv":
            if rt is None:
                y, _ = ops.conv_prefill(raw[s], lw[f"conv_{s}"], seg.cu)
            else:
                pool = rt.conv[li][s]
                if all(n == 1 for n in seg.lengths):
                    y = ops.conv_decode(raw[s], lw[f"conv_{s}"], pool, slots)
                else:
                    y, fin = ops.conv_prefill(raw[s], lw[f"conv_{s}"], seg.cu, pool[slots])
                    pool[slots] = fin
            conv[s] = y
            rec("attention", f"{s}_conv", y, "conv")
        fa = ops.linear(x, W("f_a_proj"))
        rec("attention", "f_a_proj", fa, "linear")
        g_raw = ops.linear(fa, W("f_b_proj"))
        rec("attention", "g_raw", g_raw, "linear")
        beta = ops.linear(x, W("b_proj"))
        rec("attention", "beta_raw", beta, "linear")
        H, K = D.heads, D.head_dim
        q4, k4, v4 = (conv[s].view(T, H, K) for s in "qkv")
        g4 = g_raw.view(T, H, K)
        A_log, dt_bias = lw["self_attn.A_log"], lw["self_attn.dt_bias"]
        if rt is None:
            o = ops.kda_train(q4, k4, v4, g4, beta, A_log, dt_bias, seg.cu)
        else:
            o = ops.kda_serve(
                q4, k4, v4, g4, beta, A_log, dt_bias, rt.cache._kda_recurrent[li], slots, seg.cu
            )  # fmt: skip
        rec("attention", "kda_core", o, "kda")
        gp = ops.linear(x, W("g_proj"))
        rec("attention", "g_proj", gp, "linear")
        on = gated_rmsnorm_tree(o, gp.view(T, H, K), lw["self_attn.o_norm.weight"], D.eps)
        rec("attention", "o_norm", on, "gnorm")
        return ops.linear(on.view(T, H * K), W("o_proj"))

    # ----------------------------------------------------------------------------- DSA / MLA
    def _dsa_block(self, li, lw, x, seg, rt, store, grad):
        ops, D = self.ops, DIMS
        rec = lambda g, n, t, op: self._rec(store, seg, li, g, n, t, op)  # noqa: E731
        T = x.shape[0]
        W = lambda n: lw[f"self_attn.{n}.weight"]  # noqa: E731
        q_a = ops.linear(x, W("q_a_proj"))
        rec("attention", "q_a_proj", q_a, "linear")
        q_an = ops.rmsnorm(q_a, W("q_a_layernorm"), D.small_norm_eps)
        rec("attention", "q_a_norm", q_an, "rmsnorm")
        q = ops.linear(q_an, W("q_b_proj"))
        rec("attention", "q_b_proj", q, "linear")
        kva = ops.linear(x, W("kv_a_proj_with_mqa"))
        rec("attention", "kv_a_proj", kva, "linear")
        c_n = ops.rmsnorm(kva[:, : D.kv_lora].contiguous(), W("kv_a_layernorm"), D.small_norm_eps)
        rec("attention", "kv_a_norm", c_n, "rmsnorm")
        k_rot = kva[:, D.kv_lora :]
        gp = ops.linear(x, W("g_proj"))
        rec("attention", "g_proj", gp, "linear")
        # ASSUMPTION (K3.1 indexer is not public): V3.2-style indexer on the normalised q latent
        # and the layer input; weights_proj scaled by n_heads^-0.5 * head_dim^-0.5 (= 1/64);
        # k_norm is LayerNorm(eps=1e-6) with bias; no RoPE (index_rope_dim=0); FP8 quant as in the
        # repo DeepGEMM path.
        qi = ops.linear(q_an, W("indexer.wq_b")).view(T, D.idx_heads, D.idx_dim)
        rec("indexer_topk", "index_q", qi, "linear")
        ki = layernorm_tree(
            ops.linear(x, W("indexer.wk")), W("indexer.k_norm"), lw["self_attn.indexer.k_norm.bias"],  # noqa: E501
            1e-6,
        )  # fmt: skip
        rec("indexer_topk", "index_k", ki, "gnorm")
        wi = ops.linear(x, W("indexer.weights_proj")).float() * (1.0 / 64.0)
        rec("indexer_topk", "index_w", wi, "linear")
        q8, w_eff = indexer_quantize_q(qi, wi)
        k8, ksc = indexer_quantize_k(ki)
        latent = torch.cat([c_n, k_rot], dim=-1).contiguous()
        q4 = q.view(T, D.heads, D.q_head)
        scale = D.q_head**-0.5
        if rt is None:
            ks, ke, _ = packed_causal_ranges(
                torch.tensor(seg.cu, dtype=torch.int32), device=x.device
            )
            if ops.reference_dsa:
                idx_local = ops.dsa_select_ref(qi, wi, ki, seg.cu, D.topk)
            else:
                logits = ops.dsa_logits(q8, w_eff, k8, ksc, ks, ke)
                idx_local = ops.dsa_topk(logits, ks, ke)
            rec("indexer_topk", "dsa_topk", idx_local, "topk")
            idx_global = torch.where(idx_local >= 0, idx_local + ks[:, None], idx_local)
            kvb = ops.linear(c_n, W("kv_b_proj"))
            rec("attention", "kv_b_proj", kvb, "linear")
            K_, V_ = self._expand_kv(kvb, k_rot, T)
            o = ops.dsa_attend(q4, K_, V_, idx_global, scale, seg.cu, grad=grad)
        else:
            o = self._dsa_rollout(
                li, lw, seg, rt, store, q4, c_n, k_rot, latent, q8, w_eff, k8, ksc
            )
        ob = o.to(torch.bfloat16)
        rec("attention", "sparse_attn", ob, "sparse")
        gated = (ob.float() * torch.sigmoid(gp.float()).view(T, D.heads, D.head_dim)).to(
            torch.bfloat16
        )
        rec("attention", "gated_attn", gated, "torch")
        return ops.linear(gated.view(T, D.heads * D.head_dim), W("o_proj"))

    @staticmethod
    def _expand_kv(kvb: Tensor, k_rot: Tensor, T: int):
        D = DIMS
        kv = kvb.view(T, D.heads, D.qk_nope + D.v_head)
        k_nope, v = kv[..., : D.qk_nope], kv[..., D.qk_nope :]
        K_ = torch.cat([k_nope, k_rot.unsqueeze(1).expand(-1, D.heads, -1)], dim=-1).contiguous()
        return K_, v.contiguous()

    def _dsa_rollout(self, li, lw, seg, rt, store, q4, c_n, k_rot, latent, q8, w_eff, k8, ksc):
        ops, D = self.ops, DIMS
        cache = rt.cache
        bs = cache.config.block_size
        outs = []
        off = 0
        for n, start, req in zip(seg.lengths, seg.starts, seg.reqs):
            h = rt.handles[req]
            sl = slice(off, off + n)
            new_slots = torch.tensor(
                h.token_slots(start, n, bs), dtype=torch.int64, device=q4.device
            )
            cache.write_dsa_tokens(
                li, latent[sl], k8[sl].view(torch.uint8).unsqueeze(1), ksc[sl].unsqueeze(1), new_slots  # noqa: E501
            )  # fmt: skip
            total = start + n
            hist_slots = torch.tensor(
                h.token_slots(0, total, bs), dtype=torch.int64, device=q4.device
            )
            lat_h, k8_h, ksc_h = cache.read_dsa_tokens(li, hist_slots)
            k8_h = k8_h.view(torch.float8_e4m3fn).reshape(total, D.idx_dim)
            ksc_h = ksc_h.reshape(total).contiguous()
            ks = torch.zeros(n, dtype=torch.int32, device=q4.device)
            ke = torch.arange(start + 1, total + 1, dtype=torch.int32, device=q4.device)
            logits = ops.dsa_logits(q8[sl], w_eff[sl], k8_h, ksc_h, ks, ke)
            idx = ops.dsa_topk(logits, ks, ke)
            self._rec(store, _sub(seg, off, n), li, "indexer_topk", "dsa_topk", idx, "topk")
            kvb_h = ops.linear(lat_h[:, : D.kv_lora].contiguous(), lw["self_attn.kv_b_proj.weight"])
            self._rec(
                store, _sub(seg, off, n), li, "attention", "kv_b_proj", kvb_h[start:], "linear"
            )
            K_, V_ = self._expand_kv(kvb_h, lat_h[:, D.kv_lora :], total)
            outs.append(ops.dsa_attend(q4[sl], K_, V_, idx, D.q_head**-0.5, None))
            off += n
        return torch.cat(outs, dim=0)

    # ----------------------------------------------------------------------------- MLPs
    def _mlp(self, x, gate_w, up_w, down_w):
        ops = self.ops
        g = ops.linear(x, gate_w)
        u = ops.linear(x, up_w)
        act = ops.situ(torch.cat([g, u], dim=-1))
        return g, u, act, ops.linear(act, down_w)

    def _dense_mlp(self, li, lw, x, seg, store):
        g, u, act, out = self._mlp(
            x, lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"]
        )
        self._rec(store, seg, li, "dense_mlp", "gate_proj", g, "linear")
        self._rec(store, seg, li, "dense_mlp", "up_proj", u, "linear")
        self._rec(store, seg, li, "dense_mlp", "situ", act, "situ")
        self._rec(store, seg, li, "dense_mlp", "down_proj", out, "linear")
        return out

    def _moe(self, li, lw, x, seg, store):
        ops, D = self.ops, DIMS
        rec = lambda g, n, t, op: self._rec(store, seg, li, g, n, t, op)  # noqa: E731
        T = x.shape[0]
        bias = lw["block_sparse_moe.gate.e_score_correction_bias"]
        w, ids, logits = ops.router(x, lw["gate_f32"], bias, lw.expert_mask)
        rec("router", "gate_logits", logits, "router")
        rec("router", "moe_ids", ids, "router")
        rec("router", "moe_weights", w, "router")
        y_lat = ops.linear(x, lw["block_sparse_moe.routed_expert_down_proj.weight"])
        rec("moe_mlp", "down_latent", y_lat, "linear")
        out = torch.zeros(T, D.top_k, D.routed_hidden, dtype=torch.bfloat16, device=x.device)
        # Dispatch plan on the host: ONE device->host copy of the routed ids instead of one
        # nonzero() sync per expert. Same (token, slot) lists in the same row-major order.
        ids_h = ids.cpu()
        plan = []
        for e in lw.expert_ids:  # ascending expert id: dispatch order is fixed
            tok_h, slot_h = (ids_h == e).nonzero(as_tuple=True)
            if tok_h.numel():
                plan.append((e, tok_h, slot_h))
        if plan:
            flat = torch.cat([torch.stack([t, s]) for _, t, s in plan], dim=1).to(x.device)
        off = 0
        for e, tok_h, _ in plan:
            n = tok_h.numel()
            tok, slot = flat[0, off : off + n], flat[1, off : off + n]
            off += n
            ew = lw.expert(e)  # jit mode: dequantised now, freed after this expert
            _, _, _, o = self._mlp(y_lat[tok], ew["w1"], ew["w3"], ew["w2"])
            out.index_put_((tok, slot), o)  # in place: no [T, 16, C] copy per expert
        rec("moe_mlp", "expert_out", out, "linear")
        comb = ops.combine(out, w, ids)
        rec("moe_mlp", "moe_combine", comb, "combine")
        rn = ops.rmsnorm(comb, lw["block_sparse_moe.routed_expert_norm.weight"], D.eps)
        rec("moe_mlp", "routed_norm", rn, "rmsnorm")
        up = ops.linear(rn, lw["block_sparse_moe.routed_expert_up_proj.weight"])
        rec("moe_mlp", "routed_up", up, "linear")
        pre = "block_sparse_moe.shared_experts."
        _, _, _, sh = self._mlp(
            x,
            lw[pre + "gate_proj.weight"],
            lw[pre + "up_proj.weight"],
            lw[pre + "down_proj.weight"],
        )
        rec("moe_mlp", "shared_out", sh, "linear")
        res = up + sh
        rec("moe_mlp", "moe_out", res, "torch")
        return res

    # ----------------------------------------------------------------------------- head
    def _head(self, prefix, hist, targets, seg, store, grad=False):
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        ops = self.ops
        mix = ops.attn_res(prefix, ops.gather(hist), self.w.out_res_norm, self.w.out_res_proj)
        self._rec(store, seg, -1, "attnres", "output_mix", mix, "attn_res")
        fin = ops.rmsnorm(mix, self.w.final_norm, DIMS.eps)
        self._rec(store, seg, -1, "norm", "final_norm", fin, "rmsnorm")
        if grad:
            logp = _DetLogp.apply(fin, self.w.lm_head, targets)
        else:
            logp, _ = sm90_deterministic_linear_logp(fin, self.w.lm_head, targets)
        self._rec(store, seg, -1, "lm_head_logp", "logp", logp, "lmhead")
        return logp, fin

    def _forward(self, ids, targets, seg, rt, store, grad=False):
        emb = self.w.embed(ids)
        self._rec(store, seg, -1, "embedding", "embed", emb, "torch")
        prefix, hist = emb, None
        for li in range(self.num_layers):
            prefix, hist = self.run_layer(li, prefix, hist, seg, rt, store, grad)
        return self._head(prefix, hist, targets, seg, store, grad)

    # ----------------------------------------------------------------------------- train mode
    def run_train(
        self,
        fx: Fixture,
        *,
        order: Optional[Sequence[int]] = None,
        stop_at: Optional[tuple] = None,
        record: bool = True,
    ) -> RunResult:
        """Packed varlen prefill of the requests in ``order`` (default: all, canonical order)."""
        order = list(range(fx.n)) if order is None else list(order)
        ids = torch.cat([fx.inputs[r] for r in order])
        tgt = torch.cat([fx.targets[r] for r in order])
        pos = torch.cat([torch.arange(fx.cu[r], fx.cu[r + 1], device=ids.device) for r in order])
        seg = Seg([fx.lengths[r] for r in order], pos, [0] * len(order), order)
        store = (
            BoundaryStore(fx.total, str(ids.device), "train", offload=self.offload)
            if record
            else None
        )
        self._stop = stop_at
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            with torch.no_grad():
                logp, _ = self._forward(ids, tgt, seg, None, store)
        except StopForward as s:
            return RunResult(store, torch.zeros(0), extra={"stopped": s.value})
        finally:
            self._stop = None
        torch.cuda.synchronize()
        out = torch.zeros(fx.total, dtype=torch.float32, device=ids.device)
        out[pos] = logp
        return RunResult(store, out, time.time() - t0, int(ids.numel()))

    # ----------------------------------------------------------------------------- rollout mode
    def _new_rollout(self, fx: Fixture, reqs: Sequence[int], seed: int) -> Rollout:
        D = DIMS
        dev = self.w.device
        pages_needed = sum(-(-fx.lengths[r] // 64) for r in reqs)
        max_pages = pages_needed + 8
        nslots = max(8, len(reqs) + 2)
        cfg = K31HybridCacheConfig(
            layer_schedule=self.schedule,
            kda_num_heads=D.heads,
            kda_head_dim_k=D.head_dim,
            kda_head_dim_v=D.head_dim,
            kda_conv_width=D.conv_width,
            max_kda_slots=nslots,
            dsa_latent_dim=D.latent,
            dsa_index_heads=1,
            dsa_index_head_dim=D.idx_dim,
            block_size=64,
            max_dsa_pages=max_pages,
        )
        cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=True)
        gen = torch.Generator().manual_seed(seed)
        pages = torch.randperm(max_pages, generator=gen).tolist()
        slot_perm = torch.randperm(nslots, generator=gen).tolist()
        handles, kda_slots = {}, {}
        for i, r in enumerate(reqs):
            need = -(-fx.lengths[r] // 64)
            h = cache.allocate_sequence(
                initial_tokens=fx.lengths[r],
                explicit_kda_slot=slot_perm[i],
                explicit_pages=[pages.pop() for _ in range(need)],
            )
            handles[r], kda_slots[r] = h, h.kda_slot
        conv = {}
        for li, lw in enumerate(self.w.layers):
            if lw.kind == "kda":
                conv[li] = {
                    s: torch.zeros(
                        nslots, D.heads * D.head_dim, D.conv_width - 1, dtype=torch.bfloat16,
                        device=dev,
                    )
                    for s in "qkv"
                }  # fmt: skip
        return Rollout(cache, handles, conv, kda_slots)

    def run_rollout(
        self,
        fx: Fixture,
        *,
        requests: Optional[Sequence[int]] = None,
        chunk: int = 512,
        decode_tokens: int = 16,
        seed: int = 3,
        record: bool = True,
    ) -> RunResult:
        """Per-request chunked prefill, then token-by-token decode batched across requests.

        Every request replays its fixture tokens (teacher forcing); the last ``decode_tokens`` of
        each request are decoded one token per step, all unfinished requests in the same step.
        """
        reqs = list(range(fx.n)) if requests is None else list(requests)
        dev = self.w.device
        rt = self._new_rollout(fx, reqs, seed)
        store = (
            BoundaryStore(fx.total, str(dev), "rollout", offload=self.offload) if record else None
        )
        logp_all = torch.zeros(fx.total, dtype=torch.float32, device=dev)
        n_pre = {r: max(1, fx.lengths[r] - decode_tokens) for r in reqs}
        torch.cuda.synchronize()
        t0 = time.time()
        calls = {"prefill": 0, "decode": 0}
        t_pre = t_dec = 0.0

        def call(batch):  # batch: list of (req, start, n)
            ids = torch.cat([fx.inputs[r][s : s + n] for r, s, n in batch])
            tgt = torch.cat([fx.targets[r][s : s + n] for r, s, n in batch])
            pos = torch.cat(
                [torch.arange(fx.cu[r] + s, fx.cu[r] + s + n, device=dev) for r, s, n in batch]
            )
            seg = Seg(
                [n for _, _, n in batch], pos, [s for _, s, _ in batch], [r for r, _, _ in batch]
            )
            with torch.no_grad():
                logp, _ = self._forward(ids, tgt, seg, rt, store)
            logp_all[pos] = logp

        for r in reqs:
            s = 0
            while s < n_pre[r]:
                n = min(chunk, n_pre[r] - s)
                ta = time.time()
                call([(r, s, n)])
                torch.cuda.synchronize()
                t_pre += time.time() - ta
                calls["prefill"] += 1
                s += n
        max_dec = max(fx.lengths[r] - n_pre[r] for r in reqs)
        for j in range(max_dec):
            batch = [(r, n_pre[r] + j, 1) for r in reqs if n_pre[r] + j < fx.lengths[r]]
            ta = time.time()
            call(batch)
            torch.cuda.synchronize()
            t_dec += time.time() - ta
            calls["decode"] += 1
        torch.cuda.synchronize()
        toks = sum(fx.lengths[r] for r in reqs)
        dec_toks = sum(fx.lengths[r] - n_pre[r] for r in reqs)
        return RunResult(
            store,
            logp_all,
            time.time() - t0,
            toks,
            {
                "prefill_seconds": t_pre,
                "decode_seconds": t_dec,
                "prefill_tokens": toks - dec_toks,
                "decode_tokens": dec_toks,
                "calls": calls,
            },
        )

    # ----------------------------------------------------------------------------- backward
    def run_train_backward(self, fx: Fixture, *, order: Optional[Sequence[int]] = None):
        """Packed prefill with autograd; backward of ``sum(selected-token logp)``.

        Returns ``(RunResult, grads)``: ``grads`` is a :class:`BoundaryStore` holding the gradient
        w.r.t. the input hidden state of every layer (``prefix`` entering the layer), the final
        hidden state and the embedding output, token-indexed like the forward store.
        """
        order = list(range(fx.n)) if order is None else list(order)
        ids = torch.cat([fx.inputs[r] for r in order])
        tgt = torch.cat([fx.targets[r] for r in order])
        pos = torch.cat([torch.arange(fx.cu[r], fx.cu[r + 1], device=ids.device) for r in order])
        seg = Seg([fx.lengths[r] for r in order], pos, [0] * len(order), order)
        store = BoundaryStore(fx.total, str(ids.device), "train", offload=self.offload)
        keep: dict = {}
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.enable_grad():
            emb = self.w.embed(ids).detach().requires_grad_(True)
            self._rec(store, seg, -1, "embedding", "embed", emb, "torch")
            prefix, hist = emb, None
            for li in range(self.num_layers):
                keep[li] = prefix
                prefix, hist = self.run_layer(li, prefix, hist, seg, None, store, grad=True)
                prefix.retain_grad()
            keep["final_prefix"] = prefix
            logp, fin = self._head(prefix, hist, tgt, seg, store, grad=True)
            fin.retain_grad()
            loss = logp.sum()
            loss.backward()
        torch.cuda.synchronize()
        secs = time.time() - t0
        grads = BoundaryStore(fx.total, str(ids.device), "train_grad", offload=self.offload)
        meta = BoundaryMeta("autograd.strict_chain", "k31-chain-backward-v1")
        grads.put(-1, "grad", "d_embed", emb.grad, pos, meta)
        for li in range(self.num_layers):
            t = keep[li]
            if t.grad is not None:
                grads.put(li, "grad", "d_layer_input", t.grad, pos, meta)
        grads.put(-1, "grad", "d_final_hidden", fin.grad, pos, meta)
        out = torch.zeros(fx.total, dtype=torch.float32, device=ids.device)
        out[pos] = logp.detach()
        return RunResult(store, out, secs, int(ids.numel())), grads


def _sub(seg: Seg, off: int, n: int) -> Seg:
    return Seg([n], seg.pos[off : off + n], [0], [0])


# --------------------------------------------------------------------------- LM-head backward


class _DetLogp(torch.autograd.Function):
    """Selected-token logp: strict fused forward, row-invariant det-GEMM dX backward.

    The stock autograd backward of ``sm90_deterministic_linear_logp`` recomputes logits with plain
    FP32 ``F.linear`` (cuBLAS SGEMM, batch-shape dependent). Here logits are recomputed with the
    no-split-K BF16 GEMM accumulating in FP32 and ``dX = dlogits @ W`` goes through
    ``det_gemm_linear_input_gradient`` (BF16 ``dlogits``); both are M-invariant.
    """

    CHUNK = 256

    @staticmethod
    def forward(ctx, hidden, weight, target):
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        with torch.no_grad():
            logp, lse = sm90_deterministic_linear_logp(hidden.detach(), weight, target)
        ctx.save_for_backward(hidden, weight, target, lse)
        return logp

    @staticmethod
    def backward(ctx, g):
        from rl_engine.backends.cuda.gemm.det_gemm import _configure_cublaslt_nosplitk
        from rl_engine.ops.gemm.det_gemm import det_gemm_linear_input_gradient

        hidden, weight, target, lse = ctx.saved_tensors
        dx = torch.empty_like(hidden)
        for i in range(0, hidden.shape[0], _DetLogp.CHUNK):
            h = hidden[i : i + _DetLogp.CHUNK].contiguous()
            _configure_cublaslt_nosplitk(h)
            logits = torch.mm(h, weight.t(), out_dtype=torch.float32)
            p = torch.exp(logits - lse[i : i + _DetLogp.CHUNK, None])
            gi = g[i : i + _DetLogp.CHUNK].float()
            dl = p * (-gi)[:, None]
            rows = torch.arange(h.shape[0], device=h.device)
            dl[rows, target[i : i + _DetLogp.CHUNK]] += gi
            dx[i : i + _DetLogp.CHUNK] = det_gemm_linear_input_gradient(
                dl.to(weight.dtype).contiguous(), weight
            )
        return dx, None, None


__all__ = [
    "ABLATIONS",
    "DriftReport",
    "Fixture",
    "HFOps",
    "K31Chain",
    "RunResult",
    "StopForward",
    "StrictOps",
    "build_fixture",
    "compare_stores",
    "emit_trace",
]
