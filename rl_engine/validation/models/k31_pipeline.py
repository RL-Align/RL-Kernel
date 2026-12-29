# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 pipeline parallelism over the 13-layer AttnRes fixture (RFC #924 item 33).

``k31-pipeline-v1``: the stage map of :mod:`rl_engine.models.kimi_k31.pipeline_map`, a reduced
K3.1 decoder built from the strict single-GPU kernels on this branch, and the transport of
``torch.distributed.pipelining`` (GPipe / 1F1B), as the H3 pipeline (RFC #420, #874/#875) uses it.

The decoder layer follows NeMo AutoModel's ``_forward_attn_residual`` with the strict AttnRes mix
(#935, ``attn-res-cuda-v1``)::

    prefix = h
    if k > 0:            h = mix(prefix, blocks, self_attention_res_{norm,proj})
    if layer % 12 == 0:  blocks = cat(blocks, prefix); prefix = None
    a = attention(rmsnorm(h, input_layernorm));  prefix = a if prefix is None else prefix + a
    m = mix(prefix, blocks, mlp_res_{norm,proj})
    h = prefix + mlp(rmsnorm(m, post_attention_layernorm))
    ...
    logp = log_softmax(lm_head(rmsnorm(mix(h, blocks, output_attn_res_*), norm)))[target]

* KDA layers: q/k/v/b/f projections with the K3.1 head geometry (96 x 128) and the strict KDA
  recurrence (#930, ``kda-recurrent-cuda-v1``) over the packed ``cu_seqlens``; ``o_proj``.
* Gated-DSA layers: a **stand-in** body (``q_a_proj`` -> SiLU -> ``o_proj``) until the DSA
  forward (item 17) and the layer chain (items 27/28) exist; the stage boundary does not depend
  on what a layer computes, only on what it hands on.
* MLP: layer 0 dense (33792) and the two shared experts (2 x 3072) of the MoE layers with the
  strict SiTU-GLU (#931, ``situ-glu-cuda-v1``); the routed MXFP4 experts (items 20-22) are a
  **pending** part of the MoE layers.
* Unmerged BF16 LoRA (#968, ``k31-lora-v1``, CUDA only, no fallback) on q/k/v/o (KDA),
  q_a/o (DSA stand-in), gate/up/down (dense) and shared gate_up/down; base weights frozen.
* Weights: the deterministic GPU fixture synthesis of #970 (``k31_fixture_synth_bf16``), seeded
  by the parameter name, so each stage materializes only the parameters it owns.

What crosses a boundary (``hidden [T, H]`` and ``block_residual [T, k, H]``, both in the
activation dtype) and why a cut inside an AttnRes block is exact is in ``pipeline_map``. Backward,
the gradient of ``block_residual`` is a *partial* sum: every later stage's mixes contribute to the
same block-start tensor. The stage outputs leave through identity nodes created last, so autograd
runs them first and the received partial sum heads the stage's own accumulation in the unsplit
order (the H3 ``temb`` rule).

Every handoff is digested at both ends with the per-row 64-bit checksum kernel of #970
(``k31_fixture_checksum_u64``) and compared by the world after the run (``HandoffError``). Wire
dtypes and entry counts are agreed before the first send (``WireSpecError``): a receive buffer of
the wrong size would make NCCL wait for bytes that never come.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.models.kimi_k31.lora import K31LayerLoraBundle, K31LoraAdapter
from rl_engine.models.kimi_k31.pipeline_map import K31Stage, K31StageMap
from rl_engine.validation.k31_capacity_fixture.capacity import KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED

CONTRACT = "k31-pipeline-v1"
SCHEDULES = ("serial", "gpipe", "1f1b")
CONTROLS = ("wire_hidden", "stage_hidden", "wire_grad", "stage_grad", "wire_dtype", "drop_state")
WIRE = ("hidden", "block_residual")
# 1-based Gated-DSA layers of the pinned config (``linear_attn_config.full_attn_layers``).
DSA_LAYERS_1BASED: tuple[int, ...] = KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED
_PREFIX = "language_model.model."

# See ``rl_engine.validation.models.h3_pipeline`` (#874): NCCL's lazy point-to-point connect with
# PXN deadlocks the first reverse send of a cross-node column of more than two ranks; connecting
# every pair at communicator creation avoids it and changes no byte.
NCCL_ENV = {"NCCL_RUNTIME_CONNECT": "0"}


def set_nccl_env(pp: int) -> dict[str, str | None]:
    """Call before ``init_process_group``: for ``pp > 1`` set ``NCCL_ENV`` where unset."""
    if pp > 1:
        for key, value in NCCL_ENV.items():
            os.environ.setdefault(key, value)
    return {key: os.environ.get(key) for key in NCCL_ENV}


class HandoffError(RuntimeError):
    """A boundary tensor's checksums differ between its two ends."""


class WireSpecError(ValueError):
    """Two stages disagree on what crosses a boundary (dtype, entry count or shape)."""


class AttnResStateError(ValueError):
    """A stage received an AttnRes block state that the schedule does not allow."""


# --- digests ---------------------------------------------------------------------------------


def row_checksums(t: torch.Tensor) -> torch.Tensor:
    """Per-row 64-bit checksums of ``t`` viewed as ``[rows, -1]`` (#970 kernel on CUDA)."""
    t = t.detach()
    flat = t.reshape(t.shape[0], -1) if t.dim() > 1 else t.reshape(-1, 1)
    flat = flat.contiguous()
    if flat.is_cuda:
        from rl_engine.validation.k31_capacity_fixture.fixtures import fixture_checksum_u64

        return fixture_checksum_u64(flat, seed=0)
    # CPU (tests only): one SHA-256 per row, folded to 64 bits
    raw = flat.view(torch.uint8).numpy()
    vals = [int.from_bytes(hashlib.sha256(r.tobytes()).digest()[:8], "little", signed=True)
            for r in raw]  # fmt: skip
    return torch.tensor(vals, dtype=torch.int64)


def fold(checksums: torch.Tensor, meta: str = "") -> str:
    """One hex digest of a row-checksum vector (and a dtype/shape tag)."""
    h = hashlib.sha256(meta.encode())
    h.update(checksums.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:32]


def digest(t: torch.Tensor) -> str:
    return fold(row_checksums(t), f"{t.dtype}:{tuple(t.shape)}")


# --- the fixture -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FixtureDims:
    """Geometry of the fixture decoder. ``k31()`` keeps the Kimi-K3.1-Pro shapes."""

    hidden: int = 7168
    vocab: int = 163840
    kda_heads: int = 96
    head_dim: int = 128
    dense_inter: int = 33792
    shared_inter: int = 6144  # 2 shared experts x moe_intermediate_size 3072
    q_lora_rank: int = 1536
    lora_rank: int = 8
    lora_alpha: float = 16.0
    eps: float = 1e-5
    block_size: int = 12
    first_k_dense: int = 1
    situ_beta: float = 4.0
    situ_linear_beta: float = 25.0
    kda_lower_bound: float = -5.0

    @classmethod
    def k31(cls) -> FixtureDims:
        return cls()

    @classmethod
    def tiny(cls) -> FixtureDims:
        """Small shapes for single-GPU tests (same code path, same contracts)."""
        return cls(
            hidden=512,
            vocab=2048,
            kda_heads=2,
            head_dim=128,
            dense_inter=1024,
            shared_inter=512,
            q_lora_rank=256,
            lora_rank=4,
        )

    @property
    def kda_dim(self) -> int:
        return self.kda_heads * self.head_dim

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def block_residual_needs_grad(entries: int, embedding_trainable: bool = False) -> bool:
    """Whether ``block_residual [T, k, H]`` carries a gradient back over a boundary.

    Block start 0 is the embedding output: with the embedding frozen (LoRA RL) it has no
    gradient, so a boundary inside block 0 (``k == 1``) hands back the ``hidden`` gradient only.
    Block starts ``1..`` depend on earlier layers' adapters.
    """
    return entries >= 2 or embedding_trainable


def layer_kind(index: int) -> str:
    """``"kda"`` or ``"dsa"`` for 0-based layer ``index`` (pinned K3.1 schedule)."""
    return "dsa" if (index + 1) in DSA_LAYERS_1BASED else "kda"


def lora_targets(index: int, dims: FixtureDims) -> dict[str, dict[str, tuple[int, int]]]:
    """LoRA targets of layer ``index``: ``group -> target -> (in, out)`` (bundle groups)."""
    H = dims.hidden
    if layer_kind(index) == "kda":
        attn = {t: (H, dims.kda_dim) for t in ("q_proj", "k_proj", "v_proj")}
        attn["o_proj"] = (dims.kda_dim, H)
    else:
        attn = {"q_a_proj": (H, dims.q_lora_rank), "o_proj": (dims.q_lora_rank, H)}
    out: dict[str, dict[str, tuple[int, int]]] = {"attention": attn}
    if index < dims.first_k_dense:
        inter = dims.dense_inter
        out["dense_mlp"] = {"gate_proj": (H, inter), "up_proj": (H, inter), "down_proj": (inter, H)}
    else:
        inter = dims.shared_inter
        out["shared_experts"] = {
            "shared_gate_up_proj": (H, 2 * inter),
            "shared_down_proj": (inter, H),
        }
    return out


_SYNC_GROUP = {
    "attention": "attn",
    "dense_mlp": "dense_mlp",
    "shared_experts": "shared_mlp",
}


def expected_lora_keys(num_layers: int, dims: FixtureDims) -> list[str]:
    """Every LoRA sync key of the whole fixture (``export_sync_tensors`` names)."""
    keys = []
    for i in range(num_layers):
        for group, targets in lora_targets(i, dims).items():
            for t in targets:
                for ab in ("lora_A", "lora_B"):
                    keys.append(f"layers.{i}.{_SYNC_GROUP[group]}.{t}.{ab}")
    return sorted(keys)


def name_seed(base_seed: int, name: str) -> int:
    """The per-tensor seed of #970's fixture builder (``fixtures._name_seed``)."""
    raw = hashlib.sha256(f"{base_seed}:{name}".encode("ascii")).digest()
    return int.from_bytes(raw[:8], "little", signed=True)


def _synth(rows: int, cols: int, seed: int, scale: float, device) -> torch.Tensor:
    from rl_engine.validation.k31_capacity_fixture import fixtures as fx

    if torch.device(device).type == "cuda":
        with torch.cuda.device(torch.device(device)):
            return fx.synth_bf16(rows, cols, seed, scale=scale)
    return fx.golden_synth_bf16(rows, cols, seed, scale=scale)


@dataclass
class Request:
    """One packed pass: token ids, targets, per-token weights and sequence boundaries."""

    input_ids: torch.Tensor  # [T] int64
    targets: torch.Tensor  # [T] int64
    weights: torch.Tensor  # [T] FP32 (the advantage-like loss weights)
    cu_seqlens: torch.Tensor  # [N + 1] int32
    seqlens: tuple[int, ...]

    @property
    def tokens(self) -> int:
        return int(self.input_ids.shape[0])

    def digest(self) -> str:
        h = hashlib.sha256(repr(self.seqlens).encode())
        for t in (self.input_ids, self.targets, self.weights, self.cu_seqlens):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:32]


def make_requests(
    seqlens: Sequence[Sequence[int]], vocab: int, device, seed: int = 924033
) -> list[Request]:
    """Deterministic passes; every rank builds the same ones (checked by digest)."""
    out = []
    for n, lens in enumerate(seqlens):
        g = torch.Generator(device="cpu").manual_seed(seed + n)
        T = int(sum(lens))
        ids = torch.randint(0, vocab, (T + 1,), generator=g, dtype=torch.int64)
        weights = torch.randn(T, generator=g, dtype=torch.float32)
        cu = [0]
        for s in lens:
            cu.append(cu[-1] + int(s))
        out.append(
            Request(
                input_ids=ids[:-1].to(device),
                targets=ids[1:].to(device),
                weights=weights.to(device),
                cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
                seqlens=tuple(int(s) for s in lens),
            )
        )
    return out


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


class K31PipelineFixture:
    """The fixture decoder layers ``stage.lo .. stage.hi - 1`` (plus embed / head if owned)."""

    def __init__(
        self,
        dims: FixtureDims,
        stage: K31Stage,
        *,
        device,
        base_seed: int = 20261207,
        act_dtype: torch.dtype = torch.bfloat16,
        lora_seed: int = 33,
    ):
        self.dims, self.stage, self.device = dims, stage, torch.device(device)
        self.act_dtype = act_dtype
        self.base_seed = base_seed
        self.attn_res = AttnResContract(
            hidden=dims.hidden, eps=dims.eps, block_size=dims.block_size
        )
        self.weights: dict[str, torch.Tensor] = {}
        self.lora: dict[int, K31LayerLoraBundle] = {}
        self._kda_contract = None
        H = dims.hidden
        if stage.first:
            self._w("embed_tokens.weight", dims.vocab, H, 1.0)
        for i in stage.layers:
            p = f"layers.{i}."
            for name in ("input_layernorm", "post_attention_layernorm"):
                self._norm(p + name + ".weight")
            for name in ("self_attention_res", "mlp_res"):
                self._norm(p + name + "_norm.weight", fp32=True)
                self._w(p + name + "_proj.weight", 1, H, fp32=True)
            if layer_kind(i) == "kda":
                D, HV = dims.kda_dim, dims.kda_heads
                for name in ("q_proj", "k_proj", "v_proj"):
                    self._w(p + f"self_attn.{name}.weight", D, H)
                self._w(p + "self_attn.b_proj.weight", HV, H)
                self._w(p + "self_attn.f_a_proj.weight", dims.head_dim, H)
                self._w(p + "self_attn.f_b_proj.weight", D, dims.head_dim)
                self._w(p + "self_attn.o_proj.weight", H, D)
                self._w(p + "self_attn.A_log", 1, HV, 1.0, fp32=True)
                self._w(p + "self_attn.dt_bias", 1, D, 1.0, fp32=True)
            else:
                self._w(p + "self_attn.q_a_proj.weight", dims.q_lora_rank, H)
                self._w(p + "self_attn.o_proj.weight", H, dims.q_lora_rank)
            if i < dims.first_k_dense:
                inter = dims.dense_inter
                self._w(p + "mlp.gate_proj.weight", inter, H)
                self._w(p + "mlp.up_proj.weight", inter, H)
                self._w(p + "mlp.down_proj.weight", H, inter)
            else:
                inter, q = dims.shared_inter, p + "block_sparse_moe.shared_experts."
                self._w(q + "gate_proj.weight", inter, H)
                self._w(q + "up_proj.weight", inter, H)
                self._w(q + "down_proj.weight", H, inter)
            self.lora[i] = self._make_lora(i, lora_seed)
        if stage.last:
            self._norm("norm.weight")
            self._norm("output_attn_res_norm.weight", fp32=True)
            self._w("output_attn_res_proj.weight", 1, H, fp32=True)
            self.weights["language_model.lm_head.weight"] = _synth(
                dims.vocab, H, name_seed(base_seed, "lm_head.weight"), math.sqrt(3 / H),
                self.device,
            )  # fmt: skip

    # --- parameters -------------------------------------------------------------------------

    def _w(self, name: str, rows: int, cols: int, scale: float | None = None, fp32=False):
        if scale is None:
            scale = math.sqrt(3.0 / cols)
        t = _synth(rows, cols, name_seed(self.base_seed, name), scale, self.device)
        if rows == 1:
            t = t.reshape(cols)
        if fp32:
            t = t.float()
        self.weights[_PREFIX + name] = t

    def _norm(self, name: str, fp32: bool = False):
        H = self.dims.hidden
        t = 1.0 + _synth(1, H, name_seed(self.base_seed, name), 0.2, self.device).float()
        t = t.reshape(H)
        self.weights[_PREFIX + name] = t if fp32 else t.to(torch.bfloat16)

    def w(self, name: str) -> torch.Tensor:
        return self.weights[_PREFIX + name]

    def _make_lora(self, i: int, seed: int) -> K31LayerLoraBundle:
        dims = self.dims
        groups: dict[str, dict[str, K31LoraAdapter]] = {}
        for group, targets in lora_targets(i, dims).items():
            groups[group] = {
                t: K31LoraAdapter.init(
                    fin,
                    fout,
                    dims.lora_rank,
                    dims.lora_alpha,
                    target_name=t,
                    device=self.device,
                    seed=abs(name_seed(seed, f"layers.{i}.{group}.{t}")) % (2**62),
                    requires_grad=True,
                )
                for t, (fin, fout) in targets.items()
            }
        return K31LayerLoraBundle(
            layer_idx=i,
            layer_kind=layer_kind(i),
            is_dense_layer=i < dims.first_k_dense,
            attention=groups.get("attention", {}),
            dense_mlp=groups.get("dense_mlp", {}),
            shared_experts=groups.get("shared_experts", {}),
        )

    def lora_named_parameters(self) -> list[tuple[str, torch.Tensor]]:
        """``(sync key, tensor)`` of every LoRA leaf this stage owns, in key order."""
        out = []
        for i, bundle in self.lora.items():
            for group, attr in _SYNC_GROUP.items():
                for t, ad in getattr(bundle, group).items():
                    out.append((f"layers.{i}.{attr}.{t}.lora_A", ad.a))
                    out.append((f"layers.{i}.{attr}.{t}.lora_B", ad.b))
        return sorted(out, key=lambda kv: kv[0])

    def export_sync(self) -> dict[str, torch.Tensor]:
        """Adapter-only sync tensors of every owned layer (never base weights)."""
        out: dict[str, torch.Tensor] = {}
        for bundle in self.lora.values():
            out.update(bundle.export_sync_tensors())
        return out

    def reimport_sync(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Rollout-side reconstruction of every owned layer from ``tensors``, re-exported."""
        out: dict[str, torch.Tensor] = {}
        for i, bundle in self.lora.items():
            mine = {k: v for k, v in tensors.items() if k.startswith(f"layers.{i}.")}
            rebuilt = K31LayerLoraBundle.from_sync_tensors(
                layer_idx=i,
                layer_kind=bundle.layer_kind,
                is_dense_layer=bundle.is_dense_layer,
                tensors=mine,
                alpha=self.dims.lora_alpha,
            )
            out.update(rebuilt.export_sync_tensors())
        return out

    # --- compute ----------------------------------------------------------------------------

    def _lora(self, i: int, group: str, target: str, y: torch.Tensor, x: torch.Tensor):
        ad = getattr(self.lora[i], group)[target]
        return ad.apply(y, x, allow_fallback=False)

    def _linear_lora(self, i, group, target, x, weight_name):
        return self._lora(i, group, target, F.linear(x, self.w(weight_name)), x)

    def _mix(self, prefix, blocks, norm_name, proj_name):
        from rl_engine.ops.norm.attn_res import attn_res_mix

        return attn_res_mix(
            prefix.contiguous(),
            blocks.contiguous(),
            self.w(norm_name),
            self.w(proj_name),
            contract=self.attn_res,
        )

    def _kda(self):
        if self._kda_contract is None:
            from rl_engine.contracts.operators.kda import KDAContract

            d = self.dims
            self._kda_contract = KDAContract(
                num_heads=d.kda_heads,
                num_v_heads=d.kda_heads,
                head_k_dim=d.head_dim,
                head_v_dim=d.head_dim,
                lower_bound=d.kda_lower_bound,
            )
        return self._kda_contract

    def attention(self, i: int, x: torch.Tensor, req: Request) -> torch.Tensor:
        p = f"layers.{i}.self_attn."
        T, d = x.shape[0], self.dims
        if layer_kind(i) == "dsa":  # stand-in body (item 17 / 27 pending)
            qa = self._linear_lora(i, "attention", "q_a_proj", x, p + "q_a_proj.weight")
            return self._linear_lora(i, "attention", "o_proj", F.silu(qa), p + "o_proj.weight")
        from rl_engine.ops.linear_attn.kda import kda_recurrent

        HV, K = d.kda_heads, d.head_dim
        q = self._linear_lora(i, "attention", "q_proj", x, p + "q_proj.weight").view(T, HV, K)
        k = self._linear_lora(i, "attention", "k_proj", x, p + "k_proj.weight").view(T, HV, K)
        v = self._linear_lora(i, "attention", "v_proj", x, p + "v_proj.weight").view(T, HV, K)
        g = F.linear(F.linear(x, self.w(p + "f_a_proj.weight")), self.w(p + "f_b_proj.weight"))
        beta = F.linear(x, self.w(p + "b_proj.weight"))
        o = kda_recurrent(
            q, k, v, g.view(T, HV, K), beta, self.w(p + "A_log"), self.w(p + "dt_bias"),
            req.cu_seqlens, contract=self._kda(), impl="cuda",
        )  # fmt: skip
        return self._linear_lora(
            i, "attention", "o_proj", o.reshape(T, d.kda_dim), p + "o_proj.weight"
        )

    def mlp(self, i: int, x: torch.Tensor) -> torch.Tensor:
        from rl_engine.ops.activation.situ_glu import situ_glu

        d = self.dims
        beta, lbeta = d.situ_beta, d.situ_linear_beta
        if i < d.first_k_dense:
            p = f"layers.{i}.mlp."
            gate = self._linear_lora(i, "dense_mlp", "gate_proj", x, p + "gate_proj.weight")
            up = self._linear_lora(i, "dense_mlp", "up_proj", x, p + "up_proj.weight")
            act = situ_glu(torch.cat((gate, up), -1), beta=beta, linear_beta=lbeta)
            return self._linear_lora(i, "dense_mlp", "down_proj", act, p + "down_proj.weight")
        p = f"layers.{i}.block_sparse_moe.shared_experts."
        base = torch.cat(
            (
                F.linear(x, self.w(p + "gate_proj.weight")),
                F.linear(x, self.w(p + "up_proj.weight")),
            ),
            -1,
        )
        gu = self._lora(i, "shared_experts", "shared_gate_up_proj", base, x)
        act = situ_glu(gu, beta=beta, linear_beta=lbeta)
        return self._linear_lora(
            i, "shared_experts", "shared_down_proj", act, p + "down_proj.weight"
        )
        # routed MXFP4 experts (items 20-22 / 32) are not part of this fixture yet

    def embed(self, req: Request) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.embedding(req.input_ids, self.w("embed_tokens.weight")).to(self.act_dtype)
        blocks = h.new_zeros(h.shape[0], 0, h.shape[1])
        return h, blocks

    def layer(self, i, h, blocks, req, trace=None) -> tuple[torch.Tensor, torch.Tensor]:
        p, eps = f"layers.{i}.", self.dims.eps
        prefix: torch.Tensor | None = h
        if blocks.shape[1] > 0:
            h = self._mix(h, blocks, p + "self_attention_res_norm.weight",
                          p + "self_attention_res_proj.weight")  # fmt: skip
        if i % self.dims.block_size == 0:
            assert prefix is not None
            blocks = torch.cat((blocks, prefix.unsqueeze(1)), dim=1)
            prefix = None
        a = self.attention(i, _rmsnorm(h, self.w(p + "input_layernorm.weight"), eps), req)
        prefix = a if prefix is None else prefix + a
        m = self._mix(prefix, blocks, p + "mlp_res_norm.weight", p + "mlp_res_proj.weight")
        h = prefix + self.mlp(i, _rmsnorm(m, self.w(p + "post_attention_layernorm.weight"), eps))
        if trace is not None:
            trace.observe(f"layer.{i}", h)
        return h, blocks

    def head(self, h, blocks, req) -> torch.Tensor:
        out = self._mix(h, blocks, "output_attn_res_norm.weight", "output_attn_res_proj.weight")
        n = _rmsnorm(out, self.w("norm.weight"), self.dims.eps)
        logits = F.linear(n, self.weights["language_model.lm_head.weight"]).float()
        return torch.log_softmax(logits, -1).gather(-1, req.targets.unsqueeze(-1)).squeeze(-1)

    def wire_out(self) -> dict[str, Any] | None:
        """What this stage hands on (``None`` on the last stage), from its own state."""
        if self.stage.last:
            return None
        return {
            "layer": self.stage.hi,
            "hidden": str(self.act_dtype),
            "block_residual": str(self.act_dtype),
            "entries": self.stage.entries_out,
            "width": self.dims.hidden,
            "block_residual_grad": block_residual_needs_grad(self.stage.entries_out),
        }

    def wire_in(self) -> dict[str, Any] | None:
        """What this stage expects to receive (``None`` on the first stage)."""
        if self.stage.first:
            return None
        dtype = str(self.w(f"layers.{self.stage.lo}.input_layernorm.weight").dtype)
        return {
            "layer": self.stage.lo,
            "hidden": dtype,
            "block_residual": dtype,
            "entries": self.stage.entries_in,
            "width": self.dims.hidden,
            "block_residual_grad": block_residual_needs_grad(self.stage.entries_in),
        }


# --- traces and controls ---------------------------------------------------------------------


@dataclass
class Trace:
    """Per-row checksums of every layer output (and its gradient) by ``(pass, node)``."""

    rows: dict[tuple[int, str], torch.Tensor] = field(default_factory=dict)
    current: int = 0

    def observe(self, node: str, t: torch.Tensor) -> None:
        self.rows[(self.current, node)] = row_checksums(t)
        if t.requires_grad:
            key = (self.current, node + ".grad")

            def hook(g, key=key):
                self.rows[key] = row_checksums(g)

            t.register_hook(hook)

    def to_cpu(self) -> dict[str, torch.Tensor]:
        return {f"{n}|{node}": v.cpu() for (n, node), v in self.rows.items()}


@dataclass(frozen=True)
class Control:
    """A negative control at the boundary into layer ``boundary`` (see ``CONTROLS``)."""

    kind: str
    boundary: int
    row: int = 0

    def __post_init__(self) -> None:
        if self.kind not in CONTROLS:
            raise ValueError(f"unknown control {self.kind!r}")

    def perturb(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` with one BF16 step on row ``row`` (differentiable)."""
        scale = torch.ones_like(t)
        scale[self.row] = 1.0078125
        return t * scale


class _Digests:
    def __init__(self) -> None:
        self.sent: dict[tuple, torch.Tensor] = {}
        self.received: dict[tuple, torch.Tensor] = {}

    def to_lists(self) -> dict[str, dict[str, str]]:
        return {
            side: {f"{k[0]}|{k[1]}|{k[2]}": fold(v) for k, v in getattr(self, side).items()}
            for side in ("sent", "received")
        }


class StageModule(torch.nn.Module):
    """One stage as ``PipelineStage`` drives it: one call per pass, in pass order.

    The first stage's positional input is the pass number (requests are held by every rank);
    the others' are ``(hidden, block_residual)``. Returns the pair, or the selected-token logp
    ``[T]`` (FP32) on the last stage.
    """

    def __init__(self, fixture: K31PipelineFixture, passes: Sequence[Request], trace: Trace,
                 control: Control | None = None):  # fmt: skip
        super().__init__()
        object.__setattr__(self, "fixture", fixture)  # not a submodule: no grad scaling
        self.stage = fixture.stage
        self.passes, self.trace, self.control = passes, trace, control
        self.forward_digests, self.backward_digests = _Digests(), _Digests()
        self.calls = 0

    def _ctl(self, boundary: int, kinds: tuple[str, ...]) -> Control | None:
        c = self.control
        return c if c is not None and c.boundary == boundary and c.kind in kinds else None

    def _enter(self, n: int, hidden: torch.Tensor, blocks: torch.Tensor):
        boundary = self.stage.lo
        if blocks.dim() != 3 or blocks.shape[1] != self.stage.entries_in:
            raise AttnResStateError(
                f"layer {boundary} needs {self.stage.entries_in} AttnRes block entries, "
                f"received {tuple(blocks.shape)}"
            )
        for name, leaf in (("hidden", hidden), ("block_residual", blocks)):
            if leaf.requires_grad:

                def hook(p, name=name):
                    self.backward_digests.sent[(n, boundary, name)] = row_checksums(p.grad)

                leaf.register_post_accumulate_grad_hook(hook)
        bad = self._ctl(boundary, ("wire_hidden",))
        if bad is not None:
            hidden = bad.perturb(hidden)
        self.forward_digests.received[(n, boundary, "hidden")] = row_checksums(hidden)
        self.forward_digests.received[(n, boundary, "block_residual")] = row_checksums(blocks)
        bad = self._ctl(boundary, ("stage_hidden",))
        if bad is not None:
            hidden = bad.perturb(hidden)
        self.trace.observe(f"handoff.{boundary}", hidden)
        return hidden, blocks

    def _leave(self, n: int, hidden: torch.Tensor, blocks: torch.Tensor):
        boundary = self.stage.hi
        bad = self._ctl(boundary, ("wire_grad", "stage_grad"))
        out = []
        for name, t in (("hidden", hidden), ("block_residual", blocks)):
            self.forward_digests.sent[(n, boundary, name)] = row_checksums(t)
            t = t.view_as(t)  # youngest node: its gradient heads the stage's accumulation
            if t.requires_grad:

                def hook(grad, name=name):
                    key = (n, boundary, name)
                    received = self.backward_digests.received
                    if bad is None or name != "hidden":
                        received[key] = row_checksums(grad)
                        return None
                    used = bad.perturb(grad)
                    received[key] = row_checksums(used if bad.kind == "wire_grad" else grad)
                    return used

                t.register_hook(hook)
            out.append(t)
        return out[0], out[1]

    def forward(self, *args):
        n = self.calls
        self.calls += 1
        self.trace.current = n
        req, fx = self.passes[n], self.fixture
        if self.stage.first:
            hidden, blocks = fx.embed(req)
        else:
            hidden, blocks = self._enter(n, *args)
        for i in self.stage.layers:
            hidden, blocks = fx.layer(i, hidden, blocks, req, self.trace)
        if self.stage.last:
            return fx.head(hidden, blocks, req)
        return self._leave(n, hidden, blocks)

    def report(self) -> dict[str, Any]:
        return {
            "stage": self.stage.pp_rank,
            "lo": self.stage.lo,
            "hi": self.stage.hi,
            "forward": self.forward_digests.to_lists(),
            "backward": self.backward_digests.to_lists(),
        }


# --- agreement -------------------------------------------------------------------------------


def wire_problems(specs: Sequence[tuple[dict | None, dict | None]]) -> list[str]:
    """Mismatches between stage ``s``'s ``wire_out`` and stage ``s + 1``'s ``wire_in``."""
    problems = []
    for s in range(len(specs) - 1):
        out, into = specs[s][0], specs[s + 1][1]
        if out is None or into is None:
            problems.append(f"boundary {s}->{s + 1}: a side declares no wire")
            continue
        for key in ("layer", "hidden", "block_residual", "entries", "width", "block_residual_grad"):
            if out[key] != into[key]:
                problems.append(
                    f"boundary {s}->{s + 1} (layer {into['layer']}): {key} sent {out[key]} "
                    f"!= expected {into[key]}"
                )
    return problems


def handoff_problems(reports: Sequence[dict[str, Any]], passes: int, train: bool) -> list[str]:
    """Every boundary's two ends name the same tensors with the same checksums."""
    problems = []
    by_stage = {r["stage"]: r for r in reports}
    for s in range(len(by_stage) - 1):
        src, dst = by_stage[s], by_stage[s + 1]
        directions = [("forward", src, dst)] + ([("backward", dst, src)] if train else [])
        for direction, a, b in directions:
            sent, received = a[direction]["sent"], b[direction]["received"]
            sent = {k: v for k, v in sent.items() if int(k.split("|")[1]) == dst["lo"]}
            received = {k: v for k, v in received.items() if int(k.split("|")[1]) == dst["lo"]}
            for key in sorted(set(sent) ^ set(received)):
                problems.append(f"{direction} {s}<->{s + 1}: {key} has only one end")
            for key in sorted(set(sent) & set(received)):
                if sent[key] != received[key]:
                    problems.append(f"{direction} {s}<->{s + 1}: {key} arrived changed")
            # every pass hands both tensors forward; backward the hidden gradient always returns,
            # the block_residual one only when it requires grad (both ends then agree above)
            names = WIRE if direction == "forward" else ("hidden",)
            need = {f"{n}|{dst['lo']}|{w}" for n in range(passes) for w in names}
            missing = need - set(sent)
            if missing:
                problems.append(f"{direction} {s}<->{s + 1}: not handed over: {sorted(missing)}")
    return problems


# --- running ---------------------------------------------------------------------------------


def _meta(shape, dtype, requires_grad: bool) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta").requires_grad_(requires_grad)


_DTYPES = {str(d): d for d in (torch.bfloat16, torch.float16, torch.float32)}


@dataclass
class RunResult:
    logp: list[torch.Tensor]  # per pass, on the last stage (else empty)
    losses: list[torch.Tensor]
    reports: list[dict[str, Any]]


class Pipeline:
    """The fixture on this rank's stage. ``pp == 1`` runs the same module without a library."""

    def __init__(self, fixture: K31PipelineFixture, stage_map: K31StageMap, *, group=None,
                 control: Control | None = None):  # fmt: skip
        self.fixture, self.map, self.group = fixture, stage_map, group
        self.stage = fixture.stage
        self.control = control
        self.trace = Trace()

    @property
    def distributed(self) -> bool:
        return self.map.pp > 1

    def _gather(self, value: Any) -> list[Any]:
        import torch.distributed as dist

        if not self.distributed:
            return [value]
        out: list[Any] = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(out, value, group=self.group)
        return out

    def agree(self, passes: Sequence[Request]) -> None:
        """Refuse, on every rank alike, different requests or a wire the stages disagree on."""
        wire_out, wire_in = self.fixture.wire_out(), self.fixture.wire_in()
        c = self.control
        if c is not None and wire_out is not None and c.boundary == self.stage.hi:
            if c.kind == "wire_dtype":
                wire_out = dict(wire_out, hidden=str(torch.float32))
            elif c.kind == "drop_state":
                wire_out = dict(wire_out, entries=wire_out["entries"] - 1)
        mine = ([p.digest() for p in passes], (wire_out, wire_in))
        everyone = self._gather(mine)
        for r, (reqs, _) in enumerate(everyone):
            if reqs != everyone[0][0]:
                raise HandoffError(f"rank {r} holds a different request than rank 0")
        problems = wire_problems([w for _, w in everyone])
        if problems:
            raise WireSpecError("; ".join(problems))

    def run(
        self,
        passes: Sequence[Request],
        *,
        train: bool,
        schedule: str = "gpipe",
        loss_scale: float = 1.0,
    ) -> RunResult:
        """Forward every pass (and backward, if ``train``); LoRA grads accumulate in pass order."""
        if schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {schedule!r}")
        self.agree(passes)
        module = StageModule(self.fixture, passes, self.trace, self.control)
        logps: list[torch.Tensor] = []
        losses: list[torch.Tensor] = []

        def loss_of(output: torch.Tensor, number: torch.Tensor) -> torch.Tensor:
            n = int(number.reshape(-1)[0])
            logps.append(output.detach())
            return -(output * passes[n].weights).sum() * loss_scale

        grad = torch.enable_grad() if train else torch.no_grad()
        with grad:
            if not self.distributed:
                for n in range(len(passes)):
                    out = module(torch.tensor([[n]]))
                    if train:
                        loss = loss_of(out, torch.tensor(n))
                        loss.backward()
                        losses.append(loss.detach())
                    else:
                        logps.append(out.detach())
            else:
                self._run_library(module, passes, train, schedule, loss_of, losses, logps)
        report = module.report()
        reports = self._gather(report)
        if self.distributed:
            problems = handoff_problems(reports, len(passes), train)
            if problems:
                raise HandoffError("; ".join(problems[:8]))
        return RunResult(logps, losses, reports)

    def _run_library(self, module, passes, train, schedule, loss_of, losses, logps):
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

        stage, fx = self.stage, self.fixture
        count, T, H = len(passes), passes[0].tokens, fx.dims.hidden
        if any(p.tokens != T for p in passes):
            raise ValueError("every pass of one schedule needs the same token count")
        device = passes[0].input_ids.device
        numbers = torch.arange(count, device=device).view(count, 1)

        def boundary(spec: dict) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                _meta((T, H), _DTYPES[spec["hidden"]], train),
                _meta(
                    (T, spec["entries"], H),
                    _DTYPES[spec["block_residual"]],
                    train and spec["block_residual_grad"],
                ),
            )

        # receive buffers from the stage that owns them (agreed in ``agree``), never a guess
        inputs = (_meta((1, 1), torch.int64, False),) if stage.first else boundary(fx.wire_in())
        outputs = (_meta((T,), torch.float32, train),) if stage.last else boundary(fx.wire_out())
        pipe = PipelineStage(
            module, stage.pp_rank, stage.pp, device,
            input_args=inputs, output_args=outputs, group=self.group,
        )  # fmt: skip
        kind = Schedule1F1B if schedule == "1f1b" and count >= stage.pp else ScheduleGPipe
        sched = kind(pipe, n_microbatches=count, loss_fn=loss_of if train else None,
                     scale_grads=False)  # fmt: skip
        args = (numbers,) if stage.first else ()
        kwargs: dict[str, Any] = {}
        if train and stage.last:
            kwargs.update(target=numbers, losses=losses)
        merged = sched.step(*args, **kwargs, return_outputs=not train)
        if stage.last and not train:
            logps.extend(merged[i * T : (i + 1) * T] for i in range(count))
        losses[:] = [x.detach() for x in losses]


def run_serial(
    fixtures: Sequence[K31PipelineFixture],
    passes: Sequence[Request],
    *,
    train: bool,
    control: Control | None = None,
    loss_scale: float = 1.0,
) -> tuple[list[torch.Tensor], list[dict[str, Any]], list[Trace]]:
    """All stages in one process (one device): the handoff is a detached copy, the backward is
    driven stage by stage. Same ``StageModule`` as the distributed run; used by the GPU tests."""
    traces = [Trace() for _ in fixtures]
    mods = [StageModule(f, passes, t, control) for f, t in zip(fixtures, traces)]
    logps = []
    for n in range(len(passes)):
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            carried: tuple = (torch.tensor([[n]]),)
            ends = []
            for s, mod in enumerate(mods):
                if s > 0:
                    if (
                        control is not None
                        and control.kind == "drop_state"
                        and control.boundary == mod.stage.lo
                    ):
                        carried = (carried[0], carried[1][:, :-1])  # fmt: skip
                    recv = tuple(
                        t.detach().clone().requires_grad_(train and t.requires_grad)
                        for t in carried
                    )
                    ends.append(recv)
                    carried = recv
                out = mod(*carried)
                carried = out if isinstance(out, tuple) else (out,)
                ends.append(carried)
            logp = carried[0]
            logps.append(logp.detach())
            if train:
                loss = -(logp * passes[n].weights).sum() * loss_scale
                loss.backward()
                # ends = [out0, in1, out1, in2, ..., outLast]
                for s in range(len(mods) - 2, -1, -1):
                    outs, ins = ends[2 * s], ends[2 * s + 1]
                    pairs = [(o, i.grad) for o, i in zip(outs, ins) if i.grad is not None]
                    torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
    reports = [m.report() for m in mods]
    return logps, reports, traces


def grad_norm_clip_(named: Sequence[tuple[str, torch.Tensor]], gathered: Callable, max_norm: float):
    """Global LoRA grad-norm clip, identical for every stage split.

    Each stage computes one FP32 sum of squares per parameter; every rank receives all of them
    (``gathered``) and adds them in global key order in Python FP64, so the clip factor has the
    same bits whatever owns which parameter.
    """
    mine = {k: float(p.grad.float().pow(2).sum()) for k, p in named if p.grad is not None}
    allsq: dict[str, float] = {}
    for d in gathered(mine):
        allsq.update(d)
    total = 0.0
    for k in sorted(allsq):
        total += allsq[k]
    norm = math.sqrt(total)
    coef = min(1.0, max_norm / (norm + 1e-6))
    if coef < 1.0:
        for _, p in named:
            if p.grad is not None:
                p.grad.mul_(coef)
    return norm, coef


__all__ = [
    "CONTRACT",
    "CONTROLS",
    "AttnResStateError",
    "Control",
    "FixtureDims",
    "HandoffError",
    "K31PipelineFixture",
    "NCCL_ENV",
    "Pipeline",
    "Request",
    "RunResult",
    "StageModule",
    "Trace",
    "WireSpecError",
    "block_residual_needs_grad",
    "digest",
    "expected_lora_keys",
    "grad_norm_clip_",
    "handoff_problems",
    "layer_kind",
    "lora_targets",
    "make_requests",
    "row_checksums",
    "run_serial",
    "set_nccl_env",
    "wire_problems",
]
