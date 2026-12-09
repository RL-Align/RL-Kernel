# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Released Kimi-K3.1-Pro weights for the item 37 layout chain (RFC #924 item 38).

:class:`CheckpointWeightBank` has the interface of the item 31 synthetic
``WeightBank`` (``full`` / ``rows`` / ``cols`` / ``vector``), so the layout chain
asks for the same slices it asks the synthetic bank for. Each rank reads only its
own slice straight from the safetensors shards (``safe_open(...).get_slice``):
column-parallel rows, row-parallel columns, replicated tensors whole. Nothing is
written to disk; there is no BF16 copy of the checkpoint.

:class:`CheckpointExperts` is the routed-expert compute of one MoE layer for one
EP rank. It keeps the MXFP4 bytes of its experts (``weight_packed`` /
``weight_scale``) and dequantizes them exactly (E2M1 x 2^k is exact in BF16) for at
most ``chunk`` experts at a time, then runs #968's batch-invariant grouped row GEMM
and SiTU-GLU like ``K31ReferenceExperts``. A row's bytes depend only on its own
expert, so chunking does not change any output bit.

Fail-closed: an unknown chain name, a slice whose shape differs from the shape the
chain asked for, an ``A_log`` whose padding is not zero, or a checkpoint whose
revision is not the pinned one raises :class:`CheckpointBankError`.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.validation.distributed.k31_full_model_cells import (
    CHECKPOINT_REVISION,
    PREFIX,
    K31TextConfig,
    read_headers,
)

LM_HEAD = "language_model.lm_head.weight"
EMBED = f"{PREFIX}embed_tokens.weight"
FINAL_NORM = f"{PREFIX}norm.weight"
EXPERT_KERNEL_ID = "rlk_k31_ckpt_mxfp4_dequant_bf16_grouped_situ_v1"


class CheckpointBankError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


# ---------------------------------------------------------------------------
# Chain name -> checkpoint key
# ---------------------------------------------------------------------------

_ATTN = {
    # KDA
    "q_proj": "q_proj.weight",
    "k_proj": "k_proj.weight",
    "v_proj": "v_proj.weight",
    "g_proj": "g_proj.weight",
    "o_proj": "o_proj.weight",
    "f_a_proj": "f_a_proj.weight",
    "f_b_proj": "f_b_proj.weight",
    "b_proj": "b_proj.weight",
    "q_conv1d": "q_conv1d.weight",
    "k_conv1d": "k_conv1d.weight",
    "v_conv1d": "v_conv1d.weight",
    "A_log": "A_log",
    "dt_bias": "dt_bias",
    "o_norm": "o_norm.weight",
    # gated MLA + DSA indexer
    "q_a_proj": "q_a_proj.weight",
    "q_a_norm": "q_a_layernorm.weight",
    "q_b_proj": "q_b_proj.weight",
    "kv_a_proj": "kv_a_proj_with_mqa.weight",
    "kv_a_norm": "kv_a_layernorm.weight",
    "kv_b_proj": "kv_b_proj.weight",
    "indexer.wq_b": "indexer.wq_b.weight",
    "indexer.wk": "indexer.wk.weight",
    "indexer.k_norm": "indexer.k_norm.weight",
    "indexer.k_norm_bias": "indexer.k_norm.bias",
    "indexer.weights_proj": "indexer.weights_proj.weight",
}
_MOE = {
    "gate": "gate.weight",
    "e_score_correction_bias": "gate.e_score_correction_bias",
    "routed_latent_down": "routed_expert_down_proj.weight",
    "routed_latent_up": "routed_expert_up_proj.weight",
    "routed_expert_norm": "routed_expert_norm.weight",
}
_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")


def checkpoint_key(name: str) -> str:
    """The checkpoint tensor behind an item 31/37 chain weight name."""

    if name == "lm_head":
        return LM_HEAD
    if name == "norm":
        return FINAL_NORM
    if name == "embed_tokens":
        return EMBED
    # The output AttnRes mix before the final norm (the chain's ``output`` mix).
    if name == "output.attn_res_norm":
        return f"{PREFIX}output_attn_res_norm.weight"
    if name == "output.attn_res_query":
        return f"{PREFIX}output_attn_res_proj.weight"
    m = _LAYER.match(name)
    if m is None:
        raise CheckpointBankError("unknown_weight", f"no checkpoint tensor for {name!r}")
    i, rest = int(m.group(1)), m.group(2)
    p = f"{PREFIX}layers.{i}."
    if rest in ("input_layernorm", "post_attention_layernorm"):
        return f"{p}{rest}.weight"
    # AttnRes: the chain's per-sublayer mix (``attn`` before attention, ``mlp`` before MLP).
    for sub, ck in (("attn", "self_attention"), ("mlp", "mlp")):
        if rest == f"{sub}.attn_res_norm":
            return f"{p}{ck}_res_norm.weight"
        if rest == f"{sub}.attn_res_query":
            return f"{p}{ck}_res_proj.weight"
    if rest.startswith("self_attn."):
        key = _ATTN.get(rest[len("self_attn.") :])
        if key is not None:
            return f"{p}self_attn.{key}"
    if rest.startswith("block_sparse_moe.shared_experts."):
        proj = rest.rsplit(".", 1)[1]
        if proj in ("gate_proj", "up_proj", "down_proj"):
            return f"{p}block_sparse_moe.shared_experts.{proj}.weight"
    if rest.startswith("block_sparse_moe."):
        key = _MOE.get(rest[len("block_sparse_moe.") :])
        if key is not None:
            return f"{p}block_sparse_moe.{key}"
    if rest in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        return f"{p}{rest}.weight"
    raise CheckpointBankError("unknown_weight", f"no checkpoint tensor for {name!r}")


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class CheckpointReader:
    """Sliced reads from the pinned checkpoint's safetensors shards (no full loads)."""

    def __init__(self, checkpoint_dir: str, *, require_revision: bool = True) -> None:
        self.dir = os.path.realpath(checkpoint_dir)
        if require_revision:
            self._check_revision()
        self.headers = read_headers(self.dir)
        self._handles: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.bytes_read = 0

    def _check_revision(self) -> None:
        """The download records its commit; refuse any other revision."""

        for marker in (".revision", "REVISION", ".cache/huggingface/download/.revision"):
            path = os.path.join(self.dir, marker)
            if os.path.exists(path):
                with open(path) as f:
                    rev = f.read().strip()
                if rev != CHECKPOINT_REVISION:
                    raise CheckpointBankError(
                        "wrong_revision", f"{rev} != pinned {CHECKPOINT_REVISION}"
                    )
                return
        if CHECKPOINT_REVISION[:8] not in os.path.basename(self.dir):
            raise CheckpointBankError(
                "revision_unknown",
                "no revision marker and the directory name does not carry the pinned commit",
            )

    def meta(self, key: str) -> dict[str, Any]:
        h = self.headers.get(key)
        if h is None:
            raise CheckpointBankError("missing_tensor", f"{key} is not in the checkpoint")
        return h

    def _handle(self, file: str) -> Any:
        from safetensors import safe_open

        with self._lock:
            h = self._handles.get(file)
            if h is None:
                h = safe_open(os.path.join(self.dir, file), framework="pt", device="cpu")
                self._handles[file] = h
            return h

    def load(
        self, key: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None
    ) -> torch.Tensor:
        """CPU tensor ``key[rows[0]:rows[1], cols[0]:cols[1]]`` (``None`` = whole dim)."""

        meta = self.meta(key)
        sl = self._handle(meta["file"]).get_slice(key)
        shape = meta["shape"]
        if rows is None and cols is None:
            t = sl[:]
        elif len(shape) < 2 and cols is not None:
            raise CheckpointBankError("bad_slice", f"{key} has no column dim")
        else:
            r = slice(*rows) if rows is not None else slice(None)
            if cols is None:
                t = sl[r]
            else:
                t = sl[r, slice(*cols)]
        self.bytes_read += t.numel() * t.element_size()
        return t

    def rows_of(self, key: str, index: torch.Tensor) -> torch.Tensor:
        """Selected rows (embedding lookup) without reading the whole table."""

        idx = index.cpu().long()
        uniq, inv = torch.unique(idx, return_inverse=True)
        sl = self._handle(self.meta(key)["file"]).get_slice(key)
        # Contiguous runs of the sorted unique ids are read as single slices.
        parts, i, u = [], 0, uniq.tolist()
        while i < len(u):
            j = i + 1
            while j < len(u) and u[j] == u[j - 1] + 1:
                j += 1
            parts.append(sl[u[i] : u[j - 1] + 1])
            i = j
        table = torch.cat(parts)
        self.bytes_read += table.numel() * table.element_size()
        return table[inv]


# ---------------------------------------------------------------------------
# Bank (the item 31 WeightBank interface)
# ---------------------------------------------------------------------------


@dataclass
class LoadRecord:
    key: str
    rows: tuple[int, int] | None
    cols: tuple[int, int] | None
    nbytes: int
    sha256_16: str


@dataclass
class CheckpointWeightBank:
    """Checkpoint-backed bank. ``budget_bytes`` of slices stay on the device;
    past the budget a slice is read again on every request (streamed)."""

    reader: CheckpointReader
    device: torch.device
    budget_bytes: int | None = None
    hash_slices: bool = False
    cfg: K31TextConfig = field(default_factory=K31TextConfig)
    _cache: dict[tuple[Any, ...], torch.Tensor] = field(default_factory=dict)
    cached_bytes: int = 0
    loads: list[LoadRecord] = field(default_factory=list)

    def _get(
        self,
        name: str,
        want: tuple[int, ...],
        rows: tuple[int, int] | None = None,
        cols: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        key = checkpoint_key(name)
        ck = (key, rows, cols)
        hit = self._cache.get(ck)
        if hit is not None:
            return hit
        t = self.reader.load(key, rows, cols)
        if t.dim() == 3 and t.shape[1] == 1:  # depthwise conv1d [W, 1, K] -> [W, K]
            t = t.reshape(t.shape[0], t.shape[2])
        if tuple(t.shape) != tuple(want):
            raise CheckpointBankError(
                "shape_mismatch", f"{name} -> {key}{rows or ''}{cols or ''}: "
                f"checkpoint {tuple(t.shape)} != chain {tuple(want)}"
            )  # fmt: skip
        nbytes = t.numel() * t.element_size()
        digest = ""
        if self.hash_slices:
            digest = hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()[:16]
        self.loads.append(LoadRecord(key, rows, cols, nbytes, digest))
        t = t.to(self.device, non_blocking=False).contiguous()
        if self.budget_bytes is None or self.cached_bytes + nbytes <= self.budget_bytes:
            self._cache[ck] = t
            self.cached_bytes += nbytes
        return t

    # Same signatures as k31_tp_matrix.WeightBank; synthetic scale/offset are ignored.
    def full(self, name: str, rows: int, cols: int, scale: float = 0.02) -> torch.Tensor:
        return self._get(name, (rows, cols))

    def rows(self, name, rows, cols, ctx, *, unit: int = 1, scale=0.02) -> torch.Tensor:
        start, per = ctx.shard(rows // unit)
        return self._get(name, (per * unit, cols), rows=(start * unit, (start + per) * unit))

    def cols(self, name, rows, cols, ctx, scale=0.02) -> torch.Tensor:
        start, per = ctx.shard(cols)
        return self._get(name, (rows, per), cols=(start, start + per))

    def vector(self, name: str, size: int, *, offset: float = 0.0, scale: float = 0.0):
        if name.endswith(".A_log"):
            full = self._get(name, (self.cfg.a_log_size,))
            if size > full.numel() or bool((full[size:] != 0).any()):
                raise CheckpointBankError(
                    "a_log_padding", f"{name}: entries past head {size} are not zero padding"
                )
            return full[:size].float().contiguous()
        t = self._get(name, (1, size) if name.endswith("attn_res_query") else (size,))
        return t.float().reshape(size)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """``embed_tokens[token_ids]`` as BF16 on the device (rows read on demand)."""

        rows = self.reader.rows_of(EMBED, token_ids)
        if rows.shape[1] != self.cfg.hidden or rows.dtype != torch.bfloat16:
            raise CheckpointBankError("embed_shape", f"embed rows {tuple(rows.shape)} {rows.dtype}")
        return rows.to(self.device)

    def ledger(self) -> dict[str, Any]:
        return {
            "checkpoint_revision": CHECKPOINT_REVISION,
            "slices": len(self.loads),
            "bytes_read": sum(r.nbytes for r in self.loads),
            "cached_bytes": self.cached_bytes,
            "budget_bytes": self.budget_bytes,
            "streamed": self.budget_bytes is not None
            and sum(r.nbytes for r in self.loads) > self.cached_bytes,
        }


# ---------------------------------------------------------------------------
# Routed experts
# ---------------------------------------------------------------------------


def expert_keys(layer: int, expert: int) -> dict[str, str]:
    p = f"{PREFIX}layers.{layer}.block_sparse_moe.experts.{expert}."
    return {
        f"{w}.{s}": f"{p}{w}.weight_{s}" for w in ("w1", "w3", "w2") for s in ("packed", "scale")
    }


def dequant(packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Exact BF16 values of MXFP4 ``(weight_packed, weight_scale)`` (row 27's convention)."""

    from rl_engine.moe.mx_format import MXTensor, mx_dequantize

    return mx_dequantize(MXTensor(packed, scale, "e2m1", shape)).to(torch.bfloat16)


class CheckpointExperts:
    """Routed experts ``[lo, hi)`` of one MoE layer from the checkpoint (EP rank slice).

    ``resident=True`` keeps the MXFP4 bytes on the device for the whole cell;
    ``False`` reads a chunk's bytes from the checkpoint each forward (streamed reference).
    Only chunks that received rows are dequantized.
    """

    kernel_id = EXPERT_KERNEL_ID

    def __init__(
        self,
        reader: CheckpointReader,
        layer: int,
        lo: int,
        hi: int,
        device: torch.device | str,
        *,
        resident: bool = True,
        chunk: int = 64,
        beta: float = 4.0,
        linear_beta: float | None = 25.0,
        cfg: K31TextConfig = K31TextConfig(),
    ) -> None:
        if not 0 <= lo < hi <= cfg.experts:
            raise CheckpointBankError("bad_expert_range", f"[{lo}, {hi})")
        self.reader, self.layer, self.lo, self.hi = reader, layer, lo, hi
        self.device = torch.device(device)
        self.resident, self.chunk = resident, chunk
        self.beta, self.linear_beta = beta, linear_beta
        self.cfg = cfg
        self.latent, self.ffn = cfg.latent, cfg.moe_inter
        self.experts = tuple(range(lo, hi))
        self.dequantized_chunks = 0
        self._packed: list[dict[str, torch.Tensor]] | None = None
        if resident:
            self._packed = [self._read(e) for e in self.experts]

    def _read(self, e: int) -> dict[str, torch.Tensor]:
        out = {}
        for short, key in expert_keys(self.layer, e).items():
            out[short] = self.reader.load(key).to(self.device)
        return out

    def _chunk_weights(self, j0: int, j1: int) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 ``w1 [n, 2F, L]`` (gate rows then up rows) and ``w2 [n, L, F]``."""

        f, lat = self.ffn, self.latent
        w1 = torch.empty(j1 - j0, 2 * f, lat, dtype=torch.bfloat16, device=self.device)
        w2 = torch.empty(j1 - j0, lat, f, dtype=torch.bfloat16, device=self.device)
        for j in range(j0, j1):
            pk = self._packed[j] if self._packed is not None else self._read(self.lo + j)
            w1[j - j0, :f] = dequant(pk["w1.packed"], pk["w1.scale"], (f, lat))
            w1[j - j0, f:] = dequant(pk["w3.packed"], pk["w3.scale"], (f, lat))
            w2[j - j0] = dequant(pk["w2.packed"], pk["w2.scale"], (lat, f))
        self.dequantized_chunks += 1
        return w1, w2

    def forward(self, x_rows: torch.Tensor, local_ids: torch.Tensor, p_s: torch.Tensor):
        from rl_engine.models.kimi_k31.moe_ep import grouped_rows_matmul, require_grouped_rows
        from rl_engine.ops.activation.situ_glu import situ_glu

        m = x_rows.shape[0]
        out = x_rows.new_empty(m, self.latent)
        if m == 0:
            return out, None
        require_grouped_rows(local_ids, "checkpoint experts")
        n = self.hi - self.lo
        bounds = torch.arange(0, n + self.chunk, self.chunk, device=local_ids.device).clamp(max=n)
        cuts = torch.searchsorted(local_ids.contiguous(), bounds.to(local_ids.dtype)).tolist()
        for c in range(len(cuts) - 1):
            s, e = cuts[c], cuts[c + 1]
            if s == e:
                continue
            j0 = c * self.chunk
            w1, w2 = self._chunk_weights(j0, min(j0 + self.chunk, n))
            ids = (local_ids[s:e] - j0).to(torch.int32).contiguous()
            z = grouped_rows_matmul(x_rows[s:e].contiguous(), w1, ids)
            h = situ_glu(
                z, beta=self.beta, linear_beta=self.linear_beta,
                routing_weights=p_s[s:e].float().contiguous(),
            )  # fmt: skip
            out[s:e] = grouped_rows_matmul(h, w2, ids)
            del w1, w2
        return out, None

    def backward(self, ctx: Any, dy_rows: torch.Tensor):
        raise CheckpointBankError("forward_only", "item 38 logprob cells are forward-only")
