# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Loader and manifest verification for the real-checkpoint tensor cache (item 27).

The cache is written by :mod:`rl_engine.validation.k31_chain.fetch_tensors` from
``moonshotai/Kimi-K3.1-Pro`` (HTTP Range reads of single tensors; the manifest records the source
shard, absolute byte offsets, dtype, shape and sha256 of every tensor). Routed experts are
restricted to a per-layer subset chosen with the REAL router (``expert_subsets`` in the manifest).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from rl_engine.moe.mx_format import MXTensor, mx_dequantize
from rl_engine.validation.k31_chain.config import (
    DIMS,
    EMBED_ROWS,
    EXPERT_SUBSET_SIZE,
    LM_HEAD,
    PREFIX,
)

DEFAULT_CACHE_DIR = "/root/autodl-tmp/work/k31_text4l"
ENV_CACHE_DIR = "K31_TEXT4L_CACHE"
#: item 28: layers 0..12; common / embed / layers 0-3 are symlinks into the 4-layer cache
DEFAULT_CACHE_DIR_13L = "/root/autodl-tmp/work/k31_text13l"
ENV_CACHE_DIR_13L = "K31_TEXT13L_CACHE"


class CacheMissingError(RuntimeError):
    """The real-tensor cache (or part of it) is absent; tests skip with this reason."""


def cache_dir() -> str:
    return os.environ.get(ENV_CACHE_DIR, DEFAULT_CACHE_DIR)


def cache_dir_13l() -> str:
    return os.environ.get(ENV_CACHE_DIR_13L, DEFAULT_CACHE_DIR_13L)


#: GPU memory (bytes) the eager (pre-dequantised) expert weights of a 13-layer chain need; the
#: ``auto`` expert mode falls back to just-in-time dequantisation below this much free memory.
EAGER_EXPERT_BYTES_PER_EXPERT = 3 * 3072 * 3584 * 2


def cache_available(
    path: Optional[str] = None, layers: int = 4, require_experts: bool = True
) -> tuple[bool, str]:
    """``(ok, reason)``: the manifest, every layer file and the expert subsets exist."""
    path = path or cache_dir()
    mpath = os.path.join(path, "manifest.json")
    if not os.path.isfile(mpath):
        return False, f"tensor cache manifest {mpath} not found (run fetch_tensors.py)"
    manifest = json.load(open(mpath))
    files = {"common.safetensors", "embed_rows.safetensors"}
    files |= {f"layer{i}.safetensors" for i in range(layers)}
    subsets = manifest.get("expert_subsets", {})
    for i in range(DIMS.first_dense, layers if require_experts else 0):
        if str(i) not in subsets:
            return False, f"no expert subset recorded for MoE layer {i}"
        files.add(f"layer{i}_experts.safetensors")
    for f in sorted(files):
        if not os.path.isfile(os.path.join(path, f)):
            return False, f"tensor cache file {f} missing in {path}"
    return True, ""


def read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    header.pop("__metadata__", None)
    return header


_ST_DTYPE = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "U8": torch.uint8,
    "I64": torch.int64,
}


def verify_manifest(path: Optional[str] = None, *, deep: bool = False) -> dict:
    """Check every manifest entry against the cache files.

    Always: file exists, tensor present in the safetensors header with identical dtype/shape and
    byte length, offsets consistent. ``deep=True`` also recomputes every sha256. Returns a summary
    ``{"tensors": n, "bytes": b, "files": f}``; raises ``ValueError`` on the first inconsistency.
    """
    path = path or cache_dir()
    manifest = json.load(open(os.path.join(path, "manifest.json")))
    headers: Dict[str, dict] = {}
    total = 0
    for name, ent in sorted(manifest["tensors"].items()):
        fpath = os.path.join(path, ent["file"])
        if not os.path.isfile(fpath):
            raise ValueError(f"{name}: file {ent['file']} missing")
        if ent["file"] not in headers:
            headers[ent["file"]] = read_safetensors_header(fpath)
        meta = headers[ent["file"]].get(name)
        if meta is None:
            raise ValueError(f"{name}: not in header of {ent['file']}")
        if meta["dtype"] != ent["dtype"] or list(meta["shape"]) != list(ent["shape"]):
            raise ValueError(f"{name}: dtype/shape differ from manifest")
        lo, hi = meta["data_offsets"]
        if hi - lo != ent["nbytes"]:
            raise ValueError(f"{name}: byte length {hi - lo} != manifest {ent['nbytes']}")
        src = ent["source_abs_offsets"]
        if src[1] - src[0] != ent["nbytes"] or not str(ent["source_shard"]).endswith(
            ".safetensors"
        ):
            raise ValueError(f"{name}: source offsets/shard inconsistent")
        total += ent["nbytes"]
    if deep:
        for fname, header in headers.items():
            fpath = os.path.join(path, fname)
            with open(fpath, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                base = 8 + hlen
                for name, meta in header.items():
                    ent = manifest["tensors"].get(name)
                    if ent is None:
                        raise ValueError(f"{name}: in {fname} but not in manifest")
                    lo, hi = meta["data_offsets"]
                    f.seek(base + lo)
                    h = hashlib.sha256()
                    left = hi - lo
                    while left:
                        buf = f.read(min(left, 64 << 20))
                        h.update(buf)
                        left -= len(buf)
                    if h.hexdigest() != ent["sha256"]:
                        raise ValueError(f"{name}: sha256 mismatch")
    return {"tensors": len(manifest["tensors"]), "bytes": total, "files": len(headers)}


class _Files:
    """Lazy per-file safetensors reader returning CUDA tensors."""

    def __init__(self, path: str, device: str):
        self.path, self.device = path, device
        self._open: dict = {}

    def get(self, fname: str, name: str) -> torch.Tensor:
        from safetensors import safe_open

        if fname not in self._open:
            self._open[fname] = safe_open(os.path.join(self.path, fname), framework="pt")
        return self._open[fname].get_tensor(name).to(self.device)


@dataclass
class LayerWeights:
    """One decoder layer's tensors on the device (BF16 projections, FP32 where the ckpt is)."""

    index: int
    kind: str  # "kda" | "dsa"
    mlp: str  # "dense" | "moe"
    t: Dict[str, torch.Tensor] = field(default_factory=dict)
    # MoE: global ids of the restricted expert subset and dequantised BF16 expert weights
    expert_ids: List[int] = field(default_factory=list)
    experts: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    expert_mask: Optional[torch.Tensor] = None  # bool [896], True = allowed
    #: just-in-time mode: packed (weight_packed, weight_scale) per expert and projection; the BF16
    #: weights are dequantised on use by :meth:`expert` (the same bytes as the eager path)
    packed: Dict[int, Dict[str, tuple]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.t[key]

    def expert(self, e: int) -> Dict[str, torch.Tensor]:
        """BF16 weights ``{w1, w3, w2}`` of expert ``e`` (eager: stored; jit: dequantised now)."""
        if e in self.experts:
            return self.experts[e]
        return {w: _dequant_expert_weight(*self.packed[e][w]) for w in ("w1", "w3", "w2")}


_EXPERT_SHAPES = (
    ("w1", (DIMS.moe_inter, DIMS.routed_hidden)),
    ("w3", (DIMS.moe_inter, DIMS.routed_hidden)),
    ("w2", (DIMS.routed_hidden, DIMS.moe_inter)),
)


def _dequant_expert_weight(packed: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    dq = mx_dequantize(MXTensor(packed, scale, "e2m1", shape))
    return dq.to(torch.bfloat16).contiguous()  # exact: E2M1 x 2^k


class ChainWeights:
    """Real-tensor weights for a K-layer chain plus embedding window and LM head.

    ``experts``: ``"eager"`` dequantises every kept routed expert to BF16 at load (about 2.1 GB per
    MoE layer); ``"jit"`` keeps the packed MXFP4 and dequantises an expert when a layer call needs
    it (the bytes are identical, only the lifetime differs); ``"auto"`` picks eager when the free
    GPU memory covers the whole chain with a margin, else jit.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        device: str = "cuda",
        layers: int = 4,
        experts_layers: Optional[Sequence[int]] = None,
        experts: str = "eager",
    ):
        if experts not in ("eager", "jit", "auto"):
            raise ValueError(f"experts must be eager, jit or auto, got {experts!r}")
        self.path = path or cache_dir()
        self.device = device
        self.num_layers = layers
        if experts == "auto":
            need = layers * EXPERT_SUBSET_SIZE * EAGER_EXPERT_BYTES_PER_EXPERT + (28 << 30)
            free = torch.cuda.mem_get_info(torch.device(device))[0] if device != "cpu" else 0
            experts = "eager" if free > need else "jit"
        self.experts_mode = experts
        ok, why = cache_available(self.path, layers, require_experts=experts_layers is None)
        if not ok:
            raise CacheMissingError(why)
        self.manifest = json.load(open(os.path.join(self.path, "manifest.json")))
        self._files = _Files(self.path, device)
        self.layers: List[LayerWeights] = []
        self.embed_window = tuple(self.manifest["tensors"][EMBED_ROWS]["row_window"])
        self.embed_rows = self._get("embed_rows.safetensors", EMBED_ROWS)
        self.final_norm = self._get("common.safetensors", PREFIX + "norm.weight")
        self.out_res_norm = self._get("common.safetensors", PREFIX + "output_attn_res_norm.weight")
        self.out_res_proj = self._get(
            "common.safetensors", PREFIX + "output_attn_res_proj.weight"
        ).reshape(-1)
        self.lm_head = self._get("common.safetensors", LM_HEAD)
        from rl_engine.validation.k31_chain.config import layer_kind, layer_mlp_kind

        for i in range(layers):
            self.layers.append(
                self._load_layer(
                    i,
                    layer_kind(i),
                    layer_mlp_kind(i),
                    load_experts=experts_layers is None or i in experts_layers,
                )
            )

    def _get(self, fname: str, name: str) -> torch.Tensor:
        return self._files.get(fname, name).contiguous()

    @property
    def expert_subsets(self) -> Dict[int, List[int]]:
        return {int(k): list(v) for k, v in self.manifest.get("expert_subsets", {}).items()}

    def _load_layer(self, i: int, kind: str, mlp: str, load_experts: bool = True) -> LayerWeights:
        fname = f"layer{i}.safetensors"
        p = f"{PREFIX}layers.{i}."

        names = [
            n for n, e in self.manifest["tensors"].items() if e["file"] == fname and n.startswith(p)
        ]
        lw = LayerWeights(index=i, kind=kind, mlp=mlp)
        for n in names:
            lw.t[n[len(p) :]] = self._get(fname, n)
        a_log = lw.t.get("self_attn.A_log")
        if a_log is not None:
            # The checkpoint stores A_log as [128] with 96 real heads then 32 zero pads.
            if a_log.numel() < DIMS.heads or bool((a_log[DIMS.heads :] != 0).any()):
                raise ValueError("A_log padding region is not zero; refusing to slice")
            lw.t["self_attn.A_log"] = a_log[: DIMS.heads].contiguous()
        for k in ("mlp_res_proj.weight", "self_attention_res_proj.weight"):
            lw.t[k] = lw.t[k].reshape(-1).contiguous()
        if mlp == "moe" and load_experts:
            ids = self.expert_subsets[i]
            lw.expert_ids = ids
            mask = torch.zeros(DIMS.experts, dtype=torch.bool, device=self.device)
            mask[torch.tensor(ids, device=self.device)] = True
            lw.expert_mask = mask
            efile = f"layer{i}_experts.safetensors"
            q = f"{p}block_sparse_moe.experts."
            for e in ids:
                ew = {}
                for w, shape in _EXPERT_SHAPES:
                    packed = self._get(efile, f"{q}{e}.{w}.weight_packed")
                    scale = self._get(efile, f"{q}{e}.{w}.weight_scale")
                    ew[w] = (packed, scale, shape)
                if self.experts_mode == "jit":
                    lw.packed[e] = ew
                else:
                    lw.experts[e] = {w: _dequant_expert_weight(*ew[w]) for w in ew}
        return lw

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        lo, hi = self.embed_window
        if bool(((ids < lo) | (ids >= hi)).any()):
            raise ValueError(f"token ids must lie in the fetched embedding window [{lo}, {hi})")
        return self.embed_rows[ids.long() - lo]


def fixture_token_ids(
    lengths: Sequence[int], window: tuple[int, int], seed: int = 20261207
) -> List[torch.Tensor]:
    """Per-request ids of length ``L + 1`` (inputs ``[:L]``, next-token targets ``[1:]``)."""
    gen = torch.Generator().manual_seed(seed)
    lo, hi = window
    return [torch.randint(lo, hi, (int(n) + 1,), generator=gen, dtype=torch.int64) for n in lengths]
