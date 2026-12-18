# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Released Kimi-K3.1-Pro checkpoint for the full 93-layer chain (RFC #924 item 29).

Identity is owned by items 01/05 (:mod:`rl_engine.models.kimi_k31.checkpoint_identity`): the
packaged manifest pins ``moonshotai/Kimi-K3.1-Pro`` at ``80aff651e9b2...`` with the size, tensor
count and SHA-256 of all 96 shards. A full-model run starts only after that verifier passed in
``full`` mode on the same files (:func:`require_verified` checks its JSON report).

:class:`CheckpointIndex` reads the shard headers only (no tensor bytes) and gives the exact byte
size of every decoder layer; :func:`plan_stages` places contiguous layer ranges on pipeline stages.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

INDEX_FILE = "model.safetensors.index.json"
TEXT_PREFIX = "language_model.model."
LM_HEAD = "language_model.lm_head.weight"
EMBED = TEXT_PREFIX + "embed_tokens.weight"
NUM_LAYERS = 93


class CheckpointError(RuntimeError):
    """The local checkpoint is missing, unverified or inconsistent with its index."""


def require_verified(ckpt: str, report_path: str) -> dict:
    """Fail closed unless ``report_path`` is an item-01 ``full`` verification of ``ckpt``.

    The report must come from the packaged manifest (same canonical digest), cover all 96 shards
    with SHA-256, and every shard on disk must still have the verified size. Returns a short
    summary for the run record.
    """
    from rl_engine.models.kimi_k31.checkpoint_identity import (
        compute_manifest_digest,
        load_pinned_manifest,
    )

    manifest = load_pinned_manifest()
    with open(report_path) as f:
        rep = json.load(f)
    want = compute_manifest_digest(manifest)
    if rep.get("manifest_digest") != want:
        raise CheckpointError("verification report was made against another manifest")
    if rep.get("mode") != "full" or not rep.get("all_shards_verified_locally"):
        raise CheckpointError(
            f"checkpoint not fully verified: {rep.get('verification_scope_summary')}"
        )
    shards = manifest.shard_map
    if sorted(rep.get("verified_shards", [])) != sorted(shards):
        raise CheckpointError("verified shard list differs from the pinned manifest")
    for name, spec in shards.items():
        path = os.path.join(ckpt, name)
        if not os.path.isfile(path) or os.path.getsize(path) != spec.size_bytes:
            raise CheckpointError(f"{name} missing or resized after verification")
    return {
        "repo_id": manifest.repo_id,
        "commit_sha": manifest.commit_sha,
        "manifest_digest": want,
        "verified_shards": len(shards),
        "total_shard_bytes": manifest.total_shard_bytes,
        "scope": rep.get("verification_scope_summary"),
    }


# --------------------------------------------------------------------------- index / headers


def read_header(path: str) -> Tuple[dict, int]:
    """``(header, data_offset)`` of a safetensors file (no tensor bytes are read)."""
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    header.pop("__metadata__", None)
    return header, 8 + hlen


@dataclass(frozen=True)
class TensorRef:
    name: str
    shard: str
    dtype: str
    shape: Tuple[int, ...]
    nbytes: int


def layer_of(name: str) -> Optional[int]:
    """0-based decoder layer of a text tensor name, ``None`` for non-layer tensors."""
    p = TEXT_PREFIX + "layers."
    if not name.startswith(p):
        return None
    return int(name[len(p) :].split(".", 1)[0])


def load_weight_map(ckpt: str) -> Dict[str, str]:
    with open(os.path.join(ckpt, INDEX_FILE)) as f:
        return json.load(f)["weight_map"]


class CheckpointIndex:
    """Weight map plus the headers of the given shards (default: all) of the local checkpoint."""

    def __init__(self, ckpt: str, shards: Optional[Sequence[str]] = None):
        self.ckpt = ckpt
        self.weight_map = load_weight_map(ckpt)
        wanted = sorted(set(self.weight_map.values()) if shards is None else set(shards))
        self.refs: Dict[str, TensorRef] = {}
        for shard in wanted:
            header, _ = read_header(os.path.join(ckpt, shard))
            for name, meta in header.items():
                lo, hi = meta["data_offsets"]
                self.refs[name] = TensorRef(
                    name, shard, meta["dtype"], tuple(meta["shape"]), int(hi - lo)
                )
        missing = [n for n, s in self.weight_map.items() if s in wanted and n not in self.refs]
        if missing:
            raise CheckpointError(f"index names absent from shard headers: {missing[:3]}")

    def layer_names(self, layer: int) -> List[str]:
        p = f"{TEXT_PREFIX}layers.{layer}."
        return sorted(n for n in self.weight_map if n.startswith(p))

    def layer_bytes(self) -> List[int]:
        out = [0] * NUM_LAYERS
        for name, ref in self.refs.items():
            li = layer_of(name)
            if li is not None:
                out[li] += ref.nbytes
        return out

    def nbytes(self, names: Sequence[str]) -> int:
        return sum(self.refs[n].nbytes for n in names)


def shards_for_layers(
    weight_map: Dict[str, str], lo: int, hi: int, *, head: Optional[bool] = None
) -> List[str]:
    """Shards holding layers ``[lo, hi)`` plus the embedding (``lo == 0``) and the head
    (``head``, default ``hi == 93``)."""
    head_wanted = hi == NUM_LAYERS if head is None else head
    head_names = {
        LM_HEAD,
        TEXT_PREFIX + "norm.weight",
        TEXT_PREFIX + "output_attn_res_norm.weight",
        TEXT_PREFIX + "output_attn_res_proj.weight",
    }
    need = set()
    for name, shard in weight_map.items():
        li = layer_of(name)
        if li is not None and lo <= li < hi:
            need.add(shard)
        elif li is None and ((name == EMBED and lo == 0) or (name in head_names and head_wanted)):
            need.add(shard)
    return sorted(need)


# --------------------------------------------------------------------------- stage placement


def plan_stages(
    layer_bytes: Sequence[int], num_stages: int, *, first_extra: int = 0, last_extra: int = 0
) -> List[Tuple[int, int]]:
    """Contiguous ``[lo, hi)`` layer ranges, one per stage, minimising the largest stage (bytes).

    Stage 0 also holds ``first_extra`` (embedding) and the last stage ``last_extra`` (final norm,
    output AttnRes, LM head). Binary search on the capacity with a greedy feasibility check.
    """
    n = len(layer_bytes)
    if not 1 <= num_stages <= n:
        raise ValueError(f"need 1 <= stages <= {n}, got {num_stages}")
    cost = [
        b + (first_extra if i == 0 else 0) + (last_extra if i == n - 1 else 0)
        for i, b in enumerate(layer_bytes)
    ]

    def greedy(cap: int) -> Optional[List[Tuple[int, int]]]:
        out, lo, acc = [], 0, 0
        for i, c in enumerate(cost):
            if c > cap:
                return None
            if acc + c > cap:
                out.append((lo, i))
                lo, acc = i, 0
            acc += c
        out.append((lo, n))
        return out if len(out) <= num_stages else None

    lo_cap, hi_cap = max(cost), sum(cost)
    while lo_cap < hi_cap:
        mid = (lo_cap + hi_cap) // 2
        if greedy(mid) is None:
            lo_cap = mid + 1
        else:
            hi_cap = mid
    plan = greedy(lo_cap)
    assert plan is not None
    # fewer ranges than stages: split the widest range in two (never raises the maximum)
    while len(plan) < num_stages:
        j = max(range(len(plan)), key=lambda k: (plan[k][1] - plan[k][0], -k))
        a, b = plan[j]
        if b - a < 2:
            raise ValueError("more stages than layers")
        m = (a + b) // 2
        plan[j : j + 1] = [(a, m), (m, b)]
    return plan


def stage_bytes(
    plan: Sequence[Tuple[int, int]],
    layer_bytes: Sequence[int],
    *,
    first_extra: int = 0,
    last_extra: int = 0,
) -> List[int]:
    out = [sum(layer_bytes[a:b]) for a, b in plan]
    out[0] += first_extra
    out[-1] += last_extra
    return out


__all__ = [
    "CheckpointError",
    "CheckpointIndex",
    "NUM_LAYERS",
    "TensorRef",
    "layer_of",
    "load_weight_map",
    "plan_stages",
    "require_verified",
    "shards_for_layers",
    "stage_bytes",
]
