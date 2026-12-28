# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic fixtures, key mapping, AdapterManifest, and capacity planner (RFC #1408 row 05).

Provides:
- ``Hy41FixtureSpec`` for **F4** (``SSWW``) and **F12** (``SSWWWSWWWSWW``)
  with explicit ``is_reduced`` & ``shrunk_fields`` labeling (rejects unmarked
  shrunk vocab/experts).
- Reversible checkpoint key mapping/slicing/transposing between release
  (``routed_expert_{down,up}_proj``, packed ``gate_up_proj``) and
  Transformers ``#50903`` (``{pre,post}_expert_proj``, split ``gate/up``),
  explicitly logging skipped ViT/DFly2.1 keys.
- Starter ``AdapterManifest`` & ``AdapterShardEntry`` schema with SHA-256
  digests and JSON round-trip.
- BF16 / INT4 HBM + host-RAM (63.5B frozen Engram) memory capacity estimator
  with fail-closed validation against impossible memory budgets.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

CONTRACT = "hy41-fixture-builder-capacity-v1"
RELEASE_NUM_LAYERS = 42
RELEASE_HIDDEN_SIZE = 3072
RELEASE_VOCAB_SIZE = 120_832
RELEASE_NUM_EXPERTS = 512
RELEASE_TOP_K = 16
RELEASE_ENGRAM_PARAMS_B = 63.5

_SKIPPED_KEY_PREFIXES = ("visual.", "vision_tower.", "multi_modal_projector.", "dfly.")


@dataclass(frozen=True)
class Hy41FixtureSpec:
    """Explicitly labeled reduced or full-scale Hy4.1-flash fixture specification."""

    name: str
    layer_pattern: str  # e.g. "SSWW" (F4) or "SSWWWSWWWSWW" (F12)
    hidden_size: int
    vocab_size: int
    num_routed_experts: int
    top_k: int
    sparse_heads: int
    swa_heads: int
    engram_layers_1based: tuple[int, ...]
    is_reduced: bool
    shrunk_fields: tuple[str, ...] = ()

    @property
    def num_layers(self) -> int:
        return len(self.layer_pattern)

    @property
    def engram_layers_0based(self) -> tuple[int, ...]:
        return tuple(lid - 1 for lid in self.engram_layers_1based)


def validate_fixture_spec(spec: Hy41FixtureSpec) -> None:
    """Fail closed if a fixture silently shrinks release dimensions without marking them."""
    if not spec.layer_pattern or any(ch not in ("S", "W") for ch in spec.layer_pattern):
        raise ValueError(f"[invalid_layer_pattern] Got {spec.layer_pattern!r}.")
    detected_shrunk: list[str] = []
    if spec.num_layers != RELEASE_NUM_LAYERS:
        detected_shrunk.append("num_layers")
    if spec.hidden_size != RELEASE_HIDDEN_SIZE:
        detected_shrunk.append("hidden_size")
    if spec.vocab_size != RELEASE_VOCAB_SIZE:
        detected_shrunk.append("vocab_size")
    if spec.num_routed_experts != RELEASE_NUM_EXPERTS:
        detected_shrunk.append("num_routed_experts")
    if spec.top_k != RELEASE_TOP_K:
        detected_shrunk.append("top_k")

    if detected_shrunk:
        missing = sorted(set(detected_shrunk) - set(spec.shrunk_fields))
        if not spec.is_reduced or missing:
            raise ValueError(
                f"[unmarked_shrunk_fixture] Fixture {spec.name!r} shrinks {detected_shrunk} "
                f"but is_reduced={spec.is_reduced}, unmarked={missing}."
            )
    for lid in spec.engram_layers_1based:
        if lid <= 0 or lid > spec.num_layers:
            raise ValueError(
                f"[invalid_engram_layer] 1-based Engram layer {lid} out of [1, {spec.num_layers}]."
            )


def make_f4_spec() -> Hy41FixtureSpec:
    """Build standard F4 (``SSWW``) tiny synthetic smoke fixture."""
    spec = Hy41FixtureSpec(
        name="F4",
        layer_pattern="SSWW",
        hidden_size=256,
        vocab_size=2048,
        num_routed_experts=32,
        top_k=4,
        sparse_heads=8,
        swa_heads=16,
        engram_layers_1based=(2,),
        is_reduced=True,
        shrunk_fields=(
            "num_layers",
            "hidden_size",
            "vocab_size",
            "num_routed_experts",
            "top_k",
        ),
    )
    validate_fixture_spec(spec)
    return spec


def make_f12_spec() -> Hy41FixtureSpec:
    """Build standard F12 (``SSWWWSWWWSWW``) single-node qualification fixture."""
    spec = Hy41FixtureSpec(
        name="F12",
        layer_pattern="SSWWWSWWWSWW",
        hidden_size=3072,
        vocab_size=120_832,
        num_routed_experts=512,
        top_k=16,
        sparse_heads=32,
        swa_heads=64,
        engram_layers_1based=(2, 12),
        is_reduced=True,
        shrunk_fields=("num_layers",),
    )
    validate_fixture_spec(spec)
    return spec


def map_release_to_transformers_state(
    release_state: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], list[str]]:
    """Reversibly map release keys/layouts to Transformers ``#50903`` conventions.

    Returns ``(mapped_state, skipped_keys)``. Logs ViT/DFly2.1 skips explicitly.
    """
    mapped: dict[str, Tensor] = {}
    skipped: list[str] = []
    for key, tensor in release_state.items():
        if key.startswith(_SKIPPED_KEY_PREFIXES):
            skipped.append(key)
            continue
        if "routed_expert_down_proj" in key:
            mapped[key.replace("routed_expert_down_proj", "pre_expert_proj")] = (
                tensor.t().contiguous()
            )
        elif "routed_expert_up_proj" in key:
            mapped[key.replace("routed_expert_up_proj", "post_expert_proj")] = (
                tensor.t().contiguous()
            )
        elif key.endswith(".gate_up_proj"):
            prefix = key[: -len(".gate_up_proj")]
            half = tensor.shape[0] // 2
            mapped[f"{prefix}.gate_proj"] = tensor[:half].contiguous()
            mapped[f"{prefix}.up_proj"] = tensor[half:].contiguous()
        else:
            mapped[key] = tensor.clone()
    return mapped, sorted(skipped)


def map_transformers_to_release_state(
    hf_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    """Inverse map from Transformers ``#50903`` keys/layouts back to release layout."""
    out: dict[str, Tensor] = {}
    gate_parts: dict[str, Tensor] = {}
    up_parts: dict[str, Tensor] = {}
    for key, tensor in hf_state.items():
        if "pre_expert_proj" in key:
            out[key.replace("pre_expert_proj", "routed_expert_down_proj")] = tensor.t().contiguous()
        elif "post_expert_proj" in key:
            out[key.replace("post_expert_proj", "routed_expert_up_proj")] = tensor.t().contiguous()
        elif key.endswith(".gate_proj"):
            gate_parts[key[: -len(".gate_proj")]] = tensor
        elif key.endswith(".up_proj"):
            up_parts[key[: -len(".up_proj")]] = tensor
        else:
            out[key] = tensor.clone()
    for prefix in sorted(set(gate_parts) | set(up_parts)):
        if prefix not in gate_parts or prefix not in up_parts:
            raise ValueError(f"[missing_paired_slice] Incomplete gate/up pair for {prefix!r}.")
        out[f"{prefix}.gate_up_proj"] = torch.cat(
            [gate_parts[prefix], up_parts[prefix]], dim=0
        ).contiguous()
    return out


@dataclass(frozen=True)
class AdapterShardEntry:
    """One unmerged LoRA adapter shard entry inside ``AdapterManifest``."""

    target: str
    layer_idx: int
    shard_id: int
    shape: tuple[int, ...]
    dtype: str
    rank: int
    alpha: float
    orientation: str
    unmerged: bool
    checksum_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "layer_idx": self.layer_idx,
            "shard_id": self.shard_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "rank": self.rank,
            "alpha": self.alpha,
            "orientation": self.orientation,
            "unmerged": self.unmerged,
            "checksum_sha256": self.checksum_sha256,
        }


@dataclass(frozen=True)
class AdapterManifest:
    """Starter ``AdapterManifest`` binding unmerged LoRA shards to a frozen base."""

    version: int
    frozen_base_digest_sha256: str
    entries: tuple[AdapterShardEntry, ...]

    def to_canonical_json(self) -> str:
        payload = {
            "version": self.version,
            "frozen_base_digest_sha256": self.frozen_base_digest_sha256,
            "entries": [e.to_dict() for e in self.entries],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def sha256_digest(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MemoryBudget:
    """Estimated HBM and host-RAM requirements in GiB."""

    precision: str
    num_gpus: int
    hbm_per_gpu_gib: float
    host_ram_gib: float
    model_weights_hbm_gib: float
    engram_host_ram_gib: float
    kv_and_workspace_hbm_gib: float


def estimate_hy41_memory_budget(
    *,
    precision: str = "bf16",
    num_gpus: int = 32,
    hbm_per_gpu_gib: float = 96.0,
    host_ram_gib: float = 2048.0,
    seq_len: int = 4096,
    batch_size: int = 1,
) -> MemoryBudget:
    """Compute planning-level BF16/INT4 HBM + host-RAM budgets for Hy4.1-flash."""
    if precision not in ("bf16", "int4"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16' or 'int4'.")
    # Approximate active non-Engram model weights: ~110B total / 46.5B non-Engram.
    bytes_per_param = 2.0 if precision == "bf16" else 0.55
    non_engram_bytes = 46.5e9 * bytes_per_param
    engram_bytes = RELEASE_ENGRAM_PARAMS_B * 1e9 * 2.0  # Frozen BF16 host-offloaded tables.
    gib = float(1024**3)
    weights_per_gpu_gib = (non_engram_bytes / max(1, num_gpus)) / gib
    engram_host_gib = engram_bytes / gib
    kv_ws_gib = 8.0 + (batch_size * seq_len * 42 * 576 * 2) / gib
    return MemoryBudget(
        precision=precision,
        num_gpus=num_gpus,
        hbm_per_gpu_gib=hbm_per_gpu_gib,
        host_ram_gib=host_ram_gib,
        model_weights_hbm_gib=round(weights_per_gpu_gib, 2),
        engram_host_ram_gib=round(engram_host_gib, 2),
        kv_and_workspace_hbm_gib=round(kv_ws_gib, 2),
    )


def validate_memory_budget(budget: MemoryBudget) -> None:
    """Fail closed when weights/KV/Engram exceed available HBM or host RAM."""
    needed_hbm = budget.model_weights_hbm_gib + budget.kv_and_workspace_hbm_gib
    if needed_hbm > budget.hbm_per_gpu_gib:
        raise ValueError(
            f"[impossible_memory_budget] Required HBM {needed_hbm:.2f} GiB/GPU > "
            f"available {budget.hbm_per_gpu_gib:.2f} GiB/GPU."
        )
    if budget.engram_host_ram_gib > budget.host_ram_gib:
        raise ValueError(
            f"[impossible_memory_budget] Required Engram host RAM "
            f"{budget.engram_host_ram_gib:.2f} GiB > available {budget.host_ram_gib:.2f} GiB."
        )


def build_hy41_fixture(
    spec: Hy41FixtureSpec,
    *,
    seed: int = 0,
    seq_len: int = 16,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build deterministic fixture tensors and independent FP32 reference logprobs."""
    validate_fixture_spec(spec)
    g = torch.Generator(device="cpu").manual_seed(seed)
    embed = torch.randn((spec.vocab_size, spec.hidden_size), generator=g, dtype=torch.float32)
    lm_head = torch.randn((spec.vocab_size, spec.hidden_size), generator=g, dtype=torch.float32)
    tokens = torch.randint(0, spec.vocab_size, (seq_len,), generator=g, dtype=torch.int64)
    h = embed.index_select(0, tokens)
    logits_ref = h @ lm_head.t()
    log_probs_ref = torch.log_softmax(logits_ref, dim=-1)
    manifest = AdapterManifest(
        version=0,
        frozen_base_digest_sha256=hashlib.sha256(f"{spec.name}:{seed}".encode()).hexdigest(),
        entries=(
            AdapterShardEntry(
                target="self_attn.q_a_proj",
                layer_idx=0,
                shard_id=0,
                shape=(16, spec.hidden_size),
                dtype="bfloat16",
                rank=16,
                alpha=32.0,
                orientation="out_in",
                unmerged=True,
                checksum_sha256=hashlib.sha256(b"adapter-v0").hexdigest(),
            ),
        ),
    )
    dev = torch.device(device)
    return {
        "spec": spec,
        "tokens": tokens.to(dev),
        "embed": embed.to(dev),
        "lm_head": lm_head.to(dev),
        "logits_ref_fp32": logits_ref.to(dev),
        "log_probs_ref_fp32": log_probs_ref.to(dev),
        "adapter_manifest": manifest,
    }


__all__ = [
    "CONTRACT",
    "AdapterManifest",
    "AdapterShardEntry",
    "Hy41FixtureSpec",
    "MemoryBudget",
    "build_hy41_fixture",
    "estimate_hy41_memory_budget",
    "make_f4_spec",
    "make_f12_spec",
    "map_release_to_transformers_state",
    "map_transformers_to_release_state",
    "validate_fixture_spec",
    "validate_memory_budget",
]
