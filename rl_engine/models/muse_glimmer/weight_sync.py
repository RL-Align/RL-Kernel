# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Muse-Glimmer's #558 policy and trusted final norm for strict weight sync."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rl_engine.integrations.common.weight_sync_identity import ShardSpec, WeightSyncPolicy
from rl_engine.models.muse_glimmer.loader import (
    _sha256_file,
    read_safetensors_header,
    verify_config,
    verify_weight_map,
)
from rl_engine.models.muse_glimmer.workload import (
    CANONICAL_TP,
    OFFICIAL_PROJECTION_GROUPING,
    MuseGlimmerManifest,
    MuseGlimmerWorkloadError,
    load_manifest,
    padded_vocab_size,
    text_weight_schema,
)

FINAL_NORM = "model.language_model.norm.weight"
_VOCAB_WEIGHTS = {"model.language_model.embed_tokens.weight", "lm_head.weight"}
_FUSED_PROJECTIONS = frozenset(OFFICIAL_PROJECTION_GROUPING["fail_closed"])


def reject_fused_projections(names: Sequence[str]) -> None:
    for name in names:
        if _FUSED_PROJECTIONS.intersection(name.split(".")):
            raise MuseGlimmerWorkloadError(f"fused projection tensor {name} is prohibited")


def muse_glimmer_shard_specs(
    text_config: Mapping[str, Any] | None = None,
) -> dict[str, ShardSpec]:
    """Derive logical names, shapes and physical TP rules from the #558 schema."""
    config = load_manifest().text_config if text_config is None else text_config
    if config["num_key_value_heads"] != 2:
        raise MuseGlimmerWorkloadError("Muse-Glimmer weight sync requires two KV heads")
    specs = {}
    for name, shape in text_weight_schema(config).items():
        projection = name.split(".")[-2]
        if name in _VOCAB_WEIGHTS:
            spec = ShardSpec(shape, "vocab_parallel", padded_vocab=padded_vocab_size(shape[0]))
        elif projection in ("k_proj", "v_proj"):
            spec = ShardSpec(shape, "kv_replicated", num_kv_heads=2)
        elif projection in ("o_proj", "down_proj"):
            spec = ShardSpec(shape, "row")
        elif len(shape) == 2:
            spec = ShardSpec(shape, "column")
        else:
            spec = ShardSpec(shape, "replicated")
        specs[name] = spec
    return specs


@dataclass(frozen=True)
class FinalNormReference:
    """Trusted BF16 bytes and the checkpoint provenance used to verify them."""

    _raw: bytes
    shape: tuple[int, ...]
    source: str
    shard_sha256: str

    @property
    def tensor(self) -> torch.Tensor:
        return (
            torch.frombuffer(bytearray(self._raw), dtype=torch.bfloat16).reshape(self.shape).clone()
        )


def _pinned_json(path: Path, expected_digest: str | None) -> dict[str, Any]:
    raw = path.read_bytes()
    if expected_digest is not None and hashlib.sha256(raw).hexdigest() != expected_digest:
        raise MuseGlimmerWorkloadError(f"{path.name} sha256 differs from the pinned revision")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise MuseGlimmerWorkloadError(f"{path.name} must be a JSON object")
    return value


def _read_final_norm_bytes(shard: Path, shape: tuple[int, ...]) -> bytes:
    header = read_safetensors_header(shard)
    entry = header.get(FINAL_NORM)
    if (
        not isinstance(entry, dict)
        or entry.get("dtype") != "BF16"
        or entry.get("shape") != list(shape)
    ):
        raise MuseGlimmerWorkloadError(f"{FINAL_NORM} must have shape {shape} and BF16 dtype")
    start, end = entry["data_offsets"]
    if type(start) is not int or type(end) is not int or start < 0 or end - start != 2 * shape[0]:
        raise MuseGlimmerWorkloadError(f"invalid safetensors offsets for {FINAL_NORM}")
    with shard.open("rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        fh.seek(8 + header_len + start)
        raw = fh.read(end - start)
    if len(raw) != end - start:
        raise MuseGlimmerWorkloadError(f"truncated safetensors tensor {FINAL_NORM}")
    return raw


def reload_final_norm_from_hf(
    checkpoint_dir: str | Path,
    *,
    require_pinned_checkpoint: bool = True,
    expected_shard_sha256: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
    manifest: MuseGlimmerManifest | None = None,
) -> FinalNormReference:
    """Read final norm directly from the pinned HF shard, with an explicit fixture mode.

    ``manifest`` selects the variant's pins (default: Muse-Glimmer-30B).
    """
    root = Path(checkpoint_dir)
    manifest = manifest if manifest is not None else load_manifest()
    snapshot = manifest.model_identity["weight_snapshot"]
    pinned_shape = text_weight_schema(manifest.text_config)[FINAL_NORM]
    shape = expected_shape if expected_shape is not None else pinned_shape
    if len(shape) != 1 or type(shape[0]) is not int or shape[0] < 1:
        raise MuseGlimmerWorkloadError("final_norm must have a positive one-dimensional shape")
    if require_pinned_checkpoint and shape != pinned_shape:
        raise MuseGlimmerWorkloadError(f"pinned final_norm must have shape {pinned_shape}")
    if not require_pinned_checkpoint and (
        not isinstance(expected_shard_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_shard_sha256)
    ):
        raise MuseGlimmerWorkloadError("fixture final_norm requires expected_shard_sha256")

    try:
        if require_pinned_checkpoint:
            config = _pinned_json(root / "config.json", manifest.model_identity["config_sha256"])
            verify_config(config, manifest)
        index = _pinned_json(
            root / snapshot["index_file"],
            snapshot["index_sha256"] if require_pinned_checkpoint else None,
        )
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise MuseGlimmerWorkloadError("safetensors index has no weight_map")
        if require_pinned_checkpoint:
            verify_weight_map(weight_map, manifest)
        filename = weight_map.get(FINAL_NORM)
        if not isinstance(filename, str) or Path(filename).name != filename or not filename:
            raise MuseGlimmerWorkloadError("invalid shard filename for final_norm")
        shard = root / filename
        if require_pinned_checkpoint:
            digest = next(
                record["sha256"] for record in snapshot["shards"] if record["filename"] == filename
            )
            if expected_shard_sha256 is not None and expected_shard_sha256 != digest:
                raise MuseGlimmerWorkloadError(
                    "fixture digest disagrees with pinned final_norm shard"
                )
        else:
            digest = expected_shard_sha256
        before = shard.stat()
        if _sha256_file(shard) != digest:
            raise MuseGlimmerWorkloadError(f"{filename} sha256 differs from the final_norm pin")
        raw = _read_final_norm_bytes(shard, shape)
        after = shard.stat()
        if any(
            getattr(before, key) != getattr(after, key)
            for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ):
            raise MuseGlimmerWorkloadError(f"{filename} changed while reloading final_norm")
    except MuseGlimmerWorkloadError:
        raise
    except (OSError, ValueError, TypeError, KeyError, StopIteration, struct.error) as exc:
        raise MuseGlimmerWorkloadError(f"cannot reload final_norm from {root}: {exc}") from exc
    source = "hf_pinned_safetensors" if require_pinned_checkpoint else "hf_fixture_safetensors"
    return FinalNormReference(raw, shape, source, digest)


def verify_final_norm_exact(candidate: torch.Tensor, hf_reference: torch.Tensor) -> None:
    """Compare BF16 storage words, including signed zero and NaN payloads."""
    if (
        candidate.dtype != torch.bfloat16
        or hf_reference.dtype != torch.bfloat16
        or candidate.shape != hf_reference.shape
        or not torch.equal(
            candidate.detach().cpu().contiguous().view(torch.uint16),
            hf_reference.detach().cpu().contiguous().view(torch.uint16),
        )
    ):
        raise MuseGlimmerWorkloadError(
            f"{FINAL_NORM} differs from the trusted HF bytes; reload it directly from the shard"
        )


def make_muse_glimmer_weight_sync_policy(
    final_norm: FinalNormReference,
    *,
    text_config: Mapping[str, Any] | None = None,
    manifest: MuseGlimmerManifest | None = None,
) -> WeightSyncPolicy:
    """Strict policy stamped with ``manifest``'s workload_id (default: Muse-Glimmer-30B).

    The receiver rejects a publication whose workload_id or final-norm shard differs from its
    own policy, so a trainer and a rollout on different variants fail at the first sync.
    """
    manifest = manifest if manifest is not None else load_manifest()
    if text_config is not None and final_norm.source != "hf_fixture_safetensors":
        raise MuseGlimmerWorkloadError("a custom weight schema requires a pinned HF fixture")
    pinned = {s["sha256"] for s in manifest.model_identity["weight_snapshot"]["shards"]}
    if final_norm.source == "hf_pinned_safetensors" and final_norm.shard_sha256 not in pinned:
        raise MuseGlimmerWorkloadError(
            f"final_norm comes from a shard outside the {manifest.workload_id} pin"
        )
    specs = muse_glimmer_shard_specs(manifest.text_config if text_config is None else text_config)
    reference = final_norm.tensor
    if reference.shape != specs[FINAL_NORM].shape:
        raise MuseGlimmerWorkloadError("HF final_norm shape differs from the weight schema")

    def guard(name: str, tensor: torch.Tensor) -> None:
        if name == FINAL_NORM:
            verify_final_norm_exact(tensor, reference)

    return WeightSyncPolicy(
        specs,
        canonical_tp=CANONICAL_TP,
        name_guard=reject_fused_projections,
        tensor_guard=guard,
        workload_id=manifest.workload_id,
        final_norm_source=final_norm.source,
        final_norm_shard_sha256=final_norm.shard_sha256,
    )
