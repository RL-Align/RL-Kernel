# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 capacity table (RFC #1015 row 06, ``capacity_and_fixture``).

Parameter bytes of every released checkpoint, derived from the key/shape specs of
:mod:`rl_engine.models.vidu_s3.fingerprint` (so the table and the architecture
fingerprint can never disagree) and pinned against the published
``export_manifest.json`` byte totals. Also the per-rank footprint under TP and the
size of the reduced-depth fixtures of :mod:`rl_engine.models.vidu_s3.fixtures`.

Only sizes live here; no weights and no weight-derived values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from rl_engine.models.vidu_s3 import fingerprint as fp
from rl_engine.models.vidu_s3.loader import _partition_axis

GB = 10**9

# ``tensor_bytes`` / ``tensors`` of the released export manifests (RFC #1015 pins).
PINNED: dict[str, tuple[int, int]] = {
    "avatar-pro": (265_616_000_608, 823),
    "avatar-mini": (38_416_306_272, 614),
    "editing-pro": (250_069_296_224, 559),
    "editing-mini": (25_548_890_208, 395),
    "refiner-avatar": (16_747_240_736, 662),
    "refiner-editing": (8_471_063_840, 371),
}

# Components outside the backbones; sizes are measured on the local machine, never pinned here.
ENCODERS: tuple[dict[str, Any], ...] = (
    {"name": "text_encoder", "source": "hub:google/t5gemma-9b-9b-prefixlm-it", "tasks": "all"},
    {"name": "video_vae", "source": "hub:Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth", "tasks": "all"},
    {"name": "lightvae", "source": "snapshot:lightvae/decoder.safetensors", "tasks": "all"},
    {"name": "wav2vec", "source": "hub:facebook/wav2vec2-base-960h", "tasks": "avatar"},
    {"name": "audio_vae", "source": "snapshot:audio_vae", "tasks": "avatar"},
)


def _nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    return math.prod(shape) * torch.empty(0, dtype=dtype).element_size()


def spec_bytes(specs: Mapping[str, fp.Spec], tp: int = 1) -> int:
    """Per-rank bytes of a key->(shape, dtype) map; TP-partitioned tensors divide by ``tp``."""
    total = 0
    for key, (shape, dtype) in specs.items():
        assert shape is not None and dtype is not None
        n = _nbytes(shape, dtype)
        axis = _partition_axis(key)
        total += n // tp if axis is not None and tp > 1 else n
    return total


def backbone_bytes(name: str, tp: int = 1) -> int:
    return spec_bytes(fp.expected_keys(name), tp)


def capacity_table(tps: Sequence[int] = (1, 4, 8)) -> list[dict[str, Any]]:
    """One row per released checkpoint (backbones from specs, refiners from the pins)."""
    rows: list[dict[str, Any]] = []
    for name in fp.ALL_CHECKPOINTS:
        pinned_bytes, tensors = PINNED[name]
        row: dict[str, Any] = {
            "name": name,
            "precision": "int8" if name in fp.REFINERS else "bf16",
            "tensors": tensors,
            "bytes": pinned_bytes,
            "gb": round(pinned_bytes / GB, 1),
        }
        if name in fp.BACKBONES:
            specs = fp.expected_keys(name)
            row["derived_bytes"] = spec_bytes(specs)
            row["per_rank_gb"] = {tp: round(spec_bytes(specs, tp) / GB, 1) for tp in tps}
            moe = [k for k in specs if ".x_mlp.experts." in k]
            row["expert_bytes"] = sum(_nbytes(*specs[k]) for k in moe)  # type: ignore[arg-type]
        rows.append(row)
    return rows


def check_capacity() -> list[str]:
    """Violations between the derived byte counts and the pinned manifests (empty = consistent)."""
    bad = []
    for name in fp.BACKBONES:
        derived = backbone_bytes(name)
        if derived != PINNED[name][0]:
            bad.append(f"{name}: derived {derived} != pinned {PINNED[name][0]}")
        if len(fp.expected_keys(name)) != PINNED[name][1]:
            bad.append(f"{name}: derived key count != pinned {PINNED[name][1]}")
    return bad


def encoder_table(sizes: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """Encoder rows; ``sizes`` (component -> bytes, measured locally) fills ``gb``."""
    sizes = sizes or {}
    return [
        (
            {**e, "bytes": sizes.get(e["name"]), "gb": round(sizes[e["name"]] / GB, 2)}
            if e["name"] in sizes
            else {**e, "bytes": None, "gb": None}
        )
        for e in ENCODERS
    ]


def fixture_bytes(variant: str, layer_ids: Sequence[int]) -> int:
    """Bytes of the blocks plus the embed / final / timestep globals a fixture loads."""
    specs = fp.expected_keys(variant)
    keep = tuple(f"vidu_blocks.{i}." for i in layer_ids)
    glob = ("patch_embed", "final_layer", "timestep_embed")
    return sum(
        _nbytes(*v)  # type: ignore[arg-type]
        for k, v in specs.items()
        if k.startswith(keep) or k.split(".")[0] in glob
    )
