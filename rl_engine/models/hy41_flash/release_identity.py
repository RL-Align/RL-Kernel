# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Offline validation of the original Hy4.1-flash release files.

The BF16 Hugging Face and ModelScope snapshots share the same required file
digests. INT4 has its own index and inventory. Shard hashes are SHA-256 of
the published LFS payloads, not Git blob IDs or hashes of pointer files.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_INDEX = "model.safetensors.index.json"


@dataclass(frozen=True)
class ReleaseIdentity:
    variant: str
    repository: str
    revision: str
    tensor_count: int
    shard_count: int
    verified_shards: int


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint index key: {key}")
        result[key] = value
    return result


def _manifest(variant: str) -> dict:
    if variant not in ("bf16", "int4"):
        raise ValueError(f"unknown Hy4.1-flash variant: {variant}")
    path = Path(__file__).with_name(f"{variant}.json")
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _check_file(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    if (actual := digest.hexdigest()) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}, got {actual}, expected {expected}")


def validate_release(
    directory: str | Path,
    *,
    variant: Literal["bf16", "int4"],
    repository: str,
    revision: str,
    verification: Literal["metadata", "full"],
) -> ReleaseIdentity:
    """Check declared provenance and exact release bytes against bundled pins.

    Metadata mode checks all required sidecars including the original index.
    Full mode also streams every declared shard before returning. The caller
    supplies provenance because local files alone cannot identify their host.
    """
    if verification not in ("metadata", "full"):
        raise ValueError(f"unknown verification mode: {verification}")
    manifest = _manifest(variant)
    revisions = manifest["revisions"]
    if repository not in revisions or revisions[repository] != revision:
        raise ValueError(f"unexpected {variant} repository or revision: {repository}@{revision}")

    root = Path(directory)
    shards = manifest["shards"]
    sidecars = manifest["sidecars"]
    raw = (root / _INDEX).read_bytes()
    index = json.loads(raw, object_pairs_hook=_unique_object)
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or len(weights) != manifest["tensor_count"]:
        raise ValueError("unexpected checkpoint weight_map or tensor count")
    if any(not isinstance(name, str) for name in weights.values()):
        raise ValueError("invalid checkpoint shard name")
    counts = Counter(weights.values())
    if counts != {name: pin["tensor_count"] for name, pin in shards.items()}:
        raise ValueError("checkpoint shard inventory mismatch")
    # Counts and shard names survive a swap of two tensor assignments.
    if hashlib.sha256(raw).hexdigest() != sidecars[_INDEX]:
        raise ValueError(f"SHA-256 mismatch: {_INDEX}")
    for name, digest in sidecars.items():
        if name != _INDEX:
            _check_file(root / name, digest)

    verified = 0
    if verification == "full":
        # Catch missing or truncated late shards before streaming hundreds of GB.
        for name, descriptor in shards.items():
            path = root / name
            if path.stat().st_size != descriptor["size"]:
                raise ValueError(f"shard size mismatch: {name}")
        for name, descriptor in shards.items():
            _check_file(root / name, descriptor["sha256"])
            verified += 1
    return ReleaseIdentity(variant, repository, revision, len(weights), len(shards), verified)
