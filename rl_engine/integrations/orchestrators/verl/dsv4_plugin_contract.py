# SPDX-License-Identifier: Apache-2.0
"""Small, CPU-safe contract helpers for DSV4 ROCm Plugin weight transfer."""

import hashlib
import json

import torch

METADATA_KEY = "__rlk_dsv4_weight_sync_metadata_v1__"
METADATA_SCHEMA_VERSION = 1


def tensor_sha256(value: torch.Tensor) -> str:
    if not isinstance(value, torch.Tensor):
        raise TypeError("weight payload must be a torch.Tensor")
    raw = value.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def build_weight_sync_metadata(weight_version: int, weights: dict[str, torch.Tensor]) -> dict:
    if type(weight_version) is not int or weight_version < 0:
        raise ValueError("weight_version must be a non-negative integer")
    if not weights:
        raise ValueError("refusing to publish an empty DSV4 trainable-weight update")
    manifest = {}
    for name, value in sorted(weights.items()):
        if not isinstance(name, str) or not name or name == METADATA_KEY:
            raise ValueError(f"invalid DSV4 weight name: {name!r}")
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name}: expected a tensor")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name}: refusing to publish non-finite trainable weights")
        manifest[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": tensor_sha256(value),
        }
    return {
        "schema_version": METADATA_SCHEMA_VERSION,
        "weight_version": weight_version,
        "manifest": manifest,
    }


def encode_weight_sync_metadata(metadata: dict, device) -> torch.Tensor:
    validate_weight_sync_metadata(metadata)
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(payload), dtype=torch.uint8, device=device)


def decode_weight_sync_metadata(value: torch.Tensor) -> dict:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
        raise ValueError("DSV4 IPC metadata must be a one-dimensional uint8 tensor")
    try:
        metadata = json.loads(bytes(value.detach().cpu().tolist()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid DSV4 IPC metadata payload") from exc
    validate_weight_sync_metadata(metadata)
    return metadata


def validate_weight_sync_metadata(metadata: dict) -> None:
    if not isinstance(metadata, dict) or metadata.get("schema_version") != METADATA_SCHEMA_VERSION:
        raise ValueError("unsupported DSV4 weight-sync metadata schema")
    version = metadata.get("weight_version")
    if type(version) is not int or version < 0:
        raise ValueError("invalid DSV4 weight version")
    manifest = metadata.get("manifest")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("DSV4 weight-sync manifest must be non-empty")
    for name, entry in manifest.items():
        if not isinstance(name, str) or not name or name == METADATA_KEY:
            raise ValueError(f"invalid DSV4 manifest key: {name!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"{name}: invalid manifest entry")
        shape = entry.get("shape")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"{name}: invalid tensor shape")
        if not isinstance(entry.get("dtype"), str) or not entry["dtype"].startswith("torch."):
            raise ValueError(f"{name}: invalid tensor dtype")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"{name}: invalid SHA256")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid SHA256") from exc


def validate_weight_against_manifest(name: str, value: torch.Tensor, entry: dict) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name}: received value is not a tensor")
    if list(value.shape) != entry["shape"]:
        raise ValueError(f"{name}: received shape differs from the actor manifest")
    if str(value.dtype) != entry["dtype"]:
        raise ValueError(f"{name}: received dtype differs from the actor manifest")
    if tensor_sha256(value) != entry["sha256"]:
        raise ValueError(f"{name}: received bytes differ from the actor manifest")
