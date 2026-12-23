# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Verify the two pinned LongCat-Video-Avatar 1.6 snapshots before loading weights.

checkpoint.json uses SHA-256 of resolved files (LFS object IDs for large files).
Each safetensors layout hashes the sorted JSON map of tensor names to [dtype, shape].
"""

import hashlib
import json
from pathlib import Path

from safetensors import safe_open

CHECKPOINT = json.loads(Path(__file__).with_name("checkpoint.json").read_text(encoding="utf-8"))
ADAPTER_PATHS = {"dmd": "loraA/lora.safetensors", "opsd": "loraB/lora.safetensors"}
COMPONENTS = {
    "dit": ("avatar", "base_model/"),
    "whisper": ("avatar", "whisper-large-v3/"),
    "scheduler": ("avatar", "scheduler/"),
    "dmd": ("avatar", ADAPTER_PATHS["dmd"]),
    "opsd": ("avatar", ADAPTER_PATHS["opsd"]),
    "text_encoder": ("video", "text_encoder/"),
    "tokenizer": ("video", "tokenizer/"),
    "vae": ("video", "vae/"),
}


def _layout_sha256(path: Path) -> str:
    with safe_open(path, framework="pt", device="cpu") as weights:
        layout = {}
        for name in weights.keys():
            tensor = weights.get_slice(name)
            layout[name] = (tensor.get_dtype(), tensor.get_shape())
    encoded = json.dumps(layout, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_snapshot(root: Path, files: dict[str, dict[str, str]]) -> None:
    for name, expected in files.items():
        path = root / name
        if path.suffix == ".safetensors" and _layout_sha256(path) != expected["layout_sha256"]:
            raise ValueError(f"{name}: tensor layout mismatch")
        if _file_sha256(path) != expected["sha256"]:
            raise ValueError(f"{name}: SHA-256 mismatch")


def verify_checkpoint(avatar_root: Path, video_root: Path) -> None:
    """Check Avatar DiT, DMD/OPSD, scheduler and Whisper plus Video UMT5, tokenizer and VAE."""
    _verify_snapshot(avatar_root, CHECKPOINT["avatar"]["files"])
    _verify_snapshot(video_root, CHECKPOINT["video"]["files"])


def verify_component(root: Path, component: str) -> tuple[Path, ...]:
    """Verify one component in its own snapshot and return only its pinned paths."""
    snapshot, prefix = COMPONENTS[component]
    files = CHECKPOINT[snapshot]["files"]
    selected = {name: pin for name, pin in files.items() if name.startswith(prefix)}
    if not selected:
        raise ValueError(f"no pinned files for {component}")
    _verify_snapshot(root, selected)
    return tuple(root / name for name in selected)
