# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Load verified CPU weights without constructing the model or fusing adapters."""

from pathlib import Path

import torch
from safetensors import safe_open

from .checkpoint_identity import verify_component

# Preserve leaf names (including packed QKV) for the adapter target map.
KEY_MAP = {
    "dit": {
        "x_embedder": "dit.x_embedder",
        "t_embedder": "dit.t_embedder",
        "y_embedder": "dit.y_embedder",
        "audio_proj": "dit.audio_proj",
        "final_layer": "dit.final_layer",
        **{f"blocks.{i}": f"dit.blocks.{i}" for i in range(48)},
    },
    "vae": {
        "encoder": "vae.encoder",
        "decoder": "vae.decoder",
        "quant_conv": "vae.quant_conv",
        "post_quant_conv": "vae.post_quant_conv",
    },
    "text_encoder": {"shared": "text_encoder.shared", "encoder": "text_encoder.encoder"},
    "whisper": {"model.encoder": "whisper.encoder"},
}


def native_key(component: str, key: str) -> str | None:
    """Keep only the Whisper encoder from the combined encoder/decoder file."""
    if component == "whisper" and key.startswith("model.decoder."):
        return None
    prefix, _, leaf = key.partition(".")
    if prefix in ("blocks", "model"):
        group, _, leaf = leaf.partition(".")
        prefix = f"{prefix}.{group}"
    return f"{KEY_MAP[component][prefix]}.{leaf}"


def _read_shard(path: Path, component: str, weights: dict[str, torch.Tensor]) -> None:
    dtype = torch.float32 if component == "whisper" else torch.bfloat16
    with safe_open(path, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            name = native_key(component, key)
            if name is None:
                continue
            if name in weights:
                raise ValueError(f"duplicate weight: {name}")
            weights[name] = shard.get_tensor(key).to(dtype)


def load_base_weights(root: Path, component: str) -> dict[str, torch.Tensor]:
    """Verify all pinned layouts and file digests before reading the first tensor."""
    if component not in KEY_MAP:
        raise ValueError(f"not a base weight component: {component}")
    weights = {}
    for path in verify_component(root, component):
        if path.suffix == ".safetensors":
            _read_shard(path, component, weights)
    return weights
