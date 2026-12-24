# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA adapters of SANA-Video 2.5 in upstream's file format (RFC #1177 row 26).

Mirrors ``save_lora`` in ``train_video_scripts/train_sana_video25.py`` and ``merge_lora`` in
``diffusion/model/nets/sana_video25.py`` at NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6.
Next to the safetensors file, a JSON manifest names the base and the digest of every factor.

The unmerged and the merged model round at different points, as upstream:

- The forward of ``LoRALinear`` rounds the FP32 factors to the dtype of its input.
- ``merge_lora`` multiplies the FP32 factors, rounds the update to the dtype of the base weight and
  adds it there, which rounds a second time.
"""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from rl_engine.models.sana_video25.base_weight_loader import load_weights
from rl_engine.models.sana_video25.evidence import ArtifactRef, tensor_digest
from rl_engine.models.sana_video25.lora_target_map import LoRALinear, add_lora


def _inventory(metadata: Mapping[str, str], factors: Mapping[str, torch.Tensor]) -> dict[str, str]:
    """Rank, alpha and the digest of each factor over its dtype, shape and bytes."""
    return {**metadata, **{name: tensor_digest(factor) for name, factor in factors.items()}}


def save_lora(
    state: Mapping[str, torch.Tensor], path: Path, rank: int, alpha: float, base: ArtifactRef
) -> None:
    """Write the factors in ``state``, the state dict of a model that was trained on ``base``."""
    factors = {name: p for name, p in state.items() if ".lora_" in name}
    metadata = {"rank": str(rank), "alpha": str(float(alpha))}
    save_file(factors, path, metadata=metadata)
    manifest = {"base": base.to_dict(), "adapter": _inventory(metadata, factors)}
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=1))


def load_lora(
    model: nn.Module, targets: Iterable[str], path: Path, base: ArtifactRef
) -> tuple[int, float]:
    """Add the adapter in ``path`` to a model on ``base`` and return its rank and alpha."""
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    if manifest["base"] != base.to_dict():
        raise ValueError(f"{path.name} was trained on {manifest['base']}, not on {base}")
    with safe_open(path, "pt") as file:
        metadata = file.metadata()
    rank, alpha = int(metadata["rank"]), float(metadata["alpha"])
    add_lora(model, targets, rank, alpha)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters() if ".lora_" in name}
    factors = load_weights(path, shapes, torch.float32)
    if changed := manifest["adapter"].items() ^ _inventory(metadata, factors).items():
        names = sorted({name for name, _ in changed})[:3]
        raise ValueError(f"{path.name}: {names} differ from the manifest")
    model.load_state_dict(factors, strict=False)
    return rank, alpha


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Add the updates to the base weights and remove the adapter. Upstream does so on the CPU."""
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            weight = layer.base.weight
            weight += (layer.lora_b.weight @ layer.lora_a.weight * layer.scale).to(weight.dtype)
            path, _, child = name.rpartition(".")
            setattr(model.get_submodule(path), child, layer.base)
