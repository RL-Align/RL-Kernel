# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Adapters of Kandinsky 6.0 Lite as safetensors files (RFC #1209 row 29).

A file holds the FP32 factors and their ``AdapterProvenance``. That is one metadata entry, because
safetensors writes several in random order and the bytes of the file would not repeat.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from rl_engine.models.kandinsky.evidence import AdapterProvenance, tensor_digest
from rl_engine.models.kandinsky.lora_target_map import LoRALinear, add_lora


def _make_provenance(
    factors: Mapping[str, torch.Tensor], rank: int, alpha: float, base_digest: str
) -> AdapterProvenance:
    """The digest covers the base, the settings and every factor."""
    settings: dict[str, Any] = {
        "base_digest": base_digest,
        "rank": rank,
        "alpha": float(alpha),
        "scale": alpha / rank,
        "merge_mode": "unmerged",
        "target_modules": sorted({name.rpartition(".lora_")[0] for name in factors}),
    }
    digests = {name: tensor_digest(factor, layout="OI") for name, factor in factors.items()}
    content = json.dumps([settings, digests], sort_keys=True).encode()
    return AdapterProvenance.lora(**settings, adapter_digest=hashlib.sha256(content).hexdigest())


def save_lora(
    state: Mapping[str, torch.Tensor], path: Path, rank: int, alpha: float, base_digest: str
) -> AdapterProvenance:
    """Write the factors in ``state``, the state dict of a model that was trained on this base."""
    factors = {name: p.cpu() for name, p in state.items() if ".lora_" in name}
    adapter = _make_provenance(factors, rank, alpha, base_digest)
    save_file(factors, path, metadata={"adapter": json.dumps(adapter.to_dict())})
    return adapter


def load_lora(
    model: nn.Module, targets: list[str], path: Path, base_digest: str
) -> AdapterProvenance:
    """Add the adapter in ``path`` to a model on this base."""
    with safe_open(path, "pt") as file:
        settings = json.loads(file.metadata()["adapter"])
        adapter = AdapterProvenance.from_dict(settings)
        if adapter.base_digest != base_digest:
            raise ValueError(f"{path.name} was trained on {adapter.base_digest}, not {base_digest}")
        add_lora(model, targets, settings["rank"], settings["alpha"])
        factors = {name: p for name, p in model.named_parameters() if ".lora_" in name}
        if names := sorted(factors.keys() ^ file.keys()):
            raise ValueError(f"{path.name} has missing or extra factors: {names[:3]}")
        model.load_state_dict({name: file.get_tensor(name) for name in factors}, strict=False)
    if _make_provenance(factors, settings["rank"], settings["alpha"], base_digest) != adapter:
        raise ValueError(f"{path.name} differs from the export")
    return adapter


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Add each update to its base weight in FP32, round the sum and remove the adapter."""
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            weight = layer.base.weight
            weight.copy_(weight + layer.lora_b.weight @ layer.lora_a.weight * layer.scale)
            path, _, child = name.rpartition(".")
            setattr(model.get_submodule(path), child, layer.base)
