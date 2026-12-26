# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Adapters of LTX-2.5 in the file format of the official trainer (RFC #1208 row 28).

Reference: ``FlexibleStrategy``, ``CheckpointManager`` and ``LoRAFuser`` of Lightricks/LTX-2 at
c3a7efb18256cba2d76cc32f5b47811d7c9ad642. The tensors in their file are the factors, in BF16 by
default. Rank, alpha, the base and a digest of the factors are in a JSON file next to it.
"""

from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rl_engine.models.ltx.evidence import AdapterIdentity, TensorRecord
from rl_engine.models.ltx.lora_target_map import LoRALinear, add_lora
from rl_engine.validation.cross_config._execution import canonical_fingerprint

FACTOR_NAMES = {"lora_a": "lora_A", "lora_b": "lora_B"}


def _make_identity(
    factors: Mapping[str, torch.Tensor], rank: int, alpha: float, base_sha256: str
) -> AdapterIdentity:
    """The digest covers the name, dtype, shape and bits of every factor."""
    digests = {
        name: TensorRecord.capture(factor, name=name, layout="OI").sha256
        for name, factor in factors.items()
    }
    sha256 = canonical_fingerprint(digests)
    return AdapterIdentity(sha256, base_sha256, "unmerged", rank, float(alpha), alpha / rank)


def write_sidecar(path: Path, rank: int, alpha: float, base_sha256: str) -> None:
    """Describe the adapter in ``path``, which may come from the official trainer."""
    adapter = _make_identity(load_file(path), rank, alpha, base_sha256)
    path.with_suffix(".json").write_text(adapter.to_json())


def save_lora(
    state: Mapping[str, torch.Tensor],
    path: Path,
    rank: int,
    alpha: float,
    base_sha256: str,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Write the factors in ``state``, the state dict of a model with an adapter."""
    factors = {}
    for name, tensor in state.items():
        target, _, ours = name.removesuffix(".weight").rpartition(".")
        if ours in FACTOR_NAMES:
            key = f"diffusion_model.{target}.{FACTOR_NAMES[ours]}.weight"
            factors[key] = tensor.to("cpu", dtype).contiguous()
    save_file(factors, path)
    write_sidecar(path, rank, alpha, base_sha256)


def load_lora(
    model: nn.Module, targets: list[str], path: Path, base_sha256: str
) -> AdapterIdentity:
    """Add the adapter in ``path`` to a model on this base. Its factors become FP32."""
    adapter = AdapterIdentity.from_json(path.with_suffix(".json").read_text())
    factors = load_file(path)
    expected = _make_identity(factors, adapter.rank, adapter.alpha, base_sha256)
    if adapter != expected:
        raise ValueError(f"{path.name}: sidecar has {adapter}, expected {expected}")
    names = {
        f"diffusion_model.{target}.{theirs}.weight": f"{target}.{ours}.weight"
        for target in targets
        for ours, theirs in FACTOR_NAMES.items()
    }
    if wrong := sorted(names.keys() ^ factors):
        raise ValueError(f"{path.name} has missing or extra factors: {wrong[:3]}")
    add_lora(model, targets, adapter.rank, adapter.alpha)
    model.load_state_dict({names[key]: factor for key, factor in factors.items()}, strict=False)
    return adapter


@torch.no_grad()
def fuse_lora(model: nn.Module) -> None:
    """Add each delta to its base weight in BF16, as the official loader does, and drop the adapter.

    The loader's ``strength`` has to be alpha / rank, because its file does not hold alpha.
    """
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            a, b = layer.lora_a.weight.bfloat16(), layer.lora_b.weight.bfloat16()
            weight = layer.base.weight
            weight.copy_(weight.bfloat16() + (b * layer.scale) @ a)
            path, _, child = name.rpartition(".")
            setattr(model.get_submodule(path), child, layer.base)
