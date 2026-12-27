# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
# Adapted from Kandinsky row 29 by abinzzz (c097ae0e).
"""Round-trip the trainable Avatar adapter without merging either distillation phase."""

import hashlib
import json
import re
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .distill_adapter_loader import FACTOR_DIGESTS
from .lora_target_map import TRAINING_TARGETS, TrainingLoRA


def _check_layer(layer: TrainingLoRA) -> None:
    if (layer.rank, layer.alpha) != (TrainingLoRA.rank, TrainingLoRA.alpha):
        raise ValueError("wrong training rank or alpha")
    if layer.a.shape[:-1] != (layer.rank,) or layer.b.shape[1:] != (layer.rank,):
        raise ValueError("factor dimensions do not match the training rank")
    if any(p.is_meta or p.dtype != torch.float32 for p in (layer.a, layer.b)):
        raise ValueError("expected FP32 training factors on a non-meta device")


def _factors(adapters: Mapping[str, TrainingLoRA]) -> dict[str, torch.Tensor]:
    if adapters.keys() != set(TRAINING_TARGETS):
        raise ValueError("expected the complete training target map")
    factors = {}
    for name, layer in adapters.items():
        _check_layer(layer)
        factors[f"{name}.a"] = layer.a
        factors[f"{name}.b"] = layer.b
    return factors


def _metadata(factors, base_digest, distill_digests):
    if not re.fullmatch("[0-9a-f]{64}", base_digest) or distill_digests != FACTOR_DIGESTS:
        raise ValueError("invalid base or distillation identity")
    settings = {
        "base_digest": base_digest,
        "distill_digests": dict(distill_digests),
        "targets": TRAINING_TARGETS,
        "rank": TrainingLoRA.rank,
        "alpha": TrainingLoRA.alpha,
        "scale": TrainingLoRA.alpha / TrainingLoRA.rank,
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in sorted(factors):
        tensor = factors[name]
        if not tensor.isfinite().all():
            raise ValueError(f"non-finite training factor: {name}")
        digest.update(json.dumps([name, list(tensor.shape)]).encode())
        digest.update(memoryview(tensor.numpy()))
    settings["adapter_digest"] = digest.hexdigest()
    return settings["adapter_digest"], {"adapter": json.dumps(settings, sort_keys=True)}


@torch.no_grad()
def save_lora(
    adapters: Mapping[str, TrainingLoRA],
    path: Path,
    base_digest: str,
    distill_digests: Mapping[str, str],
) -> str:
    """Store only FP32 master factors. One metadata entry keeps the file deterministic."""
    factors = {k: p.detach().cpu().contiguous() for k, p in _factors(adapters).items()}
    digest, metadata = _metadata(factors, base_digest, distill_digests)
    save_file(factors, path, metadata=metadata)
    return digest


@torch.no_grad()
def load_lora(
    adapters: Mapping[str, TrainingLoRA],
    path: Path,
    base_digest: str,
    distill_digests: Mapping[str, str],
) -> str:
    """Validate the entire export against the destination before changing any parameter."""
    params = _factors(adapters)
    # Adjacent slices of a flat parameter are fine. Overlapping writes lose a factor.
    if any(not p.is_contiguous() for p in params.values()):
        raise ValueError("expected contiguous training factors for reload")
    ranges = sorted((str(p.device), p.data_ptr(), p.nbytes) for p in params.values())
    for (device, start, size), (other, next_start, _) in pairwise(ranges):
        if device == other and start + size > next_start:
            raise ValueError("shared training factors cannot be restored independently")
    with safe_open(path, framework="pt", device="cpu") as file:
        if set(file.keys()) != params.keys():
            raise ValueError("missing or extra training factors")
        factors = {key: file.get_tensor(key) for key in params}
        for name, p in params.items():
            tensor = factors[name]
            if tensor.shape != p.shape or tensor.dtype != p.dtype:
                raise ValueError(f"wrong factor shape or dtype for {name}")
        digest, expected = _metadata(factors, base_digest, distill_digests)
        if file.metadata() != expected:
            raise ValueError("adapter identity, settings or factor digest mismatch")
        for name, p in params.items():
            p.copy_(factors[name])
    return digest


@torch.no_grad()
def merge_lora(weight: torch.Tensor, adapter: TrainingLoRA) -> torch.Tensor:
    """Return a fresh base projection. The caller still applies DMD or OPSD on the same input."""
    _check_layer(adapter)
    with torch.autocast(weight.device.type, enabled=False):
        delta = (adapter.b @ adapter.a) * (adapter.alpha / adapter.rank)
        if weight.shape != delta.shape:
            raise ValueError("training adapter does not match the base projection")
        return (weight.float() + delta).to(weight.dtype)
