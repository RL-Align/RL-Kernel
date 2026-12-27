# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Load frozen Avatar 1.6 distillation factors without modifying the base DiT."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .base_weight_loader import KEY_MAP
from .checkpoint_identity import ADAPTER_PATHS, verify_component

# Number of independent rank-128 up projections behind each packed down projection.
_SPLITS = {
    "attn.qkv": 3,
    "attn.proj": 1,
    "cross_attn.q_linear": 1,
    "cross_attn.kv_linear": 2,
    "ffn.w1": 1,
    "ffn.w2": 1,
    "ffn.w3": 1,
}
DISTILL_TARGETS = {
    f"{prefix}.{name}": splits
    for prefix in KEY_MAP["dit"].values()
    if prefix.startswith("dit.blocks.")
    for name, splits in _SPLITS.items()
}

# factor_digest after conversion of the two pinned Avatar releases.
FACTOR_DIGESTS = {
    "dmd": "712c5189691f1bf75bf052b4b558cde444b4900635964bb3372883a88a8f5ec6",
    "opsd": "0a4250e7c99c28436cdb8ef2a78224ba89b8c0e50df218d93ae9218110ff3b8d",
}


@dataclass(frozen=True)
class DistillFactors:
    down: torch.Tensor
    up: tuple[torch.Tensor, ...]
    rank = 128
    alpha = 64

    def to(self, device: torch.device | str) -> "DistillFactors":
        """Move all projection weights once before denoising."""
        return DistillFactors(
            self.down.to(device=device), tuple(w.to(device=device) for w in self.up)
        )

    def delta(self, x: torch.Tensor, *, multiplier: float = 1.0) -> torch.Tensor:
        """Apply the phase multiplier before the released alpha scale."""
        hidden = F.linear(x.to(self.down.dtype), self.down).chunk(len(self.up), dim=-1)
        parts = [F.linear(h, w) for h, w in zip(hidden, self.up, strict=True)]
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        out = out.to(x.dtype)
        if multiplier != 1.0:
            out = out * multiplier
        return out * (self.alpha / self.rank)


def _read_target(state, name, weight, splits):
    prefix = ("lora." + name.removeprefix("dit.")).replace(".", "___lorahyphen___")

    def take(suffix, shape):
        key = f"{prefix}.{suffix}"
        tensor = state.pop(key, None)
        if tensor is None or tensor.dtype != torch.float32 or tensor.shape != shape:
            raise ValueError(f"missing or invalid factor: {key}")
        return tensor

    rank = DistillFactors.rank
    if take("alpha_scale", ()).item() != DistillFactors.alpha / rank:
        raise ValueError(f"wrong alpha for {name}")
    out_features, in_features = weight.shape
    if out_features % splits:
        raise ValueError(f"cannot split output of {name}")
    down = take("lora_down.weight", (rank * splits, in_features))
    keys = (
        ["lora_up.weight"] if splits == 1 else [f"lora_up.blocks.{i}.weight" for i in range(splits)]
    )
    up = tuple(take(key, (out_features // splits, rank)).bfloat16() for key in keys)
    return DistillFactors(down.bfloat16(), up)


def load_distill_adapter(
    root: Path, role: str, base: Mapping[str, torch.Tensor]
) -> dict[str, DistillFactors]:
    """Resolve every released projection against the verified row 09 inventory."""
    if role not in ADAPTER_PATHS:
        raise ValueError("expected dmd or opsd")
    (path,) = verify_component(root, role)
    state = load_file(path, device="cpu")
    factors = {}
    for name, splits in DISTILL_TARGETS.items():
        weight = base.get(f"{name}.weight")
        if weight is None:
            raise ValueError(f"missing base target: {name}")
        factors[name] = _read_target(state, name, weight, splits)
    if state:
        raise ValueError(f"unexpected factor: {next(iter(state))}")
    return factors


def factor_digest(factors: Mapping[str, DistillFactors]) -> str:
    """SHA-256 of sorted targets with the down tensor followed by ordered BF16 up blocks."""
    if factors.keys() != DISTILL_TARGETS.keys():
        raise ValueError("expected the complete set of distillation targets")
    digest = hashlib.sha256()
    for name in sorted(factors):
        item = factors[name]
        tensors = (item.down, *item.up)
        spec = [(str(t.dtype), tuple(t.shape)) for t in tensors]
        digest.update(json.dumps([name, item.rank, item.alpha, spec]).encode())
        for tensor in tensors:
            digest.update(memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()))
    return digest.hexdigest()
