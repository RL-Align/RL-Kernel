# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical BF16 tensor digest for Wan transformer weights."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from rl_engine.moe.contract import tensor_sha256


def _line(name: str, tensor: torch.Tensor) -> bytes:
    bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return f"{name} {bf16.dtype}{list(bf16.shape)} {tensor_sha256(bf16)}\n".encode()


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """SHA-256 over sorted tensor lines; matches #1435 ``weights_digest``."""

    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(_line(name, weights[name]))
    return digest.hexdigest()


def weights_digest_from_shards(paths: Iterable[Path | str]) -> str:
    """Stream shard tensors one at a time, converting each to BF16."""

    from safetensors import safe_open

    rows: dict[str, bytes] = {}
    for path in sorted(Path(path) for path in paths):
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if name in rows:
                    raise ValueError(f"duplicate tensor {name!r} in {path}")
                rows[name] = _line(name, shard.get_tensor(name))
    digest = hashlib.sha256()
    for name in sorted(rows):
        digest.update(rows[name])
    return digest.hexdigest()
