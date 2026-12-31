# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""JSON reports and digest-checked tensor shards for validation."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TensorSpecs = Mapping[str, tuple[tuple[int, ...], torch.dtype]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: object) -> None:
    """Publish a complete, finite JSON report by replacing its previous version."""
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "report.tmp"
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def save_shard(
    path: Path, tensors: Mapping[str, torch.Tensor], *, metadata: dict[str, str] | None = None
) -> str:
    """Save independent contiguous tensors, including views sharing gradient storage."""
    values = {
        k: v.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        for k, v in tensors.items()
    }
    save_file(values, path, metadata=metadata)
    return sha256_file(path)


def open_shard(path: Path, digest: str, device: str = "cpu") -> safe_open:
    """Verify the file before opening it for tensor-at-a-time reads."""
    if sha256_file(path) != digest:
        raise ValueError(f"shard digest mismatch: {path}")
    return safe_open(path, framework="pt", device=device)


def load_shard(path: Path, digest: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    with open_shard(path, digest, device) as shard:
        return {name: shard.get_tensor(name) for name in shard.keys()}


def check_tensor(
    name: str, tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    if tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(
            f"{name}: expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}"
        )


def check_tensors(tensors: Mapping[str, torch.Tensor], specs: TensorSpecs) -> None:
    """Verify exact key coverage, shapes and dtypes against a model's tensor contract."""
    if mismatch := tensors.keys() ^ specs.keys():
        raise ValueError(f"unexpected or missing tensors: {sorted(mismatch)}")
    for name, (shape, dtype) in specs.items():
        check_tensor(name, tensors[name], shape, dtype)
