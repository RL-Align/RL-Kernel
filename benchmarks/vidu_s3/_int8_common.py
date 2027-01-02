# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared by the row 22 INT8 scripts: the released kernels, exports and recorded activations.

The released sources and weights are read-only inputs given on the command line; nothing from them
is copied into the repository or into a report (reports carry names, shapes, counts and errors).
"""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types
from collections.abc import Iterator

import torch
from safetensors import safe_open

EXPORTS = {
    "avatar-mini": "avatar-mini/backbone/quantized",
    "editing-mini": "editing-mini/backbone/quantized",
    "refiner-avatar": "refiner/avatar/quantized",
    "refiner-editing": "refiner/editing/quantized",
}


def released_ops(upstream: str | pathlib.Path, name: str = "int8"):
    """``engine.transformer.triton_ops.<name>`` without importing the engine around it."""
    alias = "vidu_released_triton_ops"
    if alias not in sys.modules:
        package = types.ModuleType(alias)
        package.__path__ = [str(pathlib.Path(upstream) / "engine/transformer/triton_ops")]
        sys.modules[alias] = package
    return importlib.import_module(f"{alias}.{name}")


class Export:
    """One exported model directory, tensors by name."""

    def __init__(self, directory: str | pathlib.Path):
        self.dir = pathlib.Path(directory)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text())
        self.files: dict[str, str] = index["weight_map"]
        self._open: dict[str, object] = {}

    def get(self, key: str, device: str = "cuda") -> torch.Tensor:
        name = self.files[key]
        if name not in self._open:
            self._open[name] = safe_open(self.dir / name, "pt")
        return self._open[name].get_tensor(key).to(device)  # type: ignore[attr-defined]

    def int8_layers(self) -> list[str]:
        end = ".weight_scale"
        return sorted(k[: -len(end)] for k in self.files if k.endswith(end))

    def int8(self, layer: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get(layer + ".weight"), self.get(layer + ".weight_scale")


def stream_of(layer: str) -> str:
    """``vidu_blocks.3.self_attention.x_qkv`` -> ``x_qkv``; ``...a_mlp.linear_fc1`` -> ``a_fc1``."""
    head, last = layer.split(".")[-2:]
    return head.replace("mlp", "") + last.replace("linear_", "") if "mlp" in head else last


def recorded(directory: str | pathlib.Path, role: str) -> Iterator[tuple[str, dict]]:
    """Calls saved by ``row22_int8_record.py`` for ``role`` (``backbone`` or ``refiner``)."""
    for path in sorted(pathlib.Path(directory).glob("*.pt")):
        call = torch.load(path, map_location="cpu", weights_only=True)
        if call["role"] == role:
            yield path.stem, call
