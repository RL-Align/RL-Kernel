# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Header-only synthetic Vidu S3 snapshots for the fingerprint tests (no tensor data)."""

from __future__ import annotations

import json
import math
import pathlib
import struct

import torch

from rl_engine.models.vidu_s3 import fingerprint as fp
from rl_engine.models.vidu_s3.loader import _partition_axis

_ST = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int8: "I8"}


def stored_shape(name: str, shape: tuple[int, ...]) -> list[int]:
    """Released layout: TP4-partitioned tensors carry a leading ``[4]`` axis."""
    axis = _partition_axis(name)
    if axis is None:
        return list(shape)
    s = list(shape)
    s[axis] //= fp.TP
    return [fp.TP, *s]


def write_snapshot(
    root: pathlib.Path, name: str, *, shards: int = 2, headers: bool = True
) -> pathlib.Path:
    """Write config, index, manifest and (header-only) shards of ``name`` under ``root``."""
    d = fp.checkpoint_dir(root, name)
    d.mkdir(parents=True, exist_ok=True)
    specs = fp.expected_keys(name)
    keys = sorted(specs)
    weight_map, hdrs, offs = {}, [{} for _ in range(shards)], [0] * shards
    total = 0
    for i, k in enumerate(keys):
        s = i % shards
        shape, dtype = specs[k]
        if shape is None:  # refiner: shapes not pinned; any int8-like record will do
            shape, dtype = (4,), torch.int8
            n = 4
            st = list(shape)
        else:
            n = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
            st = stored_shape(k, shape) if name.endswith("pro") else list(shape)
        hdrs[s][k] = {
            "dtype": _ST[dtype],
            "shape": st,
            "data_offsets": [offs[s], offs[s] + n],
        }
        offs[s] += n
        total += n
        weight_map[k] = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
    if headers:
        for s in range(shards):
            blob = json.dumps(hdrs[s]).encode()
            (d / f"model-{s + 1:05d}-of-{shards:05d}.safetensors").write_bytes(
                struct.pack("<Q", len(blob)) + blob
            )
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    (d / "config.json").write_text(json.dumps(fp.expected_config(name)))
    man: dict = {
        "task": fp.expected_config(name)["task"],
        "gemm_backend": fp.expected_config(name)["gemm_backend"],
        "tensors": len(weight_map),
        "tensor_bytes": total,
    }
    if name in fp.BACKBONES:
        man["kind"] = "pro" if name.endswith("pro") else "mini"
        man["dropped_source_keys"] = (
            list(fp.DROPPED_FINAL_KEYS) if name.startswith("avatar") else []
        )
    (d / "export_manifest.json").write_text(json.dumps(man))
    return d
