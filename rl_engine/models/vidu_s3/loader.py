# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Read one Vidu S3 block from a local BF16 checkpoint (RFC #1015 fixtures).

The released Pro BF16 backbones are stored pre-sharded for TP4: a column- or
row-parallel tensor has an extra leading ``[tp]`` axis holding each rank's
slice (``x_qkv`` is ``[4, 3072, 4096]``, expert ``fc1`` is
``[4, 256, 4096, 480]``). :func:`load_block` rebuilds the logical single-device
tensor by concatenating the rank slices along the partitioned axis, which is
exactly the layout the released ``load_weights`` slices from.

Weights stay on the caller's machine; nothing here writes tensors anywhere.
"""

from __future__ import annotations

import json
import pathlib

import torch
from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Config


def _partition_axis(name: str) -> int | None:
    """Logical axis a TP shard splits, or ``None`` if the tensor is replicated."""
    if name.endswith("experts.linear_fc1.weight"):
        return 2  # [E, in, out]: column = out
    if name.endswith("experts.linear_fc2.weight"):
        return 1  # [E, in, out]: row = in
    column = ("_qkv.weight", "linear_fc1.weight", "router.proj.weight")
    row = ("a_proj.weight", "c_proj.weight", "linear_fc2.weight", "router.gate.weight")
    if name.endswith(column):
        return 0  # Linear [out, in]
    if name.endswith(row):
        return 1
    return None


def unshard(name: str, stored: Tensor, expected: tuple[int, ...]) -> Tensor:
    """Concatenate ``[tp, *slice]`` into the logical ``expected`` shape."""
    if tuple(stored.shape) == expected:
        return stored
    axis = _partition_axis(name)
    if axis is None or stored.ndim != len(expected) + 1:
        raise ValueError(f"{name}: stored {tuple(stored.shape)} cannot map to {expected}")
    full = torch.cat(list(stored.unbind(0)), dim=axis)
    if tuple(full.shape) != expected:
        raise ValueError(f"{name}: unsharded {tuple(full.shape)} != expected {expected}")
    return full


def load_block(
    checkpoint_dir: str | pathlib.Path,
    cfg: ViduS3Config,
    layer: int,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    """Block ``layer`` keyed relative to ``vidu_blocks.<layer>.``; fails closed on mismatch."""
    from safetensors import safe_open

    from rl_engine.reference.vidu_s3.block import block_weight_shapes

    root = pathlib.Path(checkpoint_dir)
    weight_map: dict[str, str] = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = f"vidu_blocks.{layer}."
    shapes = block_weight_shapes(cfg, layer)
    present = {k[len(prefix) :]: f for k, f in weight_map.items() if k.startswith(prefix)}
    missing = set(shapes) - set(present)
    extra = set(present) - set(shapes)
    if missing or extra:
        raise ValueError(f"layer {layer}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    out: dict[str, Tensor] = {}
    by_file: dict[str, list[str]] = {}
    for name, file in present.items():
        by_file.setdefault(file, []).append(name)
    for file, names in sorted(by_file.items()):
        with safe_open(str(root / file), framework="pt", device="cpu") as src:
            for name in names:
                shape, dtype = shapes[name]
                t = unshard(name, src.get_tensor(prefix + name), shape)
                if t.dtype != dtype:
                    raise ValueError(f"{name}: dtype {t.dtype} != {dtype}")
                out[name] = t.to(device)
    return out


def load_globals(
    checkpoint_dir: str | pathlib.Path, *, device: torch.device | str = "cpu"
) -> dict[str, Tensor]:
    """Embeddings, timestep MLP and final layer (never TP-sharded)."""
    from safetensors import safe_open

    root = pathlib.Path(checkpoint_dir)
    weight_map: dict[str, str] = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    wanted = [k for k in weight_map if not k.startswith("vidu_blocks.")]
    out: dict[str, Tensor] = {}
    for name in wanted:
        with safe_open(str(root / weight_map[name]), framework="pt", device="cpu") as src:
            out[name] = src.get_tensor(name).to(device)
    return out
