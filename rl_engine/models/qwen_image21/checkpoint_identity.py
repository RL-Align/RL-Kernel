# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1, RFC #1475 row 01. ``weights_sha256`` covers the BF16 transformer.

P0 prompt token IDs come from the pinned Qwen3-VL processor and the Diffusers
Qwen-Image 2.1 prompt template.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from rl_engine.moe.contract import tensor_sha256

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
QI21 = json.loads(Path(__file__).with_name("qi21.json").read_bytes())


def tensor_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Name and shape of every tensor of a Qwen-Image 2.1 transformer."""
    width = config["num_attention_heads"] * config["attention_head_dim"]
    head = config["attention_head_dim"]
    ffn = int(width * config["mlp_ratio"])
    context = config["context_in_dim"]
    patch = config["patch_size"]
    in_channels = config["in_channels"]
    out_channels = config["out_channels"] or in_channels
    shapes = {
        "img_in.weight": (width, in_channels * patch * patch),
        "modulation.1.weight": (4 * width, width),
        "time_text_embed.timestep_embedder.linear_1.weight": (width, 256),
        "time_text_embed.timestep_embedder.linear_2.weight": (width, width),
        "txt_in.in_layer.weight": (width, context),
        "txt_in.out_layer.weight": (width, context),
        "txt_in.text_norm.weight": (context,),
        "norm_out.linear.weight": (width, width),
        "proj_out.weight": (out_channels, width),
    }
    layer = {
        "attn.norm_k.weight": (head,),
        "attn.norm_q.weight": (head,),
        "attn.to_k.weight": (width, width),
        "attn.to_out.0.weight": (width, width),
        "attn.to_q.weight": (width, width),
        "attn.to_v.weight": (width, width),
        "img_mlp.gate_layer.weight": (ffn, width),
        "img_mlp.out.weight": (width, ffn),
        "img_mlp.proj.weight": (ffn, width),
    }
    for index in range(config["num_layers"]):
        for name, shape in layer.items():
            shapes[f"transformer_blocks.{index}.{name}"] = shape
    return shapes


def schedule_for(
    height: int, width: int, scheduler: Mapping[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ten-step FlowMatchEuler sigma and timestep schedule of a square image.

    Every intermediate has an explicit dtype so NumPy 1 and NumPy 2 reproduce the
    stored table bit for bit; consumers must still use the stored values.
    """
    if height <= 0 or width <= 0 or height % 16 or width % 16:
        raise ValueError("height and width must be positive multiples of 16")
    if height != width:
        raise ValueError("schedule_for supports square images only")
    seq_len = (height // 16) * (width // 16)
    base, max_shift = scheduler["base_shift"], scheduler["max_shift"]
    base_len, max_len = scheduler["base_image_seq_len"], scheduler["max_image_seq_len"]
    slope = (max_shift - base) / (max_len - base_len)
    mu = seq_len * slope + base - slope * base_len
    raw = np.linspace(1.0, 1.0 / 10, 10).astype(np.float32)
    exp_mu = np.float32(math.exp(mu))
    unit = np.float32(1.0)
    shifted = (exp_mu / (exp_mu + (unit / raw - unit) ** unit)).astype(np.float32)
    one_minus = (unit - shifted).astype(np.float32)
    scale = np.float64(one_minus[-1]) / np.float64(1.0 - scheduler["shift_terminal"])
    stretched = (unit - one_minus / np.float32(scale)).astype(np.float32)
    sigmas = torch.from_numpy(stretched).to(dtype=torch.float32)
    sigmas = torch.cat((sigmas, torch.zeros(1, dtype=torch.float32)))
    return sigmas, sigmas[:-1] * 1000


def verify_headers(root: Path) -> None:
    """Compare the root configs, transformer index and both transformer headers."""
    for path, key in (
        ("transformer/config.json", "transformer"),
        ("scheduler/scheduler_config.json", "scheduler"),
        ("model_index.json", "model_index"),
    ):
        expected = RELEASE["architecture"][key]
        actual = json.loads((root / path).read_bytes())
        if actual != expected:
            fields = sorted(
                name
                for name in set(actual) | set(expected)
                if actual.get(name) != expected.get(name)
            )
            raise ValueError(f"{path}: config fields {', '.join(fields)} are not pinned")
    index = json.loads(
        (root / "transformer/diffusion_pytorch_model.safetensors.index.json").read_bytes()
    )
    shapes = tensor_shapes(RELEASE["architecture"]["transformer"])
    expected = {name: ("BF16", shape) for name, shape in shapes.items()}
    total = sum(2 * math.prod(shape) for shape in shapes.values())
    if index.get("metadata", {}).get("total_size") != total:
        raise ValueError(
            f"transformer index: total_size {index.get('metadata', {}).get('total_size')} "
            f"is not {total}"
        )
    if set(index["weight_map"]) != set(expected):
        missing = sorted(set(expected) - set(index["weight_map"]))[:3]
        unexpected = sorted(set(index["weight_map"]) - set(expected))[:3]
        raise ValueError(f"transformer index: missing {missing}, unexpected {unexpected}")
    shards = sorted(
        path
        for path in RELEASE["files"]
        if path.startswith("transformer/") and path.endswith(".safetensors")
    )
    found = {}
    for path in shards:
        with safe_open(root / path, "pt") as file:
            for name in file.keys():
                tensor = file.get_slice(name)
                found[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    if found != expected:
        missing = sorted(expected.items() - found.items())[:3]
        unexpected = sorted(found.items() - expected.items())[:3]
        raise ValueError(f"transformer: missing {missing}, unexpected {unexpected}")


def verify_snapshot(root: Path) -> None:
    """Check the headers, then size and SHA-256 of every pinned file."""
    verify_headers(root)
    for path, pin in RELEASE["files"].items():
        if (size := (root / path).stat().st_size) != pin["size"]:
            raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
        digest = hashlib.sha256()
        with (root / path).open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{path}: SHA-256 {sha256}, pinned {pin['sha256']}")


def parameter_dtype(name: str) -> torch.dtype:
    """The transformer is BF16; no transformer tensor is kept in FP32."""
    del name
    return torch.bfloat16


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor, for ``weights_sha256``."""
    lines = (f"{name} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for name, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def verify_weights(weights: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned BF16 transformer weights."""
    if (sha256 := weights_digest(weights)) != RELEASE["weights_sha256"]:
        raise ValueError(
            f"transformer: weights SHA-256 {sha256}, pinned {RELEASE['weights_sha256']}"
        )
