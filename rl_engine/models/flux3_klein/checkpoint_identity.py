# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FLUX.3 Image Klein Base, RFC #1477 row 01.

The repository is gated: this module publishes digests, tensor shapes and
numeric fields only and never embeds gated file contents or weight files.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from rl_engine.moe.contract import tensor_sha256

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
F3K = json.loads(Path(__file__).with_name("f3k.json").read_bytes())

# Numeric shape fields only; no gated file content is embedded.
SHAPE_ARCH = {
    "hidden": 3072,
    "heads": 24,
    "depth": 5,
    "depth_single": 28,
    "mlp_ratio": 3.0,
    "in_channels": {"image": 128, "image_cond": 128, "text": 20480},
}


def tensor_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Name and shape of every tensor in the FLUX.3 root ``model.safetensors``."""
    hidden = config["hidden"]
    heads = config["heads"]
    depth = config["depth"]
    depth_single = config["depth_single"]
    head = hidden // heads
    ffn = int(hidden * config["mlp_ratio"])
    channels = config["in_channels"]
    image_in = channels["image"]
    image_cond = channels["image_cond"]
    text_in = channels["text"]
    shapes: dict[str, tuple[int, ...]] = {}
    block = {
        "attn_out.weight": (hidden, hidden),
        "k_proj.weight": (hidden, hidden),
        "v_proj.weight": (hidden, hidden),
        "q_proj.weight": (hidden, hidden),
        "norm.key_norm.scale": (head,),
        "norm.query_norm.scale": (head,),
        "mlp_in.weight": (2 * ffn, hidden),
        "mlp_out.weight": (hidden, ffn),
    }
    for mode in ("image", "image_cond"):
        for index in range(depth):
            for name, shape in block.items():
                shapes[f"content_mode_blocks.{mode}.{index}.{name}"] = shape
    for index in range(depth):
        for name, shape in block.items():
            shapes[f"txt_mode_blocks.{index}.{name}"] = shape
    for index in range(depth_single):
        for name, shape in block.items():
            shapes[f"single_blocks.{index}.{name}"] = shape
    for modulation in ("early_stream_modulations", "single_stream_modulations"):
        for mode in ("image", "image_cond", "txt"):
            shapes[f"{modulation}.{mode}.lin.weight"] = (3 * hidden, hidden)
    shapes |= {
        "emb_in.image.weight": (hidden, image_in),
        "emb_in.image_cond.weight": (hidden, image_cond),
        "txt_in.weight": (hidden, text_in),
        "time_in.in_layer.weight": (hidden, 256),
        "time_in.out_layer.weight": (hidden, hidden),
        "final_layer.image.linear.weight": (image_in, hidden),
        "final_layer.image.adaLN_modulation.1.weight": (2 * hidden, hidden),
    }
    return shapes


def condition_tensors(shapes: Mapping[str, Any]) -> list[str]:
    """Text-to-image does not load the condition-image stream."""
    return sorted(name for name in shapes if ".image_cond." in name)


def verify_headers(root: Path) -> None:
    """Check config digests and the published shape list of ``model.safetensors``."""
    for path, files_key in (
        ("config.json", "config.json"),
        ("transformer/config.json", "transformer/config.json"),
    ):
        actual = _sha256(root / path)
        pinned = RELEASE["files"][files_key]["sha256"]
        if actual != pinned:
            raise ValueError(f"{path}: SHA-256 {actual}, pinned {pinned}")
    expected = tensor_shapes(SHAPE_ARCH)
    if expected != pinned_shapes():
        raise ValueError("tensor_shapes do not match the pinned tensor list")
    found = {}
    with safe_open(root / "model.safetensors", "pt") as file:
        for name in file.keys():
            tensor = file.get_slice(name)
            found[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    wanted = {name: ("BF16", shape) for name, shape in expected.items()}
    if found != wanted:
        missing = sorted(wanted.items() - found.items())[:3]
        unexpected = sorted(found.items() - wanted.items())[:3]
        raise ValueError(f"model.safetensors: missing {missing}, unexpected {unexpected}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(root: Path) -> None:
    """Check the headers and every published file digest; gated files stay on the Hub."""
    verify_headers(root)
    for path, pin in RELEASE["files"].items():
        if (size := (root / path).stat().st_size) != pin["size"]:
            raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
        if (sha256 := _sha256(root / path)) != pin["sha256"]:
            raise ValueError(f"{path}: SHA-256 {sha256}, pinned {pin['sha256']}")


def parameter_dtype(name: str) -> torch.dtype:
    """Every tensor in the published root checkpoint is BF16."""
    del name
    return torch.bfloat16


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor."""
    lines = (f"{name} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for name, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def verify_weights(weights: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned full root model, or its text-to-image / condition subset."""
    names = set(weights)
    if names == set(RELEASE["bf16_tensors"]):
        expected = RELEASE["weights_sha256"]["full"]
    elif names == set(RELEASE["text_to_image_tensors"]):
        expected = RELEASE["weights_sha256"]["text_to_image"]
    elif names == set(RELEASE["condition_image_tensors"]):
        expected = RELEASE["weights_sha256"]["condition_image"]
    else:
        raise ValueError("model.safetensors: tensor set is not pinned")
    if (digest := weights_digest(weights)) != expected:
        raise ValueError(f"model.safetensors: weights SHA-256 {digest}, pinned {expected}")


def schedule(alpha: float, steps: int = 10) -> list[float]:
    """The shifted sigma schedule used by the FLUX.3 image stage."""
    t = torch.linspace(1.0, 0.0, steps + 1)
    return (alpha * t / (1.0 + (alpha - 1.0) * t)).tolist()


def t2i_weights(weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The tensors that text-to-image uses: the root set without condition-image weights."""
    condition = set(RELEASE["condition_image_tensors"])
    return {name: value for name, value in weights.items() if name not in condition}


def pinned_shapes() -> dict[str, tuple[int, ...]]:
    """The pinned 357 tensor shapes keyed by tensor name."""
    return {name: tuple(shape) for name, shape in RELEASE["tensor_shapes"].items()}
