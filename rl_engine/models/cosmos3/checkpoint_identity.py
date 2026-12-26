# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cosmos3-Edge, RFC #1476 row 01. ``weights_sha256`` covers the converted transformer.

P0 token IDs come from the prompt functions of VeRL-Omni 6b9b6c274fb8c388b5cd9ac451eb68d563858dba.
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
EDGE_T2I = json.loads(Path(__file__).with_name("edge_t2i.json").read_bytes())


def tensor_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Name and shape of every tensor of an Edge transformer with this config."""
    width, head, patch = config["hidden_size"], config["head_dim"], config["patch_latent_dim"]
    q_width = config["num_attention_heads"] * head
    kv_width = config["num_key_value_heads"] * head
    ffn, vocab = config["intermediate_size"], config["vocab_size"]
    domains, action = config["num_embodiment_domains"], config["action_dim"]
    shapes = {
        "embed_tokens.weight": (vocab, width),
        "lm_head.weight": (vocab, width),
        "norm.weight": (width,),
        "norm_moe_gen.weight": (width,),
        "proj_in.weight": (width, patch),
        "proj_in.bias": (width,),
        "proj_out.weight": (patch, width),
        "proj_out.bias": (patch,),
        "time_embedder.linear_1.weight": (width, 256),
        "time_embedder.linear_1.bias": (width,),
        "time_embedder.linear_2.weight": (width, width),
        "time_embedder.linear_2.bias": (width,),
        "action_modality_embed": (width,),
        "action_proj_in.fc.weight": (domains, action * width),
        "action_proj_in.bias.weight": (domains, width),
        "action_proj_out.fc.weight": (domains, width * action),
        "action_proj_out.bias.weight": (domains, action),
    }
    layer: dict[str, tuple[int, ...]] = {
        "self_attn.norm_added_q.weight": (head,),
        "self_attn.norm_added_k.weight": (head,),
        "self_attn.k_norm_und_for_gen.weight": (head,),
    }
    generation = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
    for q, k, v, out in (("to_q", "to_k", "to_v", "to_out"), generation):
        layer[f"self_attn.{q}.weight"] = (q_width, width)
        layer[f"self_attn.{k}.weight"] = layer[f"self_attn.{v}.weight"] = (kv_width, width)
        layer[f"self_attn.{out}.weight"] = (width, q_width)
    for tower in ("", "_moe_gen"):
        layer[f"input_layernorm{tower}.weight"] = (width,)
        layer[f"post_attention_layernorm{tower}.weight"] = (width,)
        layer[f"mlp{tower}.up_proj.weight"] = (ffn, width)
        layer[f"mlp{tower}.down_proj.weight"] = (width, ffn)
    for index in range(config["num_hidden_layers"]):
        shapes |= {f"layers.{index}.{name}": shape for name, shape in layer.items()}
    return shapes


def verify_headers(root: Path) -> None:
    """Compare the headers of the transformer files with the config next to them."""
    config = json.loads((root / "transformer/config.json").read_bytes())
    expected = {name: ("BF16", shape) for name, shape in tensor_shapes(config).items()}
    found = {}
    for path in RELEASE["files"]:
        if Path(path).match("transformer/*.safetensors"):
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
    """The precision map: FP32 for the time embedder, which the files hold in BF16, and for LoRA."""
    keep_in_fp32 = name.startswith("time_embedder.") or ".lora_" in name
    return torch.float32 if keep_in_fp32 else torch.bfloat16


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor, for ``weights_sha256``."""
    lines = (f"{k} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for k, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()
