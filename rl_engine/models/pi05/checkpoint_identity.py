# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RLinf-Pi05-LIBERO-SFT and the inputs of ``pi05-spatial``, RFC #1538 row 01.

``weights_sha256`` covers the weights as RLinf 926e01daf04e holds them after loading, together with
the value head, under the names and in the layout of the checkpoint. The token IDs of
``pi05-spatial`` come from RLinf's tokenizer.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors import safe_open

from rl_engine.moe.contract import tensor_sha256

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
SPATIAL = json.loads(Path(__file__).with_name("spatial.json").read_bytes())
TOWERS = "paligemma_with_expert."


class TensorPin(NamedTuple):
    """A tensor of the checkpoint and its names in RLinf and in vLLM-Omni 99214dfcfe1a.

    RLinf concatenates q, k and v of the vision tower. In the other two towers it transposes the
    MLP weights and stacks gate and up. It drops the output head of the action expert.
    """

    rlinf_name: str | None
    dtype: str
    shape: tuple[int, ...]
    omni_name: str


def tensor_pins(config: Mapping[str, Any]) -> dict[str, TensorPin]:
    """Every tensor of a checkpoint with these sizes."""
    vision, prefix, expert = config["vision"], config["prefix"], config["expert"]
    width, mlp_dim, vocab = vision["width"], vision["mlp_dim"], config["vocab_size"]
    # Weights that have a bias.
    pairs: dict[str, tuple[str, str, tuple[int, ...]]] = {
        "action_in_proj": ("action_in_proj.", "F32", (expert["width"], config["action_dim"])),
        "action_out_proj": ("action_out_proj.", "F32", (config["action_dim"], expert["width"])),
        "time_mlp_in": ("time_mlp_in.", "F32", (expert["width"], expert["width"])),
        "time_mlp_out": ("time_mlp_out.", "F32", (expert["width"], expert["width"])),
    }
    source = f"{TOWERS}paligemma.model.vision_tower.vision_model."
    patch = (width, 3, vision["patch_size"], vision["patch_size"])
    pairs[f"{source}embeddings.patch_embedding"] = ("img.stem.", "F32", patch)
    pairs[f"{source}post_layernorm"] = ("img.encoder.norm.", "BF16", (width,))
    pairs[f"{TOWERS}paligemma.model.multi_modal_projector.linear"] = (
        "img.head.",
        "BF16",
        (prefix["width"], width),
    )
    for index in range(vision["depth"]):
        for name, rlinf_name, shape in (
            ("layer_norm1", "norm1.", (width,)),
            ("layer_norm2", "norm2.", (width,)),
            ("self_attn.q_proj", "attn.in_proj_", (width, width)),
            ("self_attn.k_proj", "attn.in_proj_", (width, width)),
            ("self_attn.v_proj", "attn.in_proj_", (width, width)),
            ("self_attn.out_proj", "attn.out_proj.", (width, width)),
            ("mlp.fc1", "mlp.fc1.", (mlp_dim, width)),
            ("mlp.fc2", "mlp.fc2.", (width, mlp_dim)),
        ):
            layer = f"encoder.layers.{index}."
            pairs[f"{source}{layer}{name}"] = (f"img.{layer}{rlinf_name}", "BF16", shape)

    tensors: dict[str, tuple[str | None, str, tuple[int, ...]]] = {
        f"{source}embeddings.position_embedding.weight": (
            "img.pos_embedding",
            "F32",
            (vision["num_patches"], width),
        ),
        f"{TOWERS}paligemma.lm_head.weight": (
            "llm.embedder.embedding.weight",
            "BF16",
            (vocab, prefix["width"]),
        ),
        f"{TOWERS}gemma_expert.lm_head.weight": (None, "BF16", (vocab, expert["width"])),
    }
    towers = (("paligemma.model.language_model.", prefix), ("gemma_expert.model.", expert))
    for tower, (name, sizes) in enumerate(towers):
        source, width, mlp_dim = f"{TOWERS}{name}", sizes["width"], sizes["mlp_dim"]
        q_width = sizes["num_heads"] * sizes["head_dim"]
        kv_width = sizes["num_kv_heads"] * sizes["head_dim"]
        norms = {"norm": "llm.final_norms"}
        for index in range(sizes["depth"]):
            layer = f"layers.{index}."
            norms[f"{layer}input_layernorm"] = f"llm.{layer}pre_attention_norms"
            norms[f"{layer}post_attention_layernorm"] = f"llm.{layer}pre_ffw_norms"
            for name, rlinf_name, shape in (
                ("self_attn.q_proj", f"attn.q_proj.{tower}.weight", (q_width, width)),
                ("self_attn.k_proj", f"attn.k_proj.{tower}.weight", (kv_width, width)),
                ("self_attn.v_proj", f"attn.v_proj.{tower}.weight", (kv_width, width)),
                ("self_attn.o_proj", f"attn.o_proj.{tower}.weight", (width, q_width)),
                ("mlp.gate_proj", f"mlps.{tower}.w_gating", (mlp_dim, width)),
                ("mlp.up_proj", f"mlps.{tower}.w_gating", (mlp_dim, width)),
                ("mlp.down_proj", f"mlps.{tower}.w_linear", (width, mlp_dim)),
            ):
                tensors[f"{source}{layer}{name}.weight"] = (
                    f"llm.{layer}{rlinf_name}",
                    "BF16",
                    shape,
                )
        for name, rlinf_name in norms.items():
            if tower == 0:
                tensors[f"{source}{name}.weight"] = (f"{rlinf_name}.0.scale", "F32", (width,))
            else:
                # Scale, shift and gate from the time features.
                pairs[f"{source}{name}.dense"] = (
                    f"{rlinf_name}.1.ada_modulation.",
                    "F32",
                    (3 * width, width),
                )
    for name, (stem, dtype, weight_shape) in pairs.items():
        tensors[f"{name}.weight"] = (f"{stem}weight", dtype, weight_shape)
        tensors[f"{name}.bias"] = (f"{stem}bias", dtype, weight_shape[:1])
    pins = {}
    for name, pin in tensors.items():
        omni_name = name.replace(".vision_model.", ".").replace(
            "paligemma.lm_head.", "paligemma.model.language_model.embed_tokens."
        )
        pins[name] = TensorPin(*pin, omni_name)
    return pins


def verify_header(root: Path) -> None:
    """Compare name, dtype and shape of every tensor with the pins."""
    expected = {name: (x.dtype, x.shape) for name, x in tensor_pins(RELEASE["config"]).items()}
    found = {}
    with safe_open(root / "model.safetensors", "pt") as file:
        for name in file.keys():
            tensor = file.get_slice(name)
            found[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    if found != expected:
        missing = sorted(expected.items() - found.items())[:3]
        unexpected = sorted(found.items() - expected.items())[:3]
        raise ValueError(f"model.safetensors: missing {missing}, unexpected {unexpected}")


def verify_snapshot(root: Path) -> None:
    """Check the header, then size and SHA-256 of every pinned file."""
    verify_header(root)
    for path, pin in RELEASE["files"].items():
        if (size := (root / path).stat().st_size) != pin["size"]:
            raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
        digest = hashlib.sha256()
        with (root / path).open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{path}: SHA-256 {sha256}, pinned {pin['sha256']}")


def rlinf_weights(weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The weights as RLinf's loader leaves them: FP32 inside the towers passes through BF16."""
    return {
        name: x.bfloat16().to(x.dtype) if name.startswith(TOWERS) else x
        for name, x in weights.items()
        if name not in RELEASE["unused_heads"]
    }


def make_value_head() -> dict[str, torch.Tensor]:
    """RLinf's random start of the value head, from the pinned seed.

    The dataset in ``RELEASE["value_head"]`` stores the result, in case a later torch draws others.
    The normal values are drawn in FP64, since FP32 draws depend on the vector width of the CPU.
    """
    generator = torch.Generator().manual_seed(RELEASE["value_head"]["seed"])
    widths = RELEASE["value_head"]["widths"]
    weights = {}
    for index, (width, output_width) in enumerate(zip(widths, widths[1:])):
        std = 0.02 if output_width == 1 else (2 / output_width) ** 0.5
        weight = torch.empty(output_width, width, dtype=torch.float64)
        # RLinf has a ReLU after every layer but the last.
        name = f"value_head.mlp.{2 * index}"
        weights[f"{name}.weight"] = weight.normal_(0, std, generator=generator).float()
        weights[f"{name}.bias"] = torch.zeros(output_width, dtype=torch.float32)
    return weights


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor."""
    lines = (f"{k} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for k, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def verify_weights(weights: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned weights in RLinf's precision map, with the value head."""
    if (sha256 := weights_digest(weights)) != RELEASE["weights_sha256"]:
        raise ValueError(f"weights: SHA-256 {sha256}, pinned {RELEASE['weights_sha256']}")


def make_spatial_inputs() -> dict[str, Any]:
    """One batch with all cases, under the names of RLinf's input transform."""
    cases, length = SPATIAL["cases"], SPATIAL["max_token_len"]
    images, tokens = [], torch.zeros(len(cases), length, dtype=torch.int64)
    mask = torch.zeros(len(cases), length, dtype=torch.bool)
    for row, case in enumerate(cases):
        generator = torch.Generator().manual_seed(case["image_seed"])
        shape = (2, *SPATIAL["image_shape"])
        images.append(torch.randint(256, shape, dtype=torch.uint8, generator=generator))
        count = len(case["token_ids"])
        tokens[row, :count] = torch.tensor(case["token_ids"])
        mask[row, :count] = True
    base, wrist = torch.stack(images, 1)
    valid = torch.ones(len(cases), dtype=torch.bool)
    return {
        "image": {
            "base_0_rgb": base,
            "left_wrist_0_rgb": wrist,
            "right_wrist_0_rgb": torch.zeros_like(base),
        },
        "image_mask": {
            "base_0_rgb": valid,
            "left_wrist_0_rgb": valid,
            "right_wrist_0_rgb": ~valid,
        },
        "tokenized_prompt": tokens,
        "tokenized_prompt_mask": mask,
    }
