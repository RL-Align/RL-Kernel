# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LingBot-VLA 2.0 against the public RoboTwin checkpoint, RFC #1539 row 01.

The released checkpoint is FP32 and has no value head.  RLinf rounds every model
weight and both frequency tables to BF16 for its forward; this module pins that
BF16 map together with the deterministic FP32 value head.  The fixture files in
``fixtures.json`` fix the RoboTwin inputs and both samplers.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors import safe_open

from rl_engine.moe.contract import tensor_sha256

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_bytes())
VISUAL_ROTARY = "model.qwenvl_with_expert.qwenvl.model.visual.rotary_pos_emb.inv_freq"
TEXT_ROTARY = "model.qwenvl_with_expert.qwenvl.model.language_model.rotary_emb.inv_freq"
ALIGN_STREAMS = ("depth", "future_depth", "current_video", "future_video")


class TensorPin(NamedTuple):
    """One checkpoint tensor and its names in RLinf and in SGLang 814d04f2be9a."""

    rlinf_name: str | None
    sglang_name: str | None
    dtype: str
    shape: tuple[int, ...]


def _sglang_name(name: str, unused: set[str]) -> str | None:
    if name in unused:
        # The four distillation projectors are training-only and SGLang drops them.
        return None
    prefix = "model.qwenvl_with_expert."
    if name.startswith(prefix + "qwenvl.model."):
        return "prefix_model.qwen." + name[len(prefix + "qwenvl.model.") :]
    if name.startswith(prefix + "qwen_expert.model."):
        return "action_model." + name[len(prefix + "qwen_expert.model.") :]
    rest = name[len("model.") :]
    prefix_owned = (*ALIGN_STREAMS, "current_shared_task_proj", "future_shared_task_proj")
    if any(
        rest.startswith(f"{owner}.")
        or rest.startswith(f"{owner}_align_embs")
        or rest.startswith(f"{owner}_align_head")
        for owner in prefix_owned
    ):
        return "prefix_model." + rest
    return "action_model." + rest


def tensor_pins(config: Mapping[str, Any]) -> dict[str, TensorPin]:
    """Name, dtype and shape of every one of the 1,708 published FP32 tensors."""
    vision, prefix, expert, action = (
        config["vision"],
        config["prefix"],
        config["expert"],
        config["action"],
    )
    shapes: dict[str, tuple[int, ...]] = {}
    width = prefix["width"]
    for stream in ALIGN_STREAMS:
        shapes[f"model.{stream}_align_embs"] = (action["align_tokens"], width)
        p = f"model.{stream}_align_head.projector"
        out = action["align_dim_out"]
        shapes[f"{p}.proj_in1.weight"] = (width, width)
        shapes[f"{p}.proj_in1.bias"] = (width,)
        shapes[f"{p}.proj_in2.weight"] = (width, width)
        shapes[f"{p}.proj_in2.bias"] = (width,)
        shapes[f"{p}.proj_out.weight"] = (out, width)
        shapes[f"{p}.proj_out.bias"] = (out,)
        shapes[f"{p}.norm_out.weight"] = (out,)
        shapes[f"{p}.norm_out.bias"] = (out,)
        inner = action["align_dim_head"] * action["align_heads"]
        for norm in ("norm1", "norm2"):
            shapes[f"{p}.layers.0.0.{norm}.weight"] = (width,)
            shapes[f"{p}.layers.0.0.{norm}.bias"] = (width,)
        shapes[f"{p}.layers.0.0.to_q.weight"] = (inner, width)
        shapes[f"{p}.layers.0.0.to_kv.weight"] = (2 * inner, width)
        shapes[f"{p}.layers.0.0.to_out.weight"] = (width, inner)
        mlp = width * action["align_mlp_mult"]
        shapes[f"{p}.layers.0.1.0.weight"] = (mlp,)
        shapes[f"{p}.layers.0.1.0.bias"] = (mlp,)
        shapes[f"{p}.layers.0.1.1.weight"] = (mlp, mlp)
        shapes[f"{p}.layers.0.1.3.weight"] = (mlp, mlp)
    for name in ("current_shared_task_proj", "future_shared_task_proj"):
        shapes[f"model.{name}.weight"] = (width, 2 * width)
        shapes[f"model.{name}.bias"] = (width,)

    ew = expert["width"]
    shapes["model.action_in_proj.weight"] = (ew, action["max_action_dim"])
    shapes["model.action_in_proj.bias"] = (ew,)
    shapes["model.action_out_proj.weight"] = (action["max_action_dim"], ew)
    shapes["model.action_out_proj.bias"] = (action["max_action_dim"],)
    shapes["model.action_time_mlp_in.weight"] = (ew, 2 * ew)
    shapes["model.action_time_mlp_in.bias"] = (ew,)
    shapes["model.action_time_mlp_out.weight"] = (ew, ew)
    shapes["model.action_time_mlp_out.bias"] = (ew,)
    shapes["model.state_proj.weight"] = (ew, action["max_state_dim"])
    shapes["model.state_proj.bias"] = (ew,)
    expert_model = "model.qwenvl_with_expert.qwen_expert.model"
    shapes[f"{expert_model}.norm.weight"] = (ew,)
    q_width = expert["heads"] * expert["head_dim"]
    kv_width = expert["kv_heads"] * expert["head_dim"]
    for index in range(expert["depth"]):
        layer = f"{expert_model}.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (ew,)
        for linear in ("gamma", "beta"):
            shapes[f"{layer}.input_layernorm.{linear}.weight"] = (ew, ew)
            shapes[f"{layer}.input_layernorm.{linear}.bias"] = (ew,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (ew,)
        for linear in ("gamma", "beta"):
            shapes[f"{layer}.post_attention_layernorm.{linear}.weight"] = (ew, ew)
            shapes[f"{layer}.post_attention_layernorm.{linear}.bias"] = (ew,)
        shapes[f"{layer}.self_attn.q_proj.weight"] = (q_width, ew)
        shapes[f"{layer}.self_attn.q_proj.bias"] = (q_width,)
        shapes[f"{layer}.self_attn.k_proj.weight"] = (kv_width, ew)
        shapes[f"{layer}.self_attn.k_proj.bias"] = (kv_width,)
        shapes[f"{layer}.self_attn.v_proj.weight"] = (kv_width, ew)
        shapes[f"{layer}.self_attn.v_proj.bias"] = (kv_width,)
        shapes[f"{layer}.self_attn.o_proj.weight"] = (ew, q_width)
        shapes[f"{layer}.mlp.gate.weight"] = (expert["experts"], ew)
        shapes[f"{layer}.mlp.e_score_correction_bias"] = (expert["experts"],)
        for name, shape in (
            ("gate_proj", (expert["experts"], expert["expert_intermediate"], ew)),
            ("up_proj", (expert["experts"], expert["expert_intermediate"], ew)),
            ("down_proj", (expert["experts"], ew, expert["expert_intermediate"])),
        ):
            shapes[f"{layer}.mlp.experts.{name}"] = shape
        shapes[f"{layer}.mlp.shared_expert.gate_proj.weight"] = (
            expert["shared_intermediate"],
            ew,
        )
        shapes[f"{layer}.mlp.shared_expert.up_proj.weight"] = (
            expert["shared_intermediate"],
            ew,
        )
        shapes[f"{layer}.mlp.shared_expert.down_proj.weight"] = (
            ew,
            expert["shared_intermediate"],
        )

    pw = prefix["width"]
    base = "model.qwenvl_with_expert.qwenvl.model"
    shapes[f"{base}.language_model.embed_tokens.weight"] = (prefix["vocab_size"], pw)
    shapes[f"{base}.language_model.norm.weight"] = (pw,)
    q_width = prefix["num_heads"] * prefix["head_dim"]
    kv_width = prefix["num_kv_heads"] * prefix["head_dim"]
    for index in range(prefix["depth"]):
        layer = f"{base}.language_model.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (pw,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (pw,)
        shapes[f"{layer}.mlp.gate_proj.weight"] = (prefix["mlp_dim"], pw)
        shapes[f"{layer}.mlp.up_proj.weight"] = (prefix["mlp_dim"], pw)
        shapes[f"{layer}.mlp.down_proj.weight"] = (pw, prefix["mlp_dim"])
        shapes[f"{layer}.self_attn.q_proj.weight"] = (q_width, pw)
        shapes[f"{layer}.self_attn.k_proj.weight"] = (kv_width, pw)
        shapes[f"{layer}.self_attn.v_proj.weight"] = (kv_width, pw)
        shapes[f"{layer}.self_attn.o_proj.weight"] = (pw, q_width)
        shapes[f"{layer}.self_attn.q_norm.weight"] = (prefix["head_dim"],)
        shapes[f"{layer}.self_attn.k_norm.weight"] = (prefix["head_dim"],)

    vw = vision["width"]
    visual = f"{base}.visual"
    shapes[f"{visual}.patch_embed.proj.weight"] = (
        vw,
        vision["in_channels"],
        vision["temporal_patch_size"],
        vision["patch_size"],
        vision["patch_size"],
    )
    shapes[f"{visual}.patch_embed.proj.bias"] = (vw,)
    shapes[f"{visual}.pos_embed.weight"] = (vision["num_position_embeddings"], vw)
    for index in range(vision["depth"]):
        layer = f"{visual}.blocks.{index}"
        for norm in ("norm1", "norm2"):
            shapes[f"{layer}.{norm}.weight"] = (vw,)
            shapes[f"{layer}.{norm}.bias"] = (vw,)
        shapes[f"{layer}.attn.qkv.weight"] = (3 * vw, vw)
        shapes[f"{layer}.attn.qkv.bias"] = (3 * vw,)
        shapes[f"{layer}.attn.proj.weight"] = (vw, vw)
        shapes[f"{layer}.attn.proj.bias"] = (vw,)
        shapes[f"{layer}.mlp.linear_fc1.weight"] = (vision["mlp_dim"], vw)
        shapes[f"{layer}.mlp.linear_fc1.bias"] = (vision["mlp_dim"],)
        shapes[f"{layer}.mlp.linear_fc2.weight"] = (vw, vision["mlp_dim"])
        shapes[f"{layer}.mlp.linear_fc2.bias"] = (vw,)
    merged = vw * vision["spatial_merge_size"] ** 2
    for suffix, norm_dim in (
        ("merger", vw),
        *(
            (f"deepstack_merger_list.{index}", merged)
            for index in range(len(vision["deepstack_visual_indexes"]))
        ),
    ):
        merger = f"{visual}.{suffix}"
        shapes[f"{merger}.norm.weight"] = (norm_dim,)
        shapes[f"{merger}.norm.bias"] = (norm_dim,)
        shapes[f"{merger}.linear_fc1.weight"] = (merged, merged)
        shapes[f"{merger}.linear_fc1.bias"] = (merged,)
        shapes[f"{merger}.linear_fc2.weight"] = (vision["out_hidden_size"], merged)
        shapes[f"{merger}.linear_fc2.bias"] = (vision["out_hidden_size"],)

    unused = {name for name in shapes if "_align_head." in name}
    return {
        name: TensorPin(name, _sglang_name(name, unused), "F32", shape)
        for name, shape in shapes.items()
    }


def tensor_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Name and shape of every checkpoint tensor for an architecture."""
    return {name: pin.shape for name, pin in tensor_pins(config).items()}


def _base(root: Path) -> Path:
    subdir = RELEASE.get("subdir", "")
    return root / subdir if subdir else root


def verify_headers(root: Path) -> None:
    """Check the index and every shard header against the pinned names and shapes."""
    pins = tensor_pins(RELEASE["config"])
    expected = {name: (pin.dtype, pin.shape) for name, pin in pins.items()}
    base = _base(root)
    index = json.loads((base / "model.safetensors.index.json").read_bytes())
    weight_map = index["weight_map"]
    if set(weight_map) != set(expected):
        missing = sorted(set(expected) - set(weight_map))[:3]
        unexpected = sorted(set(weight_map) - set(expected))[:3]
        raise ValueError(
            f"model.safetensors.index.json: missing {missing}, unexpected {unexpected}"
        )
    total = sum(math.prod(shape) * 4 for _, shape in expected.values())
    metadata = index.get("metadata") or {}
    if "total_size" in metadata and metadata["total_size"] != total:
        raise ValueError(
            f"model.safetensors.index.json: total_size {metadata['total_size']} is not {total}"
        )
    found = {}
    for shard in sorted(set(weight_map.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"model.safetensors: invalid shard name {shard!r}")
        with safe_open(base / shard, "pt") as file:
            names = set(file.keys())
            assigned = {name for name, path in weight_map.items() if path == shard}
            if names != assigned:
                missing = sorted(assigned - names)[:3]
                unexpected = sorted(names - assigned)[:3]
                raise ValueError(f"{shard}: missing {missing}, unexpected {unexpected}")
            for name in file.keys():
                tensor = file.get_slice(name)
                found[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    if found != expected:
        missing = sorted(expected.items() - found.items())[:3]
        unexpected = sorted(found.items() - expected.items())[:3]
        raise ValueError(f"model.safetensors: missing {missing}, unexpected {unexpected}")


def _verify_files(root: Path, files: Mapping[str, Any], label: str) -> None:
    for path, pin in files.items():
        if (size := (root / path).stat().st_size) != pin["size"]:
            raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
        digest = hashlib.sha256()
        with (root / path).open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{label}{path}: SHA-256 {sha256}, pinned {pin['sha256']}")


def verify_snapshot(root: Path) -> None:
    """Check the shard headers, then size and SHA-256 of every RoboTwin file."""
    verify_headers(root)
    _verify_files(root, RELEASE["files"], "")


def verify_qwen_snapshot(root: Path) -> None:
    """Check size and SHA-256 of every pinned Qwen3-VL config and tokenizer file."""
    _verify_files(root, RELEASE["qwen3_vl"]["files"], "")


def verify_support_files(root: Path) -> None:
    """Check the RoboTwin robot config and normalization statistics."""
    _verify_files(root, RELEASE["support_files"]["files"], "")


def rlinf_weights(
    weights: Mapping[str, torch.Tensor],
    value_head: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Weights in RLinf's BF16 map, with the FP32 value head added when given."""
    converted = {name: value.bfloat16() for name, value in weights.items()}
    if value_head is not None:
        converted.update(
            {name: value for name, value in value_head.items() if name not in converted}
        )
    return converted


def make_value_head() -> dict[str, torch.Tensor]:
    """RLinf's random start of the value head from the pinned seed.

    The weights are drawn in FP64 and rounded once to FP32 so every CPU gives
    the same bits.  The file in ``RELEASE["value_head"]`` stores the same six
    tensors because a later torch may draw different values from one seed.
    """
    spec = RELEASE["value_head"]
    generator = torch.Generator().manual_seed(spec["seed"])
    widths = spec["widths"]
    weights = {}
    for index, (width, output_width) in enumerate(zip(widths, widths[1:])):
        std = 0.02 if output_width == 1 else (2 / output_width) ** 0.5
        weight = torch.empty(output_width, width, dtype=torch.float64)
        name = f"value_head.mlp.{2 * index}"
        weights[f"{name}.weight"] = weight.normal_(0, std, generator=generator).float()
        weights[f"{name}.bias"] = torch.zeros(output_width, dtype=torch.float32)
    return weights


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor."""
    lines = (f"{name} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for name, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def weights_digest_from_shards(
    paths: list[Path],
    value_head: Mapping[str, torch.Tensor] | None = None,
) -> str:
    """Stream one tensor at a time into the same digest as :func:`rlinf_weights`."""
    rows: dict[str, bytes] = {}
    for path in paths:
        with safe_open(path, "pt") as file:
            for name in file.keys():
                if name in rows:
                    raise ValueError(f"duplicate tensor {name!r} in {path}")
                weight = file.get_tensor(name).bfloat16()
                rows[name] = (
                    f"{name} {weight.dtype}{list(weight.shape)} {tensor_sha256(weight)}\n".encode()
                )
    if value_head is not None:
        for name, weight in value_head.items():
            if name in rows:
                raise ValueError(f"duplicate tensor {name!r} in value head")
            rows[name] = (
                f"{name} {weight.dtype}{list(weight.shape)} {tensor_sha256(weight)}\n".encode()
            )
    return hashlib.sha256(b"".join(rows[name] for name in sorted(rows))).hexdigest()


def verify_weights(weights: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned BF16 model weights together with the FP32 value head."""
    if (sha256 := weights_digest(weights)) != RELEASE["weights_sha256"]:
        raise ValueError(f"weights: SHA-256 {sha256}, pinned {RELEASE['weights_sha256']}")


def _rotary_inv_freq(spec: Mapping[str, Any]) -> torch.Tensor:
    theta, dim = float(spec["theta"]), int(spec["dim"])
    positions = torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float32)
    return 1.0 / (theta ** (positions / dim))


def frequency_tables(dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """The vision and mRoPE inverse-frequency tables, in RLinf's BF16 map or FP32."""
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"frequency tables: expected bfloat16 or float32, got {dtype}")
    vision = _rotary_inv_freq(RELEASE["frequency_tables"]["source"]["vision"])
    text = _rotary_inv_freq(RELEASE["frequency_tables"]["source"]["mrope"])
    return {
        VISUAL_ROTARY: vision.to(dtype),
        TEXT_ROTARY: text.to(dtype),
    }


def verify_frequency_tables(tables: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned BF16 frequency tables; an FP32 table is rejected."""
    if set(tables) != {VISUAL_ROTARY, TEXT_ROTARY}:
        raise ValueError(f"frequency tables: unexpected names {sorted(tables)}")
    expected = RELEASE["frequency_tables"]["bf16_sha256"]["combined"]
    if (sha256 := weights_digest(tables)) != expected:
        raise ValueError(f"frequency tables: SHA-256 {sha256}, pinned {expected}")


def value_head_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of the FP32 value-head fixture."""
    return weights_digest(weights)


def load_value_head(path: Path) -> dict[str, torch.Tensor]:
    """Load and check the stored FP32 value-head fixture file."""
    from safetensors.torch import load_file

    if (sha256 := hashlib.sha256(path.read_bytes()).hexdigest()) != RELEASE["value_head"]["sha256"]:
        raise ValueError(
            f"value_head.safetensors: SHA-256 {sha256}, pinned {RELEASE['value_head']['sha256']}"
        )
    weights = load_file(path)
    expected = RELEASE["value_head"]["weights_sha256"]
    if (sha256 := value_head_digest(weights)) != expected:
        raise ValueError(f"value_head.safetensors: weights SHA-256 {sha256}, pinned {expected}")
    return weights


def make_robotwin_inputs() -> dict[str, Any]:
    """The pinned RoboTwin inputs under RLinf's names and layouts."""
    spec = FIXTURES["robotwin"]
    cameras = spec["cameras"]
    cases = spec["cases"]
    images = {
        camera: torch.stack(
            [
                torch.randint(
                    256,
                    (256, 256, 3),
                    dtype=torch.uint8,
                    generator=torch.Generator().manual_seed(
                        case["image_seed"] * len(cameras) + index
                    ),
                )
                for case in cases
            ]
        )
        for index, camera in enumerate(cameras)
    }
    tokens = torch.tensor([case["token_ids"] for case in cases], dtype=torch.int64)
    token_mask = torch.tensor([case["token_mask"] for case in cases], dtype=torch.bool)
    state = torch.tensor([spec["robot_state_normalized"]] * len(cases), dtype=torch.float32)
    state_mask = torch.zeros(55, dtype=torch.bool)
    state_mask[spec["state_joint_mask_indices"]] = True
    action_mask = torch.zeros(55, dtype=torch.bool)
    action_mask[spec["action_joint_mask_indices"]] = True
    return {
        "image": images,
        "image_grid_thw": torch.tensor(spec["image_grid_thw_per_camera"], dtype=torch.long),
        "token_ids": tokens,
        "token_mask": token_mask,
        "state": state,
        "state_joint_mask": state_mask.expand(len(cases), -1).clone(),
        "action_joint_mask": action_mask.expand(len(cases), -1).clone(),
    }


def fixture_settings(name: str) -> dict[str, Any]:
    """Sampler settings of ``lingbot-ppo`` or ``lingbot-grpo``."""
    if name not in ("lingbot-ppo", "lingbot-grpo"):
        raise KeyError(f"unknown fixture {name!r}")
    settings = dict(FIXTURES[name])
    settings["time_grid"] = torch.tensor(settings["time_grid"], dtype=torch.float32)
    return settings
