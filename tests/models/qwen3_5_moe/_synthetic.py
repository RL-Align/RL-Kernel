# SPDX-License-Identifier: Apache-2.0
"""Small checkpoints with the production tensor layout and deterministic weights."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    DEFAULT_MANIFEST_PATH,
    DIAGNOSTIC_LAYER_TYPES,
    ROPE_FIELDS,
    FixtureError,
    layer_summary,
    read_json,
    sha256_file,
)
from rl_engine.validation.fixtures.qwen3_6_layout import LAYER_PREFIX, checkpoint_shapes
from tests.models.qwen3_5_moe.fixture import check_destination, write_json

_SCALED_DIMS = {
    "hidden_size": 32,
    "vocab_size": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
}


def _shard_group(name: str) -> int:
    if not name.startswith(LAYER_PREFIX):
        return 2
    layer = int(name[len(LAYER_PREFIX) :].partition(".")[0])
    return layer // 3 if layer < len(DIAGNOSTIC_LAYER_TYPES) else 3


def build_synthetic_test_checkpoint(out: Path | str, *, layers: int = 8) -> tuple[Path, Path]:
    """Write a scaled sharded source and its manifest without a model import."""
    import torch
    from safetensors.torch import save_file

    group_size = len(DIAGNOSTIC_LAYER_TYPES)
    if type(layers) is not int or layers < group_size or layers % group_size:
        raise FixtureError("Synthetic source layers must be a positive multiple of four")
    out = Path(out)
    check_destination(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(DEFAULT_MANIFEST_PATH)
    identity = manifest["model_identity"]
    fingerprint = identity["config_fingerprint"]
    fingerprint.update(
        _SCALED_DIMS,
        num_hidden_layers=layers,
        layer_types_summary=layer_summary(layers),
        max_position_embeddings=128,
        mrope_section=[1, 1, 0],
        bos_token_id=1,
        eos_token_id=2,
    )
    layer_types = DIAGNOSTIC_LAYER_TYPES * (layers // group_size)
    text = {
        key: value
        for key, value in fingerprint.items()
        if key not in ROPE_FIELDS and key != "layer_types_summary"
    }
    text["rope_parameters"] = {key: fingerprint[key] for key in ROPE_FIELDS}
    text["layer_types"] = list(layer_types)
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "out_hidden_size": fingerprint["hidden_size"],
        "num_position_embeddings": 16,
        "in_channels": 3,
        "patch_size": 4,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
    }
    config = {
        "synthetic_scaled": True,
        "architectures": [identity["architecture"]],
        "model_type": identity["model_type"],
        "tie_word_embeddings": False,
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 62,
        "vision_end_token_id": 63,
        "text_config": text,
        "vision_config": vision,
    }
    shapes = checkpoint_shapes(
        text, layer_types, vision=vision, mtp_layers=fingerprint["mtp_num_hidden_layers"]
    )
    groups: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    generator = torch.Generator().manual_seed(0)
    for name, shape in shapes.items():
        tensor = (0.02 * torch.randn(shape, generator=generator)).to(torch.bfloat16)
        groups[_shard_group(name)][name] = tensor

    shard_pins = []
    weight_map = {}
    for i, group in enumerate(sorted(groups), start=1):
        filename = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        path = out / filename
        save_file(groups[group], path, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(groups[group], filename))
        shard_pins.append(
            {"filename": filename, "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        )
    index = out / "model.safetensors.index.json"
    write_json(index, {"weight_map": weight_map})
    write_json(out / "config.json", config)
    manifest.update(manifest_id="qwen3_6_synthetic_scaled", synthetic_scaled=True)
    identity.update(
        model_id="synthetic/Qwen3.6",
        hf_repo="synthetic/Qwen3.6",
        revision="0" * 40,
        weight_snapshot={
            "index_file": index.name,
            "index_sha256": sha256_file(index),
            "shards": shard_pins,
        },
        tokenizer_snapshot={"files": {}},
    )
    manifest_path = out / "manifest.json"
    write_json(manifest_path, manifest)
    return out, manifest_path
