# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared offline helpers for Wan checkpoint identity tests."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from rl_engine.models.wan import checkpoint_identity as identity

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "tests" / "data" / "wan"
PROFILES = ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b")


def real_files_dir(checkpoint_id: str) -> Path:
    return DATA_DIR / "files" / checkpoint_id


def real_file_bytes(checkpoint_id: str, rel_path: str) -> bytes:
    return (real_files_dir(checkpoint_id) / rel_path).read_bytes()


def real_json(checkpoint_id: str, rel_path: str) -> Any:
    return json.loads(real_file_bytes(checkpoint_id, rel_path).decode("utf-8"))


def recorded_header_bytes(checkpoint_id: str, shard_path: str) -> bytes:
    name = shard_path.replace("/", "__") + ".header.bin"
    return (DATA_DIR / "headers" / checkpoint_id / name).read_bytes()


def load_real_headers(checkpoint_id: str, *, transformer_only: bool = False) -> dict[str, Any]:
    profile = identity.load_checkpoint_profile(checkpoint_id)
    headers = {}
    for path in sorted(profile["files"]):
        pin = profile["files"][path]
        if not path.endswith(".safetensors"):
            continue
        if transformer_only and not path.startswith("transformer/"):
            continue
        headers[path] = identity.read_safetensors_header(
            recorded_header_bytes(checkpoint_id, path),
            label=path,
            expected_file_size=pin["size_bytes"],
        )
    return headers


def real_bundle(checkpoint_id: str) -> dict[str, Any]:
    return {
        "profile": identity.load_checkpoint_profile(checkpoint_id),
        "config": real_json(checkpoint_id, "transformer/config.json"),
        "index": real_json(
            checkpoint_id, "transformer/diffusion_pytorch_model.safetensors.index.json"
        ),
        "headers": load_real_headers(checkpoint_id),
    }


def bf16_bits_from_f32_bits(bits: int) -> int:
    """Independent round-to-nearest-even F32 -> BF16 reference."""

    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def f32_tensor_from_bits(bits: list[int], shape: tuple[int, ...]) -> torch.Tensor:
    values = [struct.unpack("<f", struct.pack("<I", item))[0] for item in bits]
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def bf16_tensor_from_bits(bits: list[int], shape: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).reshape(shape)


def reference_digest_from_f32(tensors: dict[str, torch.Tensor]) -> str:
    """Independent #1435-style digest of the RNE-converted BF16 tensors."""

    lines = []
    for name in sorted(tensors):
        tensor = tensors[name].detach().contiguous()
        words = []
        for value in tensor.reshape(-1).tolist():
            bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
            words.append(struct.pack("<H", bf16_bits_from_f32_bits(bits)))
        sha = hashlib.sha256(b"".join(words)).hexdigest()
        lines.append(f"{name} torch.bfloat16{list(tensor.shape)} {sha}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _pin_entry(root: Path, path: str, *, lfs: bool = False) -> dict[str, Any]:
    data = (root / path).read_bytes()
    entry: dict[str, Any] = {
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "lfs": lfs,
    }
    if path.endswith(".safetensors"):
        header = identity.read_safetensors_header(
            root / path, label=path, expected_file_size=len(data)
        )
        entry.update(
            {
                "header_bytes": header.header_bytes,
                "header_sha256": header.header_sha256,
                "tensor_count": len(header.tensors),
                "tensor_layout_sha256": identity.tensor_layout_sha256(header.tensors),
                "dtypes": sorted({spec.dtype for spec in header.tensors.values()}),
            }
        )
    return entry


TINY_CONFIG = {
    "_class_name": "WanTransformer3DModel",
    "_diffusers_version": "0.0.0-tiny",
    "added_kv_proj_dim": None,
    "attention_head_dim": 1,
    "cross_attn_norm": True,
    "eps": 1e-06,
    "ffn_dim": 2,
    "freq_dim": 1,
    "image_dim": None,
    "in_channels": 1,
    "num_attention_heads": 1,
    "num_layers": 1,
    "out_channels": 1,
    "patch_size": [1, 1, 1],
    "pos_embed_seq_len": None,
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 4,
    "text_dim": 1,
}


def write_tiny_snapshot(
    tmp_path: Path,
    checkpoint_id: str = "tiny",
    config: dict[str, Any] = TINY_CONFIG,
    change: Callable[[dict[str, torch.Tensor]], None] = lambda state: None,
) -> dict[str, Any]:
    """Build a self-contained tiny manifest/snapshot for offline verification."""

    root = tmp_path / "snapshot"
    transformer = root / "transformer"
    transformer.mkdir(parents=True)
    (root / "vae").mkdir()
    (root / "README.md").write_bytes(real_file_bytes("wan2.1-t2v-1.3b", "README.md"))
    (transformer / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    schema = identity.expected_transformer_schema(config)
    names = sorted(schema)
    state: dict[str, torch.Tensor] = {}
    for index, name in enumerate(names):
        numel = 1
        for dim in schema[name].shape:
            numel *= dim
        values = torch.arange(numel, dtype=torch.float32).reshape(schema[name].shape)
        state[name] = (values * 0.03125 - 0.25 + index * 0.001).contiguous()
        if schema[name].dtype == "BF16":
            state[name] = state[name].bfloat16()
    change(state)
    names = sorted(state)
    split = len(names) // 2
    chunks = (names[:split], names[split:])
    weight_map: dict[str, str] = {}
    for number, chunk in enumerate(chunks, start=1):
        basename = f"diffusion_pytorch_model-{number:05d}-of-{len(chunks):05d}.safetensors"
        save_file(
            {name: state[name] for name in chunk},
            str(transformer / basename),
            metadata={"format": "pt"},
        )
        for name in chunk:
            weight_map[name] = basename
    total_size = sum(tensor.nbytes for tensor in state.values())
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )
    save_file(
        {"vae.weight": torch.tensor([1.0, 2.0], dtype=torch.float32)},
        str(root / "vae" / "diffusion_pytorch_model.safetensors"),
        metadata={"format": "pt"},
    )
    paths = sorted(
        {
            "README.md",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors.index.json",
            "vae/diffusion_pytorch_model.safetensors",
            *(f"transformer/{name}" for name in weight_map.values()),
        }
    )
    files = {path: _pin_entry(root, path, lfs=path.endswith(".safetensors")) for path in paths}
    manifest = {
        "schema_version": "wan-checkpoint-identity-v1",
        "checkpoints": {
            checkpoint_id: {
                "hf_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "revision": "0" * 40,
                "license": "Apache-2.0",
                "license_source": {
                    "path": "README.md",
                    "size_bytes": files["README.md"]["size_bytes"],
                    "sha256": files["README.md"]["sha256"],
                },
                "bf16_sha256": reference_digest_from_f32(state),
                "config": config,
                "files": files,
            }
        },
    }
    manifest_path = tmp_path / "checkpoint.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {
        "root": root,
        "manifest": manifest_path,
        "document": manifest,
        "state": state,
        "shards": sorted(transformer.glob("*.safetensors")),
    }
