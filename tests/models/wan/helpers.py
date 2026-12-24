# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared offline helpers for Wan checkpoint identity tests."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from rl_engine.models.wan import checkpoint_identity as identity
from rl_engine.models.wan import (
    CheckpointProfile,
    PinnedFile,
    TensorSpec,
    expected_transformer_schema,
    load_checkpoint_profile,
    read_safetensors_header,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "tests" / "data" / "wan"


def real_files_dir(checkpoint_id: str) -> Path:
    return DATA_DIR / "files" / checkpoint_id


def real_file_bytes(checkpoint_id: str, rel_path: str) -> bytes:
    return (real_files_dir(checkpoint_id) / rel_path).read_bytes()


def real_json(checkpoint_id: str, rel_path: str) -> Any:
    return identity.parse_strict_json_bytes(
        real_file_bytes(checkpoint_id, rel_path), label=rel_path
    )


def recorded_header_bytes(checkpoint_id: str, shard_path: str) -> bytes:
    name = shard_path.replace("/", "__") + ".header.bin"
    return (DATA_DIR / "headers" / checkpoint_id / name).read_bytes()


def load_real_headers(checkpoint_id: str, *, transformer_only: bool = False) -> dict[str, Any]:
    profile = load_checkpoint_profile(checkpoint_id)
    headers: dict[str, Any] = {}
    for path in sorted(profile.files, key=lambda p: p.encode("utf-8")):
        pinned = profile.files[path]
        if not path.endswith(".safetensors"):
            continue
        if transformer_only and pinned.role != "transformer_weight":
            continue
        headers[path] = read_safetensors_header(
            recorded_header_bytes(checkpoint_id, path),
            label=path,
            expected_file_size=pinned.size_bytes,
        )
    return headers


def write_sparse_file(path: Path, prefix: bytes, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(prefix)
        handle.truncate(size)


def make_sparse_snapshot(
    root: Path, checkpoint_id: str, *, full_repo: bool = False
) -> tuple[Path, CheckpointProfile]:
    profile = load_checkpoint_profile(checkpoint_id)
    root.mkdir(parents=True, exist_ok=True)
    transformer_required = {
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    }
    for path, pinned in profile.files.items():
        if full_repo:
            if path.endswith(".safetensors"):
                write_sparse_file(
                    root / path, recorded_header_bytes(checkpoint_id, path), pinned.size_bytes
                )
            elif pinned.sha256_source == "hf_lfs_oid":
                write_sparse_file(root / path, b"", pinned.size_bytes)
            else:
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(real_files_dir(checkpoint_id) / path, dest)
        else:
            if path in transformer_required:
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(real_files_dir(checkpoint_id) / path, dest)
            elif pinned.role == "transformer_weight":
                write_sparse_file(
                    root / path, recorded_header_bytes(checkpoint_id, path), pinned.size_bytes
                )
    return root, profile


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_f32_to_bf16_bits(value: float) -> int:
    """Independent pure-bit RNE reference for finite F32 values."""

    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("reference expects finite F32 input")
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    out = (rounded >> 16) & 0xFFFF
    if (out & 0x7F80) == 0x7F80 and (out & 0x7F) == 0:
        raise OverflowError("rounded to BF16 infinity")
    return out


def reference_bf16_tensor_digest(
    tensors: dict[str, torch.Tensor],
    *,
    checkpoint_id: str,
    precision_map_id: str = identity.PRECISION_MAP_ID,
    digest_spec: str = identity.BF16_DIGEST_SPEC,
) -> str:
    records: dict[str, bytes] = {}
    names_shapes: dict[str, tuple[int, ...]] = {}
    for name, tensor in tensors.items():
        shape = tuple(int(dim) for dim in tensor.shape)
        names_shapes[name] = shape
        values = tensor.detach().cpu().contiguous().reshape(-1).tolist()
        raw = bytearray()
        for value in values:
            bf16 = reference_f32_to_bf16_bits(float(value))
            raw.extend(struct.pack("<H", bf16))
        name_bytes = name.encode("utf-8")
        h = hashlib.sha256()
        h.update(struct.pack("<I", len(name_bytes)))
        h.update(name_bytes)
        h.update(struct.pack("<B", len(shape)))
        for dim in shape:
            h.update(struct.pack("<Q", dim))
        h.update(b"BF16")
        h.update(struct.pack("<Q", len(raw)))
        h.update(bytes(raw))
        records[name] = h.digest()
    final = hashlib.sha256()
    final.update(digest_spec.encode("utf-8") + b"\x00")
    pm = precision_map_id.encode("utf-8")
    ck = checkpoint_id.encode("utf-8")
    final.update(struct.pack("<I", len(pm)))
    final.update(pm)
    final.update(struct.pack("<I", len(ck)))
    final.update(ck)
    final.update(struct.pack("<Q", len(records)))
    for name in sorted(records, key=lambda k: k.encode("utf-8")):
        nb = name.encode("utf-8")
        final.update(struct.pack("<I", len(nb)))
        final.update(nb)
        final.update(records[name])
    return final.hexdigest()


def make_precision_map(
    tensor_count: int,
    payload_bytes: int,
    digest: str | None = None,
) -> dict[str, Any]:
    return {
        "precision_map_id": identity.PRECISION_MAP_ID,
        "source_dtype": "F32",
        "target_dtype": "BF16",
        "rounding": "round-to-nearest-even",
        "scope": identity.BF16_SCOPE,
        "tensor_count": tensor_count,
        "bf16_payload_bytes": payload_bytes // 2,
        "bf16_digest_spec": identity.BF16_DIGEST_SPEC,
        "bf16_tensor_digest": digest,
    }


def make_tiny_profile(
    transformer_tensors: dict[str, TensorSpec],
    *,
    checkpoint_id: str = "wan-test-tiny",
    digest: str | None = None,
) -> CheckpointProfile:
    payload = identity._tensor_payload_bytes(transformer_tensors)
    precision = make_precision_map(len(transformer_tensors), payload, digest)
    return CheckpointProfile(
        checkpoint_id=checkpoint_id,
        hf_repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        revision="0" * 40,
        license="Apache-2.0",
        config_fingerprint={},
        files={},
        transformer_tensors=transformer_tensors,
        precision_map=precision,
    )


@dataclass
class TinyCheckpoint:
    profile: CheckpointProfile
    root: Path
    state_dict: dict[str, torch.Tensor]
    shards: list[Path]
    digest: str
    config: dict[str, Any]
    index: dict[str, Any]


def build_tiny_checkpoint(
    tmp_path: Path,
    *,
    digest_pin: str | None | object = "computed",
    shard_count: int = 2,
    checkpoint_id: str = "wan2.2-ti2v-5b",
) -> TinyCheckpoint:
    """Build a tiny 5B-geometry-matching profile and real small safetensors snapshot."""

    root = tmp_path / "tiny_snapshot"
    transformer_cfg = {
        "_class_name": "WanTransformer3DModel",
        "_diffusers_version": "0.0.0-tiny",
        "added_kv_proj_dim": None,
        "attention_head_dim": 2,
        "cross_attn_norm": True,
        "eps": 1e-06,
        "ffn_dim": 4,
        "freq_dim": 2,
        "image_dim": None,
        "in_channels": 48,
        "num_attention_heads": 1,
        "num_layers": 1,
        "out_channels": 48,
        "patch_size": [1, 2, 2],
        "pos_embed_seq_len": None,
        "qk_norm": "rms_norm_across_heads",
        "rope_max_seq_len": 1024,
        "text_dim": 2,
    }
    pipeline_cfg = real_json(checkpoint_id, "model_index.json")
    vae_config = real_json(checkpoint_id, "vae/config.json")
    vae_raw = dict(vae_config)
    vae_raw["latents_mean"] = {"type": "float_list", "length": 48}
    vae_raw["latents_std"] = {"type": "float_list", "length": 48}
    scheduler_cfg = real_json(checkpoint_id, "scheduler/scheduler_config.json")
    text_encoder_cfg = real_json(checkpoint_id, "text_encoder/config.json")
    schema = expected_transformer_schema(transformer_cfg, model_index=pipeline_cfg)
    state_dict: dict[str, torch.Tensor] = {}
    for index, name in enumerate(sorted(schema, key=lambda k: k.encode("utf-8"))):
        spec = schema[name]
        numel = math.prod(spec.shape) if spec.shape else 1
        values = torch.arange(numel, dtype=torch.float32).reshape(spec.shape)
        state_dict[name] = (values * 0.03125 - 0.5 + index * 0.001).contiguous()

    base_profile = make_tiny_profile(schema, checkpoint_id=checkpoint_id, digest=None)
    reference_digest = reference_bf16_tensor_digest(
        state_dict, checkpoint_id=checkpoint_id
    )
    if digest_pin == "computed":
        pinned_digest: str | None = reference_digest
    elif digest_pin is None:
        pinned_digest = None
    else:
        pinned_digest = str(digest_pin)
    precision = make_precision_map(
        len(schema), base_profile.precision_map["bf16_payload_bytes"] * 2, pinned_digest
    )

    transformer_dir = root / "transformer"
    transformer_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(schema, key=lambda k: k.encode("utf-8"))
    split = max(1, len(names) // shard_count)
    chunks = [names[i : i + split] for i in range(0, len(names), split)]
    if len(chunks) > shard_count:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    if len(chunks) < shard_count:
        raise AssertionError("not enough tensors to split into requested shard_count")
    shard_paths: list[Path] = []
    weight_map: dict[str, str] = {}
    files: dict[str, PinnedFile] = {}
    for number, chunk in enumerate(chunks, start=1):
        basename = f"diffusion_pytorch_model-{number:05d}-of-{len(chunks):05d}.safetensors"
        path = transformer_dir / basename
        save_file({name: state_dict[name] for name in chunk}, str(path), metadata={"format": "pt"})
        rel_path = f"transformer/{basename}"
        shard_paths.append(path)
        for name in chunk:
            weight_map[name] = basename
        header = read_safetensors_header(
            path, label=rel_path, expected_file_size=path.stat().st_size
        )
        files[rel_path] = PinnedFile(
            path=rel_path,
            size_bytes=path.stat().st_size,
            sha256=_sha256_file(path),
            sha256_source="computed_at_revision",
            role="transformer_weight",
            header_bytes=header.header_bytes,
            header_sha256=header.header_sha256,
            tensor_count=len(header.tensors),
            tensor_layout_sha256=identity.tensor_layout_sha256(header.tensors),
            dtypes=("F32",),
        )
    payload = identity._tensor_payload_bytes(schema)
    index_doc = {"metadata": {"total_size": payload}, "weight_map": weight_map}
    config_path = transformer_dir / "config.json"
    config_path.write_text(json.dumps(transformer_cfg, indent=2, sort_keys=True) + "\n")
    index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
    index_path.write_text(json.dumps(index_doc, indent=2, sort_keys=True) + "\n")
    real_vae_config_path = root / "vae" / "config.json"
    real_vae_config_path.parent.mkdir(parents=True, exist_ok=True)
    real_vae_config_path.write_text(json.dumps(vae_config, indent=2, sort_keys=True) + "\n")
    for rel_path, role in (
        ("transformer/config.json", "transformer_config"),
        ("transformer/diffusion_pytorch_model.safetensors.index.json", "transformer_index"),
        ("vae/config.json", "vae_config"),
    ):
        path = root / rel_path
        files[rel_path] = PinnedFile(
            path=rel_path,
            size_bytes=path.stat().st_size,
            sha256=_sha256_file(path),
            sha256_source="computed_at_revision",
            role=role,
        )
    config_fingerprint = {
        "pipeline": {"raw_fields": pipeline_cfg, "derived": {}},
        "transformer": {
            "raw_fields": transformer_cfg,
            "derived": {
                "inner_dim": transformer_cfg["num_attention_heads"]
                * transformer_cfg["attention_head_dim"]
            },
        },
        "vae": {
            "raw_fields": vae_raw,
            "derived": {
                "latent_spatial_stride": 16,
                "latent_temporal_stride": 4,
            },
        },
        "scheduler": {"raw_fields": scheduler_cfg, "derived": {}},
        "text_encoder": {"raw_fields": text_encoder_cfg, "derived": {}},
    }
    profile = CheckpointProfile(
        checkpoint_id=checkpoint_id,
        hf_repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        revision="b8fff7315c768468a5333511427288870b2e9635",
        license="Apache-2.0",
        config_fingerprint=config_fingerprint,
        files=files,
        transformer_tensors=schema,
        precision_map=precision,
    )
    return TinyCheckpoint(
        profile=profile,
        root=root,
        state_dict=state_dict,
        shards=shard_paths,
        digest=reference_digest,
        config=transformer_cfg,
        index=index_doc,
    )
