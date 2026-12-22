# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview checkpoint identity and metadata validator (RFC #1114 row 01)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest

from rl_engine.models.magi2.checkpoint_identity import (
    ALL_COMPONENTS,
    EXPECTED_LICENSE_SPDX,
    PREVIEW_NUM_LAYERS,
    PREVIEW_NUM_SHARDS,
    PREVIEW_NUM_WEIGHT_KEYS,
    PREVIEW_TOTAL_SIZE_BYTES,
    PUBLISHED_BUNDLED_BINARY_ARTIFACTS,
    PUBLISHED_CODE_COMPONENT_HASHES,
    PUBLISHED_CONFIG_HASHES,
    PUBLISHED_INDEX_HASHES,
    PUBLISHED_PREVIEW_SHARDS,
    PUBLISHED_REFINER_SHARDS,
    PUBLISHED_TEXT_ENCODER_ARTIFACTS,
    SANDAI_CODE_REVISION,
    SANDAI_WEIGHTS_REVISION,
    CheckpointIdentityError,
    CheckpointIdentitySpec,
    detect_license_spdx_from_text,
    expected_preview_weight_keys,
    read_safetensors_header,
    sha256_file,
    validate_checkpoint_metadata,
    validate_local_checkpoint,
)

_DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8, "U8": 1}


def _make_real_preview_config() -> dict[str, Any]:
    """Mirror the released SandAI ``configs/magi2_preview.json`` structure (rev 073c84f)."""
    return {
        "engine_config": {
            "seed": 42,
            "load": "${MAGI2_CKPT_ROOT}/preview",
            "distributed_backend": "nccl",
            "cp_size": 8,
            "ep_size": 8,
            "cp_strategy": "cp_ulysses",
        },
        "arch_config": {
            "num_layers": 40,
            "hidden_size": 3072,
            "head_dim": 128,
            "num_query_groups": 24,
            "video_in_channels": 48,
            "audio_in_channels": 64,
            "text_in_channels": 5120,
            "params_dtype": "bfloat16",
            "intermediate_factor": 4,
            "mm_layers": [0, 1, 38, 39],
            "activation_type": "swiglu7",
            "attn_softcap": -1.0,
            "attn_gating": {"enable": True},
            "attn_sinks": {"enable": True, "sink_token_num": 1},
            "mhc_config": {"enable": True, "num_stream": 4, "alpha_init": 0.01},
            "moe_config": {
                "num_experts": 256,
                "top_k": 6,
                "score_func": "sigmoid",
                "route_norm": True,
                "route_scale": 4.9,
                "moe_layers": list(range(2, 38)),
                "expert_intermediate_size": 1280,
                "shared_expert_intermediate_size": 1280,
                "modality_specific_expert_intermediate_size": 1280,
                "num_heads": 12,
            },
        },
        "evaluation_config": {
            "fps": 12.5,
            "shift": 7.0,
            "vae_model_path": "${MAGI2_CKPT_ROOT}/vae",
            "txt_model_path": "${MAGI2_CKPT_ROOT}/text_encoder",
            "vae_stride": [8, 16, 16],
            "patch_size": [1, 1, 1],
            "z_dim": 48,
            "txt_encoder_type": "qwen35",
            "video_txt_guidance_scale": 5.0,
            "audio_txt_guidance_scale": 7.0,
            "use_cfg_trick": False,
            "use_dynamic_cfg": False,
            "use_negative_prompt": True,
            "use_ref_for_uncond": True,
            "use_turbo_vae": True,
            "student_config": "${MAGI2_CKPT_ROOT}/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json",
            "student_ckpt": "${MAGI2_CKPT_ROOT}/turbo_vae/checkpoint.ckpt",
            "num_inference_steps": 100,
            "data_proxy_config": {
                "t_patch_size": 1,
                "patch_size": 1,
                "spatial_rope_interpolation": "extra",
                "add_time_token": False,
                "time_channel_dim": 64,
                "time_aligned_rope": False,
                "audio_latent_fps": 25.0,
                "time_pos_fps": 3.125,
                "vae_first_latent_is_image": True,
                "video_fps": 25.0,
            },
        },
    }


def _make_valid_preview_index(
    num_shards: int = PREVIEW_NUM_SHARDS,
) -> tuple[dict[str, Any], list[str]]:
    keys = sorted(expected_preview_weight_keys())
    shards = [f"model-{i:05d}-of-{num_shards:05d}.safetensors" for i in range(1, num_shards + 1)]
    weight_map = {key: shards[idx % num_shards] for idx, key in enumerate(keys)}
    index = {
        "metadata": {"total_size": PREVIEW_TOTAL_SIZE_BYTES},
        "weight_map": weight_map,
    }
    return index, shards


def _write_safetensors(
    path: Path,
    entries: list[tuple[str, str, list[int]]],
    *,
    truncate_payload_bytes: int | None = None,
    trailing_bytes: int = 0,
) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, shape in entries:
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload_len = offset if truncate_payload_bytes is None else truncate_payload_bytes
    payload = b"\x00" * (payload_len + trailing_bytes)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def test_pinned_constants_shards_bundled_components_and_key_count() -> None:
    keys = expected_preview_weight_keys()
    assert len(keys) == PREVIEW_NUM_WEIGHT_KEYS == 1371
    assert SANDAI_CODE_REVISION == "073c84f2102ec3c9287623113a103c14402770ad"
    assert SANDAI_WEIGHTS_REVISION == "2dea51b64db47ee5b4402d36fd90829a0c58913b"
    assert EXPECTED_LICENSE_SPDX == "Apache-2.0"
    assert len(PUBLISHED_PREVIEW_SHARDS) == 56
    assert len(PUBLISHED_REFINER_SHARDS) == 3
    assert len(PUBLISHED_TEXT_ENCODER_ARTIFACTS) == 12  # 11 shards + tokenizer.json
    assert "vae/Wan2.2_VAE.pth" in PUBLISHED_BUNDLED_BINARY_ARTIFACTS
    assert "turbo_vae/checkpoint.ckpt" in PUBLISHED_BUNDLED_BINARY_ARTIFACTS
    assert "stable-audio-open-1.0/model.safetensors" in PUBLISHED_BUNDLED_BINARY_ARTIFACTS
    assert "configs/magi2_preview.json" in PUBLISHED_CONFIG_HASHES
    assert "preview/model.safetensors.index.json" in PUBLISHED_INDEX_HASHES
    assert "inference/model/magi2_preview.py" in PUBLISHED_CODE_COMPONENT_HASHES

    # Every one of the 1,371 Preview keys resolves to an exact pinned (dtype, shape).
    spec = CheckpointIdentitySpec()
    for key in keys:
        t_spec = spec.expected_preview_tensor_spec(key)
        assert t_spec is not None, f"missing tensor spec for {key}"


def test_valid_metadata_distinguishes_indexed_vs_verified_shards_and_per_component_licenses() -> (
    None
):
    config = _make_real_preview_config()
    index, shards = _make_valid_preview_index()
    one_path = "configs/magi2_preview.json"
    one_hash = PUBLISHED_CONFIG_HASHES[one_path]

    # Without available_shards or preview_dir, indexed_shards=56 but verified_shards=0.
    meta_only = validate_checkpoint_metadata(
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        preview_config=config,
        preview_index=index,
        locally_verified_hashes={one_path: one_hash},
        code_license_spdx="Apache-2.0",
        weights_license_spdx="Apache-2.0",
        license_sources=("code:LICENSE", "weights:README.md"),
    )
    assert meta_only.valid is True
    assert meta_only.indexed_shards == PREVIEW_NUM_SHARDS
    assert meta_only.verified_shards == 0
    assert meta_only.checked_weight_keys == PREVIEW_NUM_WEIGHT_KEYS

    # With available_shards supplied, verified_shards reflects the 56 verified shard names.
    report = validate_checkpoint_metadata(
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        preview_config=config,
        preview_index=index,
        available_shards=shards,
        locally_verified_hashes={one_path: one_hash},
        code_license_spdx="Apache-2.0",
        weights_license_spdx="Apache-2.0",
        license_sources=("code:LICENSE", "weights:README.md"),
    )
    assert report.valid is True
    assert report.indexed_shards == PREVIEW_NUM_SHARDS
    assert report.verified_shards == PREVIEW_NUM_SHARDS
    assert report.license_check.passed is True
    assert report.license_check.checked_sources == ("code:LICENSE", "weights:README.md")

    # Per-component licenses explicitly record stable-audio-community without blocking validation.
    lic_by_comp = {rec.component: rec for rec in report.license_check.component_licenses}
    assert lic_by_comp["code"].license_spdx == "Apache-2.0"
    assert lic_by_comp["preview"].license_spdx == "Apache-2.0"
    assert lic_by_comp["stable_audio"].license_spdx == "stable-audio-community"
    assert "stable-audio-open-1.0" in lic_by_comp["stable_audio"].source

    # Strict separation: only 1 hash locally verified; all shards stay published_only.
    assert dict(report.locally_verified_hashes) == {one_path: one_hash}
    by_path = {entry.path: entry for entry in report.hash_entries}
    assert by_path[one_path].status == "verified"
    assert by_path[one_path].repo == "code"
    assert by_path["preview/model-00001-of-00056.safetensors"].status == "published_only"
    assert by_path["preview/model-00001-of-00056.safetensors"].local_sha256 is None
    assert by_path["preview/model-00001-of-00056.safetensors"].repo == "weights"

    parsed = json.loads(report.to_json())
    assert parsed["valid"] is True
    assert parsed["indexed_shards"] == 56
    assert parsed["verified_shards"] == 56


def test_rejects_wrong_revisions_and_missing_either_license_source() -> None:
    config = _make_real_preview_config()
    index, shards = _make_valid_preview_index()

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_checkpoint_metadata(
            code_revision="1" * 40,
            weights_revision="2" * 40,
            preview_config=config,
            preview_index=index,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
            weights_license_spdx="Apache-2.0",
        )
    codes = {issue.code for issue in exc_info.value.issues}
    assert "code_revision_mismatch" in codes
    assert "weights_revision_mismatch" in codes

    # Code LICENSE alone without weights README.md must fail.
    with pytest.raises(CheckpointIdentityError) as exc_no_weights_lic:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
            weights_license_spdx=None,
            license_sources=("code:LICENSE",),
        )
    assert any(
        i.code == "license_mismatch" and "weights:README.md" in i.message
        for i in exc_no_weights_lic.value.issues
    )


def test_rejects_missing_shards_missing_keys_and_path_traversal() -> None:
    config = _make_real_preview_config()
    index, shards = _make_valid_preview_index()

    removed = shards[-2:]
    with pytest.raises(CheckpointIdentityError) as exc_shard:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index,
            available_shards=shards[:-2],
            code_license_spdx="Apache-2.0",
            weights_license_spdx="Apache-2.0",
        )
    assert any(
        i.code == "missing_shard"
        and "missing 2" in i.message
        and all(name in i.message for name in removed)
        for i in exc_shard.value.issues
    )

    index_missing_key = copy.deepcopy(index)
    del index_missing_key["weight_map"]["block.layers.2.mlp.moe_mlp.W_gate"]
    with pytest.raises(CheckpointIdentityError) as exc_key:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index_missing_key,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
            weights_license_spdx="Apache-2.0",
        )
    assert any(
        i.code == "missing_weight_key" and "block.layers.2.mlp.moe_mlp.W_gate" in i.message
        for i in exc_key.value.issues
    )

    for bad_name in ("../evil.safetensors", "model\x00.safetensors", "shard_0.safetensors"):
        index_bad = copy.deepcopy(index)
        index_bad["weight_map"]["pre_adapter.rope.bands"] = bad_name
        with pytest.raises(CheckpointIdentityError) as exc_bad:
            validate_checkpoint_metadata(
                code_revision=SANDAI_CODE_REVISION,
                weights_revision=SANDAI_WEIGHTS_REVISION,
                preview_config=config,
                preview_index=index_bad,
                available_shards=shards,
                code_license_spdx="Apache-2.0",
                weights_license_spdx="Apache-2.0",
            )
        assert any(
            i.code == "invalid_shard_name"
            and "pre_adapter.rope.bands" in i.field
            and repr(bad_name) in i.message
            for i in exc_bad.value.issues
        )


def test_rejects_incompatible_config_including_gating_sinks_and_shared_expert_size() -> None:
    index, shards = _make_valid_preview_index()
    bad_cfg = _make_real_preview_config()
    bad_cfg["arch_config"]["num_layers"] = 30
    bad_cfg["arch_config"]["attn_gating"]["enable"] = False
    bad_cfg["arch_config"]["attn_sinks"]["enable"] = False
    bad_cfg["arch_config"]["moe_config"]["shared_expert_intermediate_size"] = 640
    bad_cfg["arch_config"]["moe_config"]["modality_specific_expert_intermediate_size"] = 640
    bad_cfg["arch_config"]["mhc_config"]["num_stream"] = 2
    bad_cfg["evaluation_config"]["data_proxy_config"]["add_time_token"] = True

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=bad_cfg,
            preview_index=index,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
            weights_license_spdx="Apache-2.0",
        )
    fields = {issue.field for issue in exc_info.value.issues}
    assert "config.arch_config.num_layers" in fields
    assert "config.arch_config.attn_gating" in fields
    assert "config.arch_config.attn_sinks" in fields
    assert "config.arch_config.moe_config.shared_expert_intermediate_size" in fields
    assert "config.arch_config.moe_config.modality_specific_expert_intermediate_size" in fields
    assert "config.arch_config.mhc_config" in fields
    assert "config.evaluation_config.data_proxy_config.add_time_token" in fields


def test_local_validation_rejects_fake_placeholder_truncated_extra_and_missing_bundled_components(
    tmp_path: Path,
) -> None:
    """Covers reviewer repros: fake F32 [1] shards, truncated shards, extra tensors,
    missing bundled components, component scoping (`not_checked`), opt-in `hash_weights`,
    and requiring both `code:LICENSE` and `weights:README.md`."""
    code_dir = tmp_path / "code"
    weights_dir = tmp_path / "weights"
    (code_dir / "configs").mkdir(parents=True)
    (code_dir / "inference/model").mkdir(parents=True)
    (weights_dir / "preview").mkdir(parents=True)
    (weights_dir / "refiner").mkdir(parents=True)
    (weights_dir / "text_encoder").mkdir(parents=True)
    (weights_dir / "vae").mkdir(parents=True)
    (weights_dir / "turbo_vae").mkdir(parents=True)
    (weights_dir / "stable-audio-open-1.0").mkdir(parents=True)

    cfg = _make_real_preview_config()
    cfg_path = code_dir / "configs/magi2_preview.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    comp_path = code_dir / "inference/model/magi2_preview.py"
    comp_path.write_text("# pinned code\n", encoding="utf-8")
    (code_dir / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\n", encoding="utf-8"
    )
    (weights_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\n# MAGI-2\n", encoding="utf-8"
    )

    # Create a tiny valid 1-shard synthetic spec whose keys use real canonical small tensors
    # (`pre_adapter.rope.bands` F32 (16,) and `block.layers.0.mhc_alpha_pre_attn` F32 (1,))
    # so we can test REAL canonical dtype+shape checking + exact byte size checking on CPU.
    real_small_entries = [
        ("pre_adapter.rope.bands", "F32", [16]),
        ("block.layers.0.mhc_alpha_pre_attn", "F32", [1]),
    ]
    shard_name = "model-00001-of-00001.safetensors"
    shard_path = weights_dir / "preview" / shard_name
    _write_safetensors(shard_path, real_small_entries)
    shard_size = shard_path.stat().st_size
    shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()

    index = {
        "metadata": {"total_size": 68},
        "weight_map": {name: shard_name for name, _, _ in real_small_entries},
    }
    index_path = weights_dir / "preview/model.safetensors.index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    # Bundled component files.
    vae_path = weights_dir / "vae/Wan2.2_VAE.pth"
    tvae_path = weights_dir / "turbo_vae/checkpoint.ckpt"
    audio_path = weights_dir / "stable-audio-open-1.0/model.safetensors"
    ref_path = weights_dir / "refiner/model-00001-of-00003.safetensors"
    te_path = weights_dir / "text_encoder/model.safetensors-00001-of-00011.safetensors"
    for p, content in (
        (vae_path, b"wan22-vae-bytes"),
        (tvae_path, b"turbo-vae-bytes"),
        (audio_path, b"stable-audio-bytes"),
        (ref_path, b"refiner-shard-bytes"),
        (te_path, b"text-encoder-bytes"),
    ):
        p.write_bytes(content)

    # Build a small-key spec that still enforces exact canonical Preview tensor dtype/shape.
    class _SmallCanonicalSpec(CheckpointIdentitySpec):
        def expected_preview_keys(self) -> frozenset[str]:
            return frozenset(name for name, _, _ in real_small_entries)

    spec = _SmallCanonicalSpec(
        published_config_hashes={"configs/magi2_preview.json": sha256_file(cfg_path)},
        published_index_hashes={"preview/model.safetensors.index.json": sha256_file(index_path)},
        published_code_component_hashes={
            "inference/model/magi2_preview.py": sha256_file(comp_path)
        },
        published_preview_shards={f"preview/{shard_name}": (shard_size, shard_sha)},
        published_refiner_shards={
            "refiner/model-00001-of-00003.safetensors": (
                ref_path.stat().st_size,
                sha256_file(ref_path),
            )
        },
        published_text_encoder_artifacts={
            "text_encoder/model.safetensors-00001-of-00011.safetensors": (
                te_path.stat().st_size,
                sha256_file(te_path),
            )
        },
        published_bundled_binary_artifacts={
            "vae/Wan2.2_VAE.pth": (vae_path.stat().st_size, sha256_file(vae_path)),
            "turbo_vae/checkpoint.ckpt": (tvae_path.stat().st_size, sha256_file(tvae_path)),
            "stable-audio-open-1.0/model.safetensors": (
                audio_path.stat().st_size,
                sha256_file(audio_path),
            ),
        },
        expected_num_shards=1,
        expected_total_size_bytes=68,
        check_tensor_specs=True,
    )

    # 1. Valid local checkout with hash_weights=False: passes, shards stay `published_only`.
    ok_report = validate_local_checkpoint(
        code_dir=code_dir,
        weights_dir=weights_dir,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        inspect_shard_headers=True,
        hash_weights=False,
        spec=spec,
    )
    assert ok_report.valid is True
    assert ok_report.indexed_shards == 1
    assert ok_report.verified_shards == 1
    by_path = {e.path: e for e in ok_report.hash_entries}
    assert by_path[f"preview/{shard_name}"].status == "published_only"
    assert by_path[f"preview/{shard_name}"].local_sha256 is None
    assert by_path[f"preview/{shard_name}"].local_size_bytes == shard_size
    assert all(c.status == "verified" for c in ok_report.component_checks)

    # 2. Opt-in hash_weights=True verifies full shard & bundled component hashes.
    hashed_report = validate_local_checkpoint(
        code_dir=code_dir,
        weights_dir=weights_dir,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        inspect_shard_headers=True,
        hash_weights=True,
        spec=spec,
    )
    assert hashed_report.valid is True
    by_path_h = {e.path: e for e in hashed_report.hash_entries}
    assert by_path_h[f"preview/{shard_name}"].status == "verified"
    assert by_path_h["vae/Wan2.2_VAE.pth"].status == "verified"

    # 3. Missing bundled components fail by default, OR are marked `not_checked` when omitted.
    vae_path.unlink()
    audio_path.unlink()
    with pytest.raises(CheckpointIdentityError) as exc_bundled:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            spec=spec,
        )
    missing_fields = {
        i.field for i in exc_bundled.value.issues if i.code == "missing_published_artifact"
    }
    assert "vae/Wan2.2_VAE.pth" in missing_fields
    assert "stable-audio-open-1.0/model.safetensors" in missing_fields

    scoped_report = validate_local_checkpoint(
        code_dir=code_dir,
        weights_dir=weights_dir,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        components=("code", "preview"),
        spec=spec,
    )
    assert scoped_report.valid is True
    comp_map = {c.component: c.status for c in scoped_report.component_checks}
    assert comp_map["code"] == "verified"
    assert comp_map["preview"] == "verified"
    for skipped in ("refiner", "text_encoder", "vae", "turbo_vae", "stable_audio"):
        assert comp_map[skipped] == "not_checked"
    assert set(comp_map) == set(ALL_COMPONENTS)
    vae_path.write_bytes(b"wan22-vae-bytes")
    audio_path.write_bytes(b"stable-audio-bytes")

    # 4. Fake placeholder shard (wrong shape [1] & wrong dtype BF16) is rejected!
    _write_safetensors(
        shard_path,
        [
            ("pre_adapter.rope.bands", "BF16", [1]),
            ("block.layers.0.mhc_alpha_pre_attn", "BF16", [1]),
        ],
    )
    with pytest.raises(CheckpointIdentityError) as exc_fake:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            components=("code", "preview"),
            spec=spec,
        )
    fake_codes = {i.code for i in exc_fake.value.issues}
    assert "file_size_mismatch" in fake_codes
    assert "incompatible_tensor_dtype" in fake_codes
    assert "incompatible_tensor_shape" in fake_codes

    # 5. Shard truncated right after header is rejected with invalid_shard_offsets.
    _write_safetensors(shard_path, real_small_entries, truncate_payload_bytes=0)
    with pytest.raises(CheckpointIdentityError) as exc_trunc:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            components=("code", "preview"),
            spec=spec,
        )
    assert any(i.code == "invalid_shard_offsets" for i in exc_trunc.value.issues)

    # 6. Extra unindexed tensor in shard header is rejected with unexpected_weight_key.
    _write_safetensors(
        shard_path,
        real_small_entries + [("extra.rogue.tensor", "F32", [1])],
    )
    with pytest.raises(CheckpointIdentityError) as exc_extra:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            components=("code", "preview"),
            spec=spec,
        )
    assert any(i.code == "unexpected_weight_key" for i in exc_extra.value.issues)

    # 7. Restore valid shard; missing weights README.md must fail even when code LICENSE is valid.
    _write_safetensors(shard_path, real_small_entries)
    (weights_dir / "README.md").unlink()
    with pytest.raises(CheckpointIdentityError) as exc_readme:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            components=("code", "preview"),
            spec=spec,
        )
    assert any(
        i.code == "license_mismatch" and "weights:README.md" in i.message
        for i in exc_readme.value.issues
    )


def test_safetensors_header_reader_and_license_detector_edge_cases(tmp_path: Path) -> None:
    bad_file = tmp_path / "trunc.safetensors"
    bad_file.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        read_safetensors_header(bad_file)

    huge_hdr = tmp_path / "huge.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", 1024 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="invalid header length"):
        read_safetensors_header(huge_hdr)

    short_hdr = tmp_path / "short.safetensors"
    short_hdr.write_bytes(struct.pack("<Q", 1000) + b"{}")
    with pytest.raises(ValueError, match="exceeds"):
        read_safetensors_header(short_hdr)

    assert detect_license_spdx_from_text("---\nlicense: apache-2.0\n---\n") == "Apache-2.0"
    assert (
        detect_license_spdx_from_text("   Apache License\nVersion 2.0, January 2004")
        == "Apache-2.0"
    )
    assert detect_license_spdx_from_text("Proprietary license") is None
    assert PREVIEW_NUM_LAYERS == 40
