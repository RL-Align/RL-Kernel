# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pinned checkpoint identity and metadata-only validator for MAGI-2 Preview.

Implements RFC #1114 row 01 (``checkpoint_identity``):
- Pins upstream SandAI code revision (``073c84f...``), HuggingFace weights revision
  (``2dea51b...``), published config/index/component SHA-256 digests, and license
  expectations (``Apache-2.0``).
- Separates published reference hashes from locally verified hashes computed during a
  validation run (published hashes are never copied into locally verified fields).
- Performs fast metadata-only validation without loading multi-GB weight tensors:
  checks revisions, license files, architecture/MoE/mHC/evaluation config invariants,
  safetensors index completeness, shard presence, and optional zero-copy safetensors
  JSON header inspection (rejecting path traversal, missing shards/keys, and
  incompatible layer/expert metadata with actionable errors).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Pinned upstream revisions & license expectations (RFC #1114 §2)
# ---------------------------------------------------------------------------

MODEL_ID = "magi2-preview-114b"
SANDAI_CODE_REPO = "https://github.com/SandAI-org/MAGI-2-preview"
SANDAI_CODE_REVISION = "073c84f2102ec3c9287623113a103c14402770ad"
SANDAI_WEIGHTS_REPO = "sand-ai/MAGI-2-preview"
SANDAI_WEIGHTS_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
EXPECTED_LICENSE_SPDX = "Apache-2.0"

# ---------------------------------------------------------------------------
# Published SHA-256 digests for pinned SandAI code & HuggingFace metadata
# (verified against 073c84f2102ec3c9287623113a103c14402770ad and
# 2dea51b64db47ee5b4402d36fd90829a0c58913b)
# ---------------------------------------------------------------------------

PUBLISHED_CONFIG_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "configs/magi2_preview.json": (
            "7d521d49a683b954da00d52ffcd5d744a187954385df1be008f2cf3d8322c447"
        ),
        "configs/magi2_refiner.json": (
            "6994052419231c4818e4d882b80262323fadf5a329b3e9d53de02f57b3afe8bd"
        ),
        "text_encoder/config.json": (
            "f8d190c5b89c1521220f935d2567a587d6e291ed69066a45a106560b05a2174c"
        ),
        "stable-audio-open-1.0/model_config.json": (
            "09c80cd36688fdcd4ba954dce3b86b3812da85eec9c2e60bbd7e5ff54e1e1c69"
        ),
        "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json": (
            "f3e02e4eba5f1cb5bd3fffb7fa464029e87d0a3a26ec8dd419fe65182b3df103"
        ),
    }
)

PUBLISHED_INDEX_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "preview/model.safetensors.index.json": (
            "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c"
        ),
        "refiner/model.safetensors.index.json": (
            "bca7b9232333ccdc42903b841f7c9a68bb8fb115ac1ea91877002e6ccc0a01d7"
        ),
        "text_encoder/model.safetensors.index.json": (
            "b3737e9d00bda0e37f0b873629d98bf9b407bef35735b9193c23d9844bcc96a6"
        ),
    }
)

PUBLISHED_CODE_COMPONENT_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "inference/common/magi2_config.py": (
            "f26314e2bae6edf0a519cd10ffff8e8b69ae871b522499fd10fd458b302d1ee7"
        ),
        "inference/model/magi2_preview.py": (
            "8177d7e9eff9382bd842f8b430a58edd773c4856f06c9e37dafd9764aeb500f9"
        ),
        "inference/model/magi2_refiner.py": (
            "41bc5998b3b39385838dcd780d459a20c42ea2c01c73b13a65f59ff50676ca35"
        ),
        "inference/pipeline/sampler.py": (
            "6e927a1cbb226528fb10761262c03d6d52e8d7ef085f13051324fa6edcd6f3a3"
        ),
        "inference/pipeline/inference_engine.py": (
            "3c09469297d68d47379271e26b4f5e3213836c68c9876dac01c2adad104dfd79"
        ),
        "inference/pipeline/pipeline.py": (
            "42d99d9bccb83a527496c6eb7ac8f5beb3db30d29352d9d7a09441f9aed7d32e"
        ),
        "inference/infra/checkpoint/magi2_checkpointing.py": (
            "99dfb47caa284e5398b6431b60431f5fc9b181f7c903f8d9da20220b191701f5"
        ),
        "inference/infra/checkpoint/load_checkpoint.py": (
            "c1f71a674846d751f41efd49c0c5ff51ed04e87fcbe83f7919cd0ec5745fe256"
        ),
    }
)

# ---------------------------------------------------------------------------
# Released MAGI-2 Preview architecture & weight index contract
# ---------------------------------------------------------------------------

PREVIEW_NUM_LAYERS = 40
PREVIEW_HIDDEN_SIZE = 3072
PREVIEW_HEAD_DIM = 128
PREVIEW_NUM_QUERY_GROUPS = 24
PREVIEW_VIDEO_IN_CHANNELS = 48
PREVIEW_AUDIO_IN_CHANNELS = 64
PREVIEW_TEXT_IN_CHANNELS = 5120
PREVIEW_PARAMS_DTYPE = "bfloat16"
PREVIEW_ACTIVATION_TYPE = "swiglu7"
PREVIEW_MM_LAYERS: tuple[int, ...] = (0, 1, 38, 39)
PREVIEW_MOE_LAYERS: tuple[int, ...] = tuple(range(2, 38))
PREVIEW_MHC_NUM_STREAMS = 4
PREVIEW_MOE_NUM_HEADS = 12
PREVIEW_MOE_NUM_EXPERTS = 256
PREVIEW_MOE_TOP_K = 6
PREVIEW_MOE_SCORE_FUNC = "sigmoid"
PREVIEW_MOE_ROUTE_NORM = True
PREVIEW_MOE_ROUTE_SCALE = 4.9
PREVIEW_MOE_EXPERT_INTERMEDIATE_SIZE = 1280
PREVIEW_NUM_INFERENCE_STEPS = 100
PREVIEW_SHIFT = 7.0
PREVIEW_VIDEO_CFG_SCALE = 5.0
PREVIEW_AUDIO_CFG_SCALE = 7.0
PREVIEW_NUM_SHARDS = 56
PREVIEW_NUM_WEIGHT_KEYS = 1371
PREVIEW_TOTAL_SIZE_BYTES = 228107858176

PREVIEW_NON_LAYER_KEYS: tuple[str, ...] = (
    "post_adapter.final_linear_audio.weight",
    "post_adapter.final_linear_video.weight",
    "post_adapter.final_norm_audio.weight",
    "post_adapter.final_norm_video.weight",
    "pre_adapter.audio_embedder.bias",
    "pre_adapter.audio_embedder.weight",
    "pre_adapter.rope.bands",
    "pre_adapter.text_embedder.bias",
    "pre_adapter.text_embedder.weight",
    "pre_adapter.video_embedder.bias",
    "pre_adapter.video_embedder.weight",
)

_COMMON_LAYER_SUFFIXES: tuple[str, ...] = (
    "attention.k_norm.weight",
    "attention.linear_g.weight",
    "attention.linear_proj.weight",
    "attention.linear_qkv.weight",
    "attention.pre_norm.weight",
    "attention.q_norm.weight",
    "attention.sinks",
    "mhc_alpha_post_attn",
    "mhc_alpha_post_mlp",
    "mhc_alpha_pre_attn",
    "mhc_alpha_pre_mlp",
    "mhc_alpha_res_attn",
    "mhc_alpha_res_mlp",
    "mhc_bias_post_attn",
    "mhc_bias_post_mlp",
    "mhc_bias_pre_attn",
    "mhc_bias_pre_mlp",
    "mhc_bias_res_attn",
    "mhc_bias_res_mlp",
    "mhc_norm.weight",
    "mhc_phi_fused_attn",
    "mhc_phi_fused_mlp",
    "mlp.pre_norm.weight",
)

PREVIEW_DENSE_LAYER_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        _COMMON_LAYER_SUFFIXES
        + (
            "mlp.down_proj.weight",
            "mlp.up_gate_proj.weight",
        )
    )
)

PREVIEW_MOE_LAYER_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        _COMMON_LAYER_SUFFIXES
        + (
            "mlp.merge_linear.weight",
            "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.W_down",
            "mlp.moe_mlp.W_gate",
            "mlp.moe_mlp.W_up",
            "mlp.moe_mlp.gate",
            "mlp.moe_mlp.router.expert_bias",
            "mlp.moe_mlp.router.expert_bias_ema",
            "mlp.shared_expert_fc1.weight",
            "mlp.shared_expert_fc2.weight",
            "mlp.split_linear.weight",
        )
    )
)

_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LAYER_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")
_SHARD_NAME_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")


@dataclass(frozen=True)
class ValidationIssue:
    """One actionable metadata validation error."""

    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "field": self.field, "message": self.message}


class CheckpointIdentityError(ValueError):
    """Raised when MAGI-2 Preview checkpoint identity or metadata validation fails."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(
            f"[{issue.code}] {issue.field}: {issue.message}" for issue in self.issues
        )
        super().__init__(
            f"MAGI-2 checkpoint identity validation failed ({len(self.issues)}): {summary}"
        )


@dataclass(frozen=True)
class HashEntry:
    """Explicitly separates published reference hash from locally computed hash."""

    path: str
    published_sha256: str | None
    local_sha256: str | None
    status: str  # "verified" | "mismatch" | "published_only" | "local_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "published_sha256": self.published_sha256,
            "local_sha256": self.local_sha256,
            "status": self.status,
        }


@dataclass(frozen=True)
class LicenseCheckRecord:
    """Audit record for code and weights license verification."""

    expected_spdx: str
    code_license_spdx: str | None
    weights_license_spdx: str | None
    checked_sources: tuple[str, ...]
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_spdx": self.expected_spdx,
            "code_license_spdx": self.code_license_spdx,
            "weights_license_spdx": self.weights_license_spdx,
            "checked_sources": list(self.checked_sources),
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CheckpointIdentitySpec:
    """Pinned expected identity contract for MAGI-2 Preview."""

    model_id: str = MODEL_ID
    code_repo: str = SANDAI_CODE_REPO
    code_revision: str = SANDAI_CODE_REVISION
    weights_repo: str = SANDAI_WEIGHTS_REPO
    weights_revision: str = SANDAI_WEIGHTS_REVISION
    expected_license_spdx: str = EXPECTED_LICENSE_SPDX
    published_config_hashes: Mapping[str, str] = PUBLISHED_CONFIG_HASHES
    published_index_hashes: Mapping[str, str] = PUBLISHED_INDEX_HASHES
    published_code_component_hashes: Mapping[str, str] = PUBLISHED_CODE_COMPONENT_HASHES
    num_layers: int = PREVIEW_NUM_LAYERS
    hidden_size: int = PREVIEW_HIDDEN_SIZE
    head_dim: int = PREVIEW_HEAD_DIM
    num_query_groups: int = PREVIEW_NUM_QUERY_GROUPS
    video_in_channels: int = PREVIEW_VIDEO_IN_CHANNELS
    audio_in_channels: int = PREVIEW_AUDIO_IN_CHANNELS
    text_in_channels: int = PREVIEW_TEXT_IN_CHANNELS
    params_dtype: str = PREVIEW_PARAMS_DTYPE
    activation_type: str = PREVIEW_ACTIVATION_TYPE
    mm_layers: tuple[int, ...] = PREVIEW_MM_LAYERS
    moe_layers: tuple[int, ...] = PREVIEW_MOE_LAYERS
    mhc_num_streams: int = PREVIEW_MHC_NUM_STREAMS
    moe_num_heads: int = PREVIEW_MOE_NUM_HEADS
    moe_num_experts: int = PREVIEW_MOE_NUM_EXPERTS
    moe_top_k: int = PREVIEW_MOE_TOP_K
    moe_score_func: str = PREVIEW_MOE_SCORE_FUNC
    moe_route_norm: bool = PREVIEW_MOE_ROUTE_NORM
    moe_route_scale: float = PREVIEW_MOE_ROUTE_SCALE
    moe_expert_intermediate_size: int = PREVIEW_MOE_EXPERT_INTERMEDIATE_SIZE
    num_inference_steps: int = PREVIEW_NUM_INFERENCE_STEPS
    shift: float = PREVIEW_SHIFT
    video_cfg_scale: float = PREVIEW_VIDEO_CFG_SCALE
    audio_cfg_scale: float = PREVIEW_AUDIO_CFG_SCALE
    expected_num_shards: int = PREVIEW_NUM_SHARDS
    expected_total_size_bytes: int | None = PREVIEW_TOTAL_SIZE_BYTES

    def all_published_hashes(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        merged.update(self.published_config_hashes)
        merged.update(self.published_index_hashes)
        merged.update(self.published_code_component_hashes)
        return merged

    def expected_preview_keys(self) -> frozenset[str]:
        return expected_preview_weight_keys(
            num_layers=self.num_layers,
            mm_layers=self.mm_layers,
            moe_layers=self.moe_layers,
        )


@dataclass(frozen=True)
class CheckpointIdentityReport:
    """Result of metadata-only checkpoint identity validation."""

    valid: bool
    model_id: str
    pinned_code_revision: str
    observed_code_revision: str
    pinned_weights_revision: str
    observed_weights_revision: str
    published_hashes: Mapping[str, str]
    locally_verified_hashes: Mapping[str, str]
    hash_entries: tuple[HashEntry, ...]
    license_check: LicenseCheckRecord
    checked_shards: int
    checked_weight_keys: int
    issues: tuple[ValidationIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "model_id": self.model_id,
            "pinned_code_revision": self.pinned_code_revision,
            "observed_code_revision": self.observed_code_revision,
            "pinned_weights_revision": self.pinned_weights_revision,
            "observed_weights_revision": self.observed_weights_revision,
            "published_hashes": dict(self.published_hashes),
            "locally_verified_hashes": dict(self.locally_verified_hashes),
            "hash_entries": [entry.to_dict() for entry in self.hash_entries],
            "license_check": self.license_check.to_dict(),
            "checked_shards": self.checked_shards,
            "checked_weight_keys": self.checked_weight_keys,
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


def expected_preview_weight_keys(
    *,
    num_layers: int = PREVIEW_NUM_LAYERS,
    mm_layers: Sequence[int] = PREVIEW_MM_LAYERS,
    moe_layers: Sequence[int] = PREVIEW_MOE_LAYERS,
) -> frozenset[str]:
    """Return the exact canonical Preview safetensors weight key set."""
    mm_set = set(mm_layers)
    moe_set = set(moe_layers)
    keys: set[str] = set(PREVIEW_NON_LAYER_KEYS)
    for layer_idx in range(num_layers):
        prefix = f"block.layers.{layer_idx}."
        if layer_idx in mm_set:
            for suffix in PREVIEW_DENSE_LAYER_SUFFIXES:
                keys.add(prefix + suffix)
        elif layer_idx in moe_set:
            for suffix in PREVIEW_MOE_LAYER_SUFFIXES:
                keys.add(prefix + suffix)
    return frozenset(keys)


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a local file without loading its entire contents into memory."""
    file_path = Path(path)
    if hasattr(hashlib, "file_digest"):
        with file_path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read only the JSON metadata header of a ``.safetensors`` shard (zero tensor reads)."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"safetensors shard {file_path.name!r} is truncated ({file_size} bytes)")
    with file_path.open("rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"safetensors shard {file_path.name!r} has invalid header length {header_len}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"safetensors shard {file_path.name!r} header length {header_len} exceeds "
                f"file size {file_size}"
            )
        header_bytes = fh.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"safetensors shard {file_path.name!r} has malformed JSON header: {exc}"
        ) from exc
    if not isinstance(header, dict):
        raise ValueError(f"safetensors shard {file_path.name!r} header must be a JSON object")
    return header


def detect_license_spdx_from_text(text: str) -> str | None:
    """Detect canonical SPDX identifier from a LICENSE file or HF README frontmatter."""
    # Check YAML frontmatter (HuggingFace README.md: `license: apache-2.0`).
    stripped = text.lstrip()
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) >= 3:
            match = re.search(r"^\s*license\s*:\s*([A-Za-z0-9._+-]+)\s*$", parts[1], re.MULTILINE)
            if match:
                raw = match.group(1).strip()
                if raw.lower() == "apache-2.0":
                    return "Apache-2.0"
                return raw

    head = text[:2048]
    if re.search(r"Apache License\s+Version 2\.0", head, re.IGNORECASE):
        return "Apache-2.0"
    if re.search(r"MIT License", head, re.IGNORECASE):
        return "MIT"
    if re.search(r"GNU GENERAL PUBLIC LICENSE", head, re.IGNORECASE):
        return "GPL"
    return None


def _is_safe_relative_shard_name(name: str) -> bool:
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or "\\" in name
        or any(ord(ch) < 32 for ch in name)
    ):
        return False
    p = Path(name)
    return not p.is_absolute() and p.name == name and name not in {".", ".."}


def _validate_revisions(
    *,
    code_revision: str,
    weights_revision: str,
    spec: CheckpointIdentitySpec,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(code_revision, str) or not _HEX40_RE.match(code_revision):
        issues.append(
            ValidationIssue(
                code="invalid_code_revision",
                field="code_revision",
                message=(
                    f"expected 40-char lowercase git SHA {spec.code_revision!r}, "
                    f"got {code_revision!r}"
                ),
            )
        )
    elif code_revision != spec.code_revision:
        issues.append(
            ValidationIssue(
                code="code_revision_mismatch",
                field="code_revision",
                message=(
                    f"SandAI code revision mismatch: expected {spec.code_revision}, "
                    f"got {code_revision}"
                ),
            )
        )

    if not isinstance(weights_revision, str) or not _HEX40_RE.match(weights_revision):
        issues.append(
            ValidationIssue(
                code="invalid_weights_revision",
                field="weights_revision",
                message=(
                    f"expected 40-char lowercase HF revision {spec.weights_revision!r}, "
                    f"got {weights_revision!r}"
                ),
            )
        )
    elif weights_revision != spec.weights_revision:
        issues.append(
            ValidationIssue(
                code="weights_revision_mismatch",
                field="weights_revision",
                message=(
                    f"SandAI weights revision mismatch: expected {spec.weights_revision}, "
                    f"got {weights_revision}"
                ),
            )
        )


def _validate_preview_config(
    config: Mapping[str, Any],
    spec: CheckpointIdentitySpec,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(config, Mapping):
        issues.append(
            ValidationIssue(
                code="invalid_config_json",
                field="config",
                message=f"preview config must be a JSON object, got {type(config).__name__}",
            )
        )
        return
    arch = config.get("arch_config")
    if not isinstance(arch, Mapping):
        issues.append(
            ValidationIssue(
                code="missing_arch_config",
                field="config.arch_config",
                message="configs/magi2_preview.json missing required 'arch_config' object",
            )
        )
        return

    scalar_checks = (
        ("num_layers", spec.num_layers),
        ("hidden_size", spec.hidden_size),
        ("head_dim", spec.head_dim),
        ("num_query_groups", spec.num_query_groups),
        ("video_in_channels", spec.video_in_channels),
        ("audio_in_channels", spec.audio_in_channels),
        ("text_in_channels", spec.text_in_channels),
        ("params_dtype", spec.params_dtype),
        ("activation_type", spec.activation_type),
    )
    for key, expected in scalar_checks:
        actual = arch.get(key)
        if actual != expected:
            issues.append(
                ValidationIssue(
                    code="incompatible_layer_metadata",
                    field=f"config.arch_config.{key}",
                    message=f"expected {expected!r}, got {actual!r}",
                )
            )

    mm_layers = arch.get("mm_layers")
    if not isinstance(mm_layers, list) or tuple(mm_layers) != spec.mm_layers:
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.mm_layers",
                message=f"expected {list(spec.mm_layers)}, got {mm_layers!r}",
            )
        )

    mhc = arch.get("mhc_config")
    if (
        not isinstance(mhc, Mapping)
        or mhc.get("enable") is not True
        or mhc.get("num_stream") != spec.mhc_num_streams
    ):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.mhc_config",
                message=(
                    f"expected enabled mHC with num_stream={spec.mhc_num_streams}, got {mhc!r}"
                ),
            )
        )

    moe = arch.get("moe_config")
    if not isinstance(moe, Mapping):
        issues.append(
            ValidationIssue(
                code="incompatible_expert_metadata",
                field="config.arch_config.moe_config",
                message="missing required 'moe_config' object",
            )
        )
    else:
        moe_checks = (
            ("num_heads", spec.moe_num_heads),
            ("num_experts", spec.moe_num_experts),
            ("top_k", spec.moe_top_k),
            ("score_func", spec.moe_score_func),
            ("route_norm", spec.moe_route_norm),
            ("expert_intermediate_size", spec.moe_expert_intermediate_size),
        )
        for key, expected in moe_checks:
            actual = moe.get(key)
            if actual != expected:
                issues.append(
                    ValidationIssue(
                        code="incompatible_expert_metadata",
                        field=f"config.arch_config.moe_config.{key}",
                        message=f"expected {expected!r}, got {actual!r}",
                    )
                )
        route_scale = moe.get("route_scale")
        if (
            not isinstance(route_scale, (int, float))
            or abs(float(route_scale) - spec.moe_route_scale) > 1e-6
        ):
            issues.append(
                ValidationIssue(
                    code="incompatible_expert_metadata",
                    field="config.arch_config.moe_config.route_scale",
                    message=f"expected {spec.moe_route_scale}, got {route_scale!r}",
                )
            )
        moe_layers = moe.get("moe_layers")
        if not isinstance(moe_layers, list) or tuple(moe_layers) != spec.moe_layers:
            expected_desc = (
                f"{len(spec.moe_layers)} MoE layers ({spec.moe_layers[0]}..{spec.moe_layers[-1]})"
                if spec.moe_layers
                else "0 MoE layers"
            )
            issues.append(
                ValidationIssue(
                    code="incompatible_expert_metadata",
                    field="config.arch_config.moe_config.moe_layers",
                    message=f"expected {expected_desc}, got {moe_layers!r}",
                )
            )
        elif isinstance(mm_layers, list):
            overlap = sorted(set(mm_layers) & set(moe_layers))
            covered = set(mm_layers) | set(moe_layers)
            if overlap or covered != set(range(spec.num_layers)):
                missing = sorted(set(range(spec.num_layers)) - covered)
                issues.append(
                    ValidationIssue(
                        code="incompatible_layer_metadata",
                        field="config.arch_config.layers",
                        message=(
                            f"mm_layers and moe_layers must partition 0..{spec.num_layers - 1} "
                            f"(overlap={overlap}, missing={missing})"
                        ),
                    )
                )

    eval_cfg = config.get("evaluation_config")
    if not isinstance(eval_cfg, Mapping):
        issues.append(
            ValidationIssue(
                code="missing_evaluation_config",
                field="config.evaluation_config",
                message="configs/magi2_preview.json missing required 'evaluation_config' object",
            )
        )
        return

    if eval_cfg.get("num_inference_steps") != spec.num_inference_steps:
        issues.append(
            ValidationIssue(
                code="incompatible_scheduler_metadata",
                field="config.evaluation_config.num_inference_steps",
                message=(
                    f"expected {spec.num_inference_steps}, "
                    f"got {eval_cfg.get('num_inference_steps')!r}"
                ),
            )
        )
    for field_name, expected_val in (
        ("shift", spec.shift),
        ("video_txt_guidance_scale", spec.video_cfg_scale),
        ("audio_txt_guidance_scale", spec.audio_cfg_scale),
    ):
        actual_val = eval_cfg.get(field_name)
        if (
            not isinstance(actual_val, (int, float))
            or isinstance(actual_val, bool)
            or abs(float(actual_val) - expected_val) > 1e-6
        ):
            issues.append(
                ValidationIssue(
                    code="incompatible_scheduler_metadata",
                    field=f"config.evaluation_config.{field_name}",
                    message=f"expected {expected_val}, got {actual_val!r}",
                )
            )
    data_proxy = eval_cfg.get("data_proxy_config")
    if not isinstance(data_proxy, Mapping):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.evaluation_config.data_proxy_config",
                message="missing required 'data_proxy_config' object",
            )
        )
    elif data_proxy.get("add_time_token") is not False:
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.evaluation_config.data_proxy_config.add_time_token",
                message=(
                    "released Preview requires add_time_token=False "
                    f"(got {data_proxy.get('add_time_token')!r})"
                ),
            )
        )


def _validate_weight_index(
    index_data: Mapping[str, Any],
    *,
    spec: CheckpointIdentitySpec,
    available_shards: Sequence[str] | None,
    preview_dir: Path | None,
    inspect_shard_headers: bool,
    issues: list[ValidationIssue],
) -> tuple[int, int]:
    if not isinstance(index_data, Mapping):
        issues.append(
            ValidationIssue(
                code="invalid_weight_index",
                field="index",
                message=(
                    "preview weight index must be a JSON object, "
                    f"got {type(index_data).__name__}"
                ),
            )
        )
        return 0, 0
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        issues.append(
            ValidationIssue(
                code="invalid_weight_index",
                field="index.weight_map",
                message="preview/model.safetensors.index.json missing non-empty 'weight_map'",
            )
        )
        return 0, 0

    if spec.expected_total_size_bytes is not None:
        metadata = index_data.get("metadata")
        total_size = metadata.get("total_size") if isinstance(metadata, Mapping) else None
        if total_size != spec.expected_total_size_bytes:
            issues.append(
                ValidationIssue(
                    code="incompatible_index_metadata",
                    field="index.metadata.total_size",
                    message=(
                        f"expected total_size={spec.expected_total_size_bytes}, got {total_size!r}"
                    ),
                )
            )

    expected_keys = spec.expected_preview_keys()
    actual_keys = set(weight_map.keys())
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)
    if missing_keys:
        preview = ", ".join(missing_keys[:5])
        suffix = f" (+{len(missing_keys) - 5} more)" if len(missing_keys) > 5 else ""
        issues.append(
            ValidationIssue(
                code="missing_weight_key",
                field="index.weight_map",
                message=f"missing {len(missing_keys)} required weight key(s): {preview}{suffix}",
            )
        )
    if unexpected_keys:
        preview = ", ".join(unexpected_keys[:5])
        suffix = f" (+{len(unexpected_keys) - 5} more)" if len(unexpected_keys) > 5 else ""
        issues.append(
            ValidationIssue(
                code="unexpected_weight_key",
                field="index.weight_map",
                message=f"found {len(unexpected_keys)} unexpected weight key(s): {preview}{suffix}",
            )
        )

    # Verify layer indices referenced in weight_map stay within [0, num_layers - 1].
    for key in actual_keys:
        m = _LAYER_KEY_RE.match(key)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx >= spec.num_layers:
                issues.append(
                    ValidationIssue(
                        code="incompatible_layer_metadata",
                        field=f"index.weight_map[{key!r}]",
                        message=(
                            f"layer index {layer_idx} >= expected num_layers ({spec.num_layers})"
                        ),
                    )
                )

    shard_to_keys: dict[str, set[str]] = {}
    for key, shard in weight_map.items():
        shard_match = (
            _SHARD_NAME_RE.match(shard)
            if isinstance(shard, str) and _is_safe_relative_shard_name(shard)
            else None
        )
        if shard_match is None:
            issues.append(
                ValidationIssue(
                    code="invalid_shard_name",
                    field=f"index.weight_map[{key!r}]",
                    message=f"unsafe or non-canonical shard filename {shard!r}",
                )
            )
            continue
        shard_idx = int(shard_match.group(1))
        shard_total = int(shard_match.group(2))
        if shard_total != spec.expected_num_shards or not (1 <= shard_idx <= shard_total):
            issues.append(
                ValidationIssue(
                    code="invalid_shard_name",
                    field=f"index.weight_map[{key!r}]",
                    message=(
                        f"shard filename {shard!r} does not match expected "
                        f"1..{spec.expected_num_shards:05d}-of-{spec.expected_num_shards:05d}"
                    ),
                )
            )
            continue
        shard_to_keys.setdefault(shard, set()).add(key)

    referenced_shards = sorted(shard_to_keys)
    if len(referenced_shards) != spec.expected_num_shards:
        issues.append(
            ValidationIssue(
                code="incompatible_shard_count",
                field="index.weight_map",
                message=(
                    f"expected {spec.expected_num_shards} shard(s), "
                    f"found {len(referenced_shards)} referenced in weight_map"
                ),
            )
        )

    # Check shard presence against either explicit available_shards or local preview_dir.
    if available_shards is not None:
        avail_set = set(available_shards)
        missing_shards = sorted(set(referenced_shards) - avail_set)
        if missing_shards:
            preview = ", ".join(missing_shards[:5])
            suffix = f" (+{len(missing_shards) - 5} more)" if len(missing_shards) > 5 else ""
            issues.append(
                ValidationIssue(
                    code="missing_shard",
                    field="weights.shards",
                    message=f"missing {len(missing_shards)} shard file(s): {preview}{suffix}",
                )
            )

    if preview_dir is not None:
        for shard in referenced_shards:
            shard_path = preview_dir / shard
            if not shard_path.is_file():
                issues.append(
                    ValidationIssue(
                        code="missing_shard",
                        field=f"preview/{shard}",
                        message=f"referenced shard file not found at {shard_path}",
                    )
                )
                continue
            if inspect_shard_headers:
                try:
                    header = read_safetensors_header(shard_path)
                except ValueError as exc:
                    issues.append(
                        ValidationIssue(
                            code="invalid_shard_header",
                            field=f"preview/{shard}",
                            message=str(exc),
                        )
                    )
                    continue
                header_keys = {k for k in header if k != "__metadata__"}
                expected_shard_keys = shard_to_keys[shard]
                missing_in_shard = sorted(expected_shard_keys - header_keys)
                if missing_in_shard:
                    preview = ", ".join(missing_in_shard[:5])
                    issues.append(
                        ValidationIssue(
                            code="missing_weight_key",
                            field=f"preview/{shard}",
                            message=(
                                f"shard header missing {len(missing_in_shard)} indexed key(s): "
                                f"{preview}"
                            ),
                        )
                    )

    return len(referenced_shards), len(actual_keys)


def _evaluate_hashes(
    *,
    published: Mapping[str, str],
    local: Mapping[str, str],
    issues: list[ValidationIssue],
) -> tuple[HashEntry, ...]:
    entries: list[HashEntry] = []
    all_paths = sorted(set(published) | set(local))
    for path in all_paths:
        pub = published.get(path)
        loc = local.get(path)
        if loc is not None and not _HEX64_RE.match(loc):
            issues.append(
                ValidationIssue(
                    code="invalid_local_hash",
                    field=f"hashes[{path!r}]",
                    message=f"local sha256 must be 64-char lowercase hex, got {loc!r}",
                )
            )
            entries.append(
                HashEntry(path=path, published_sha256=pub, local_sha256=loc, status="mismatch")
            )
            continue
        if pub is not None and loc is not None:
            if pub == loc:
                entries.append(
                    HashEntry(path=path, published_sha256=pub, local_sha256=loc, status="verified")
                )
            else:
                issues.append(
                    ValidationIssue(
                        code="hash_mismatch",
                        field=f"hashes[{path!r}]",
                        message=f"local sha256 {loc} does not match published sha256 {pub}",
                    )
                )
                entries.append(
                    HashEntry(path=path, published_sha256=pub, local_sha256=loc, status="mismatch")
                )
        elif pub is not None:
            entries.append(
                HashEntry(
                    path=path, published_sha256=pub, local_sha256=None, status="published_only"
                )
            )
        else:
            entries.append(
                HashEntry(path=path, published_sha256=None, local_sha256=loc, status="local_only")
            )
    return tuple(entries)


def _evaluate_license(
    *,
    code_license_spdx: str | None,
    weights_license_spdx: str | None,
    checked_sources: Sequence[str],
    spec: CheckpointIdentitySpec,
    require_license: bool,
    issues: list[ValidationIssue],
) -> LicenseCheckRecord:
    expected = spec.expected_license_spdx
    reasons: list[str] = []
    sources_set = set(checked_sources)
    if require_license and code_license_spdx is None and weights_license_spdx is None:
        reasons.append("no code or weights license metadata was provided")
    if "code:LICENSE" in sources_set and code_license_spdx is None:
        reasons.append("unrecognized license text in code:LICENSE")
    if "weights:README.md" in sources_set and weights_license_spdx is None:
        reasons.append("unrecognized or missing license frontmatter in weights:README.md")
    if code_license_spdx is not None and code_license_spdx != expected:
        reasons.append(f"code license {code_license_spdx!r} != expected {expected!r}")
    if weights_license_spdx is not None and weights_license_spdx != expected:
        reasons.append(f"weights license {weights_license_spdx!r} != expected {expected!r}")
    passed = not reasons
    if not passed:
        issues.append(
            ValidationIssue(
                code="license_mismatch",
                field="license_check",
                message="; ".join(reasons),
            )
        )
    detail = (
        f"verified {expected}"
        if passed and (code_license_spdx is not None or weights_license_spdx is not None)
        else ("; ".join(reasons) if reasons else "license check skipped (not required)")
    )
    return LicenseCheckRecord(
        expected_spdx=expected,
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        checked_sources=tuple(checked_sources),
        passed=passed,
        detail=detail,
    )


def validate_checkpoint_metadata(
    *,
    code_revision: str,
    weights_revision: str,
    preview_config: Mapping[str, Any],
    preview_index: Mapping[str, Any],
    available_shards: Sequence[str] | None = None,
    locally_verified_hashes: Mapping[str, str] | None = None,
    code_license_spdx: str | None = None,
    weights_license_spdx: str | None = None,
    license_sources: Sequence[str] = (),
    preview_dir: str | Path | None = None,
    inspect_shard_headers: bool = False,
    require_license: bool = True,
    spec: CheckpointIdentitySpec | None = None,
    raise_on_error: bool = True,
) -> CheckpointIdentityReport:
    """Validate MAGI-2 Preview revisions, config, index, shards, hashes, and license.

    This is strictly metadata-only: it never loads multi-GB weight tensors. Published
    reference hashes from ``spec`` are kept strictly separate from
    ``locally_verified_hashes``.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    issues: list[ValidationIssue] = []

    _validate_revisions(
        code_revision=code_revision,
        weights_revision=weights_revision,
        spec=active_spec,
        issues=issues,
    )
    _validate_preview_config(preview_config, active_spec, issues)
    checked_shards, checked_keys = _validate_weight_index(
        preview_index,
        spec=active_spec,
        available_shards=available_shards,
        preview_dir=Path(preview_dir) if preview_dir is not None else None,
        inspect_shard_headers=inspect_shard_headers,
        issues=issues,
    )

    published_map = active_spec.all_published_hashes()
    local_map = dict(locally_verified_hashes) if locally_verified_hashes is not None else {}
    hash_entries = _evaluate_hashes(published=published_map, local=local_map, issues=issues)
    license_record = _evaluate_license(
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        checked_sources=license_sources,
        spec=active_spec,
        require_license=require_license,
        issues=issues,
    )

    report = CheckpointIdentityReport(
        valid=(len(issues) == 0),
        model_id=active_spec.model_id,
        pinned_code_revision=active_spec.code_revision,
        observed_code_revision=code_revision,
        pinned_weights_revision=active_spec.weights_revision,
        observed_weights_revision=weights_revision,
        published_hashes=MappingProxyType(published_map),
        locally_verified_hashes=MappingProxyType(local_map),
        hash_entries=hash_entries,
        license_check=license_record,
        checked_shards=checked_shards,
        checked_weight_keys=checked_keys,
        issues=tuple(issues),
    )
    if raise_on_error and not report.valid:
        raise CheckpointIdentityError(report.issues)
    return report


def validate_local_checkpoint(
    *,
    code_dir: str | Path,
    weights_dir: str | Path,
    code_revision: str,
    weights_revision: str,
    inspect_shard_headers: bool = True,
    spec: CheckpointIdentitySpec | None = None,
    raise_on_error: bool = True,
) -> CheckpointIdentityReport:
    """Validate a local SandAI checkout + HuggingFace weights directory (metadata-only).

    Reads only JSON configs, index files, license headers, and (optionally) 8-byte+JSON
    safetensors headers, computing local SHA-256 digests strictly separately from
    published hashes.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    code_root = Path(code_dir)
    weights_root = Path(weights_dir)

    config_path = code_root / "configs/magi2_preview.json"
    index_path = weights_root / "preview/model.safetensors.index.json"
    issues: list[ValidationIssue] = []

    preview_config: Any = {}
    if not config_path.is_file():
        issues.append(
            ValidationIssue(
                code="missing_config_file",
                field="configs/magi2_preview.json",
                message=f"config file not found at {config_path}",
            )
        )
    else:
        try:
            parsed_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    code="invalid_config_json",
                    field="configs/magi2_preview.json",
                    message=f"failed to read/parse JSON: {exc}",
                )
            )
        else:
            if not isinstance(parsed_cfg, Mapping):
                issues.append(
                    ValidationIssue(
                        code="invalid_config_json",
                        field="configs/magi2_preview.json",
                        message=f"expected JSON object, got {type(parsed_cfg).__name__}",
                    )
                )
            else:
                preview_config = parsed_cfg

    preview_index: Any = {}
    if not index_path.is_file():
        issues.append(
            ValidationIssue(
                code="missing_index_file",
                field="preview/model.safetensors.index.json",
                message=f"safetensors index not found at {index_path}",
            )
        )
    else:
        try:
            parsed_idx = json.loads(index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    code="invalid_index_json",
                    field="preview/model.safetensors.index.json",
                    message=f"failed to read/parse JSON: {exc}",
                )
            )
        else:
            if not isinstance(parsed_idx, Mapping):
                issues.append(
                    ValidationIssue(
                        code="invalid_index_json",
                        field="preview/model.safetensors.index.json",
                        message=f"expected JSON object, got {type(parsed_idx).__name__}",
                    )
                )
            else:
                preview_index = parsed_idx

    # Compute local SHA-256 digests ONLY for files physically present on disk, and
    # record missing-file issues for any pinned artifact absent from the local checkout.
    local_hashes: dict[str, str] = {}
    already_reported_missing = {i.field for i in issues}
    for rel in active_spec.published_code_component_hashes:
        p = code_root / rel
        if p.is_file():
            local_hashes[rel] = sha256_file(p)
        elif rel not in already_reported_missing:
            issues.append(
                ValidationIssue(
                    code="missing_published_artifact",
                    field=rel,
                    message=f"pinned code component not found at {p}",
                )
            )
    for rel in active_spec.published_config_hashes:
        p = (code_root / rel) if rel.startswith("configs/") else (weights_root / rel)
        if p.is_file():
            local_hashes[rel] = sha256_file(p)
        elif rel not in already_reported_missing:
            issues.append(
                ValidationIssue(
                    code="missing_published_artifact",
                    field=rel,
                    message=f"pinned config artifact not found at {p}",
                )
            )
    for rel in active_spec.published_index_hashes:
        p = weights_root / rel
        if p.is_file():
            local_hashes[rel] = sha256_file(p)
        elif rel not in already_reported_missing:
            issues.append(
                ValidationIssue(
                    code="missing_published_artifact",
                    field=rel,
                    message=f"pinned index artifact not found at {p}",
                )
            )

    # Check LICENSE in code checkout and README.md YAML frontmatter in weights dir.
    code_license_spdx: str | None = None
    weights_license_spdx: str | None = None
    license_sources: list[str] = []
    license_file = code_root / "LICENSE"
    if license_file.is_file():
        license_sources.append("code:LICENSE")
        code_license_spdx = detect_license_spdx_from_text(
            license_file.read_text(encoding="utf-8", errors="replace")
        )
    readme_file = weights_root / "README.md"
    if readme_file.is_file():
        license_sources.append("weights:README.md")
        weights_license_spdx = detect_license_spdx_from_text(
            readme_file.read_text(encoding="utf-8", errors="replace")
        )

    if issues:
        # Run the rest with raise_on_error=False so callers see missing-file issues too.
        sub = validate_checkpoint_metadata(
            code_revision=code_revision,
            weights_revision=weights_revision,
            preview_config=preview_config,
            preview_index=preview_index,
            locally_verified_hashes=local_hashes,
            code_license_spdx=code_license_spdx,
            weights_license_spdx=weights_license_spdx,
            license_sources=license_sources,
            preview_dir=weights_root / "preview",
            inspect_shard_headers=inspect_shard_headers,
            spec=active_spec,
            raise_on_error=False,
        )
        combined = tuple(issues) + sub.issues
        report = CheckpointIdentityReport(
            valid=False,
            model_id=sub.model_id,
            pinned_code_revision=sub.pinned_code_revision,
            observed_code_revision=sub.observed_code_revision,
            pinned_weights_revision=sub.pinned_weights_revision,
            observed_weights_revision=sub.observed_weights_revision,
            published_hashes=sub.published_hashes,
            locally_verified_hashes=sub.locally_verified_hashes,
            hash_entries=sub.hash_entries,
            license_check=sub.license_check,
            checked_shards=sub.checked_shards,
            checked_weight_keys=sub.checked_weight_keys,
            issues=combined,
        )
        if raise_on_error:
            raise CheckpointIdentityError(combined)
        return report

    return validate_checkpoint_metadata(
        code_revision=code_revision,
        weights_revision=weights_revision,
        preview_config=preview_config,
        preview_index=preview_index,
        locally_verified_hashes=local_hashes,
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        license_sources=license_sources,
        preview_dir=weights_root / "preview",
        inspect_shard_headers=inspect_shard_headers,
        spec=active_spec,
        raise_on_error=raise_on_error,
    )


__all__ = [
    "CheckpointIdentityError",
    "CheckpointIdentityReport",
    "CheckpointIdentitySpec",
    "EXPECTED_LICENSE_SPDX",
    "HashEntry",
    "LicenseCheckRecord",
    "MODEL_ID",
    "PREVIEW_DENSE_LAYER_SUFFIXES",
    "PREVIEW_MM_LAYERS",
    "PREVIEW_MOE_LAYERS",
    "PREVIEW_MOE_LAYER_SUFFIXES",
    "PREVIEW_NON_LAYER_KEYS",
    "PREVIEW_NUM_LAYERS",
    "PREVIEW_NUM_SHARDS",
    "PREVIEW_NUM_WEIGHT_KEYS",
    "PREVIEW_TOTAL_SIZE_BYTES",
    "PUBLISHED_CODE_COMPONENT_HASHES",
    "PUBLISHED_CONFIG_HASHES",
    "PUBLISHED_INDEX_HASHES",
    "SANDAI_CODE_REPO",
    "SANDAI_CODE_REVISION",
    "SANDAI_WEIGHTS_REPO",
    "SANDAI_WEIGHTS_REVISION",
    "ValidationIssue",
    "detect_license_spdx_from_text",
    "expected_preview_weight_keys",
    "read_safetensors_header",
    "sha256_file",
    "validate_checkpoint_metadata",
    "validate_local_checkpoint",
]
