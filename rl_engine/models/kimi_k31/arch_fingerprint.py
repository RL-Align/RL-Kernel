# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fail-closed Kimi-K3.1-Pro architecture & parameter-key fingerprint verifier (RFC #924 #05).

Machine-checks:
- 93-layer hybrid schedule (69 KDA / 24 Gated DSA including consecutive layers 92 and 93),
- dense first layer + 92 Latent MXFP4 MoE layers (896 experts / top-16 / 2 shared),
- AttnRes block-of-12 boundaries, Gated MLA NoPE + output-gate constants,
- 32-head NoPE LayerNorm DSA indexer & top-2048 constants,
- canonical JSON equality of ``text_config.quantization_config``,
- exact 497,340-key parameter schema (or 16,239 / 64,873 keys for 4-layer / 13-layer text-only
  reduced fixtures), and
- optional binding to item 01's pinned raw ``config.json`` and ``model.safetensors.index.json``
  SHA-256 digests (``--verify-pinned-source``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from rl_engine.models.kimi_k31.checkpoint_identity import (
    compute_manifest_digest,
    load_pinned_manifest,
)
from rl_engine.models.kimi_k31.config import (
    ARCH_FINGERPRINT_SCHEMA_VERSION,
    PINNED_FULL_KEYSET_SHA256,
    ArchFingerprintError,
    KimiK31Config,
    compute_keyset_sha256,
)

ARCH_REPORT_SCHEMA_VERSION = "kimi_k31.arch_fingerprint_report.v1"


@dataclass(frozen=True)
class KimiK31ArchFingerprint:
    """Immutable architecture fingerprint derived from a validated :class:`KimiK31Config`."""

    schema_version: str
    is_full_model: bool
    model_type: str
    text_model_type: str
    num_hidden_layers: int
    num_kda_layers: int
    num_dsa_layers: int
    kda_layers_1based: tuple[int, ...]
    dsa_layers_1based: tuple[int, ...]
    first_k_dense_replace: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_nope: bool
    mla_use_output_gate: bool
    index_num_heads: int
    index_head_dim: int
    index_topk: int
    index_rope_dim: int
    index_k_norm_type: str
    num_experts: int
    num_experts_per_token: int
    num_shared_experts: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    hidden_act: str
    activation_situ_beta: float
    activation_situ_linear_beta: float
    attn_res_block_size: int
    num_attn_res_blocks: int
    quant_method: str
    quant_format: str
    quant_targets: tuple[str, ...]
    quant_ignore: tuple[str, ...]
    weight_group_size: int
    weight_num_bits: int
    weight_scale_dtype: str

    @classmethod
    def from_config(cls, config: KimiK31Config) -> "KimiK31ArchFingerprint":
        return cls(
            schema_version=ARCH_FINGERPRINT_SCHEMA_VERSION,
            is_full_model=config.is_full_model,
            model_type=config.model_type,
            text_model_type=config.text_model_type,
            num_hidden_layers=config.num_hidden_layers,
            num_kda_layers=config.num_kda_layers,
            num_dsa_layers=config.num_dsa_layers,
            kda_layers_1based=config.kda_layers,
            dsa_layers_1based=config.dsa_layers,
            first_k_dense_replace=config.first_k_dense_replace,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            num_attention_heads=config.num_attention_heads,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            mla_use_nope=config.mla_use_nope,
            mla_use_output_gate=config.mla_use_output_gate,
            index_num_heads=config.index_num_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            index_rope_dim=config.index_rope_dim,
            index_k_norm_type=config.index_k_norm_type,
            num_experts=config.num_experts,
            num_experts_per_token=config.num_experts_per_token,
            num_shared_experts=config.num_shared_experts,
            moe_intermediate_size=config.moe_intermediate_size,
            routed_expert_hidden_size=config.routed_expert_hidden_size,
            hidden_act=config.hidden_act,
            activation_situ_beta=config.activation_situ_beta,
            activation_situ_linear_beta=config.activation_situ_linear_beta,
            attn_res_block_size=config.attn_res_block_size,
            num_attn_res_blocks=len(config.attn_res_blocks()),
            quant_method=config.quantization.quant_method,
            quant_format=config.quantization.format,
            quant_targets=config.quantization.targets,
            quant_ignore=config.quantization.ignore,
            weight_group_size=config.quantization.group_size,
            weight_num_bits=config.quantization.num_bits,
            weight_scale_dtype=config.quantization.scale_dtype,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "is_full_model": self.is_full_model,
            "model_type": self.model_type,
            "text_model_type": self.text_model_type,
            "num_hidden_layers": self.num_hidden_layers,
            "num_kda_layers": self.num_kda_layers,
            "num_dsa_layers": self.num_dsa_layers,
            "kda_layers_1based": list(self.kda_layers_1based),
            "dsa_layers_1based": list(self.dsa_layers_1based),
            "first_k_dense_replace": self.first_k_dense_replace,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "mla_use_nope": self.mla_use_nope,
            "mla_use_output_gate": self.mla_use_output_gate,
            "index_num_heads": self.index_num_heads,
            "index_head_dim": self.index_head_dim,
            "index_topk": self.index_topk,
            "index_rope_dim": self.index_rope_dim,
            "index_k_norm_type": self.index_k_norm_type,
            "num_experts": self.num_experts,
            "num_experts_per_token": self.num_experts_per_token,
            "num_shared_experts": self.num_shared_experts,
            "moe_intermediate_size": self.moe_intermediate_size,
            "routed_expert_hidden_size": self.routed_expert_hidden_size,
            "hidden_act": self.hidden_act,
            "activation_situ_beta": self.activation_situ_beta,
            "activation_situ_linear_beta": self.activation_situ_linear_beta,
            "attn_res_block_size": self.attn_res_block_size,
            "num_attn_res_blocks": self.num_attn_res_blocks,
            "quant_method": self.quant_method,
            "quant_format": self.quant_format,
            "quant_targets": list(self.quant_targets),
            "quant_ignore": list(self.quant_ignore),
            "weight_group_size": self.weight_group_size,
            "weight_num_bits": self.weight_num_bits,
            "weight_scale_dtype": self.weight_scale_dtype,
        }


def compute_arch_fingerprint_digest(fingerprint: KimiK31ArchFingerprint) -> str:
    """Compute a deterministic SHA-256 digest of the canonical architecture fingerprint."""
    canonical = json.dumps(
        fingerprint.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_k31_config(
    config_dict: dict[str, Any],
    *,
    allow_reduced_fixture: bool = False,
) -> KimiK31ArchFingerprint:
    """Validate a HuggingFace ``config.json`` dict and return its architecture fingerprint."""
    cfg = KimiK31Config.from_dict(config_dict, allow_reduced_fixture=allow_reduced_fixture)
    return KimiK31ArchFingerprint.from_config(cfg)


def validate_weight_map_keys(
    weight_map_keys: Iterable[str],
    config: KimiK31Config,
    *,
    include_vision: bool = True,
) -> dict[str, Any]:
    """Machine-check all parameter keys against the validated K3.1 architecture & MXFP4 schema."""
    actual_list = list(weight_map_keys)
    actual_set = set(actual_list)
    if len(actual_set) != len(actual_list):
        dup_count = len(actual_list) - len(actual_set)
        raise ArchFingerprintError(
            "duplicate_weight_map_keys",
            f"Duplicate parameter keys detected: {dup_count} duplicate(s).",
        )

    expected_set = config.expected_parameter_keys(include_vision=include_vision)
    missing = expected_set - actual_set
    extra = actual_set - expected_set

    if missing or extra:
        # 1. Explicit stale-K3 diagnostic: missing self_attn.indexer.* keys on DSA layers
        missing_indexer = sorted(k for k in missing if ".self_attn.indexer." in k)
        if missing_indexer:
            raise ArchFingerprintError(
                "stale_k3_missing_indexer_keys",
                f"Missing {len(missing_indexer)} DSA indexer key(s) (stale K3 or incomplete "
                f"indexer layout), e.g. {missing_indexer[:5]}.",
                details={
                    "missing_indexer_count": len(missing_indexer),
                    "missing_indexer_sample": missing_indexer[:10],
                },
            )

        # 2. Explicit MXFP4 quantization-scope violation diagnostic
        unquantized_experts = sorted(
            k for k in extra if ".block_sparse_moe.experts." in k and k.endswith(".weight")
        )
        quantized_non_experts = sorted(
            k
            for k in extra
            if ".block_sparse_moe.experts." not in k
            and (k.endswith(".weight_packed") or k.endswith(".weight_scale"))
        )
        missing_expert_quant = sorted(
            k
            for k in missing
            if ".block_sparse_moe.experts." in k
            and (k.endswith(".weight_packed") or k.endswith(".weight_scale"))
        )
        if unquantized_experts or quantized_non_experts or missing_expert_quant:
            raise ArchFingerprintError(
                "quantized_key_contract_violation",
                f"MXFP4 parameter-key contract violation: "
                f"{len(unquantized_experts)} unquantized routed expert key(s), "
                f"{len(quantized_non_experts)} unexpectedly quantized non-expert key(s), "
                f"{len(missing_expert_quant)} missing packed/scale expert key(s).",
                details={
                    "unquantized_experts_sample": unquantized_experts[:5],
                    "quantized_non_experts_sample": quantized_non_experts[:5],
                    "missing_expert_quant_sample": missing_expert_quant[:5],
                },
            )

        raise ArchFingerprintError(
            "weight_map_keys_mismatch",
            f"Parameter key set disagrees with Kimi-K3.1-Pro schema: "
            f"{len(missing)} missing, {len(extra)} unexpected.",
            details={
                "missing_count": len(missing),
                "extra_count": len(extra),
                "missing_sample": sorted(missing)[:10],
                "extra_sample": sorted(extra)[:10],
            },
        )

    keyset_sha256 = compute_keyset_sha256(actual_set)
    matches_pinned_full = config.is_full_model and include_vision
    if matches_pinned_full and keyset_sha256 != PINNED_FULL_KEYSET_SHA256:
        raise ArchFingerprintError(
            "keyset_digest_mismatch",
            f"Full-model keyset SHA-256 {keyset_sha256} does not match pinned "
            f"PINNED_FULL_KEYSET_SHA256={PINNED_FULL_KEYSET_SHA256}.",
            details={
                "expected_keyset_sha256": PINNED_FULL_KEYSET_SHA256,
                "actual_keyset_sha256": keyset_sha256,
            },
        )

    num_moe_layers = config.num_hidden_layers - config.first_k_dense_replace
    return {
        "num_keys_verified": len(actual_set),
        "expected_key_count": config.expected_key_count(include_vision=include_vision),
        "include_vision": include_vision,
        "keyset_sha256": keyset_sha256,
        "matches_pinned_full_keyset_sha256": bool(
            matches_pinned_full and keyset_sha256 == PINNED_FULL_KEYSET_SHA256
        ),
        "quantized_expert_key_count": num_moe_layers * config.num_experts * 6,
        "layer_key_counts_summary": {
            "dense_kda_layers": config.first_k_dense_replace,
            "kda_moe_layers": config.num_kda_layers - config.first_k_dense_replace,
            "dsa_moe_layers": config.num_dsa_layers,
            "keys_per_dense_layer": 23,
            "keys_per_kda_moe_layer": 28 + config.num_experts * 6,
            "keys_per_dsa_moe_layer": 27 + config.num_experts * 6,
        },
    }


def _make_duplicate_key_rejector(reason_code: str, label: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            dup_count = len(pairs) - len(obj)
            raise ArchFingerprintError(
                reason_code,
                f"Duplicate JSON object key(s) detected in {label}: {dup_count} duplicate(s).",
                details={"duplicate_count": dup_count},
            )
        return obj

    return _hook


def verify_architecture_fingerprint(
    checkpoint_dir: str | pathlib.Path | None = None,
    *,
    config_path: str | pathlib.Path | None = None,
    index_path: str | pathlib.Path | None = None,
    allow_reduced_fixture: bool = False,
    include_vision: bool = True,
    verify_pinned_source: bool = False,
) -> dict[str, Any]:
    """Verify a Kimi-K3.1-Pro config (and weight index) end-to-end.

    When ``checkpoint_dir`` is given, both ``config.json`` and
    ``model.safetensors.index.json`` are required (fail closed with
    ``missing_index_file`` if the index is absent). For config-only checks,
    pass ``config_path`` without ``checkpoint_dir`` or ``index_path``.
    """
    if checkpoint_dir is not None:
        root = pathlib.Path(checkpoint_dir)
        if not root.is_dir():
            raise ArchFingerprintError(
                "missing_checkpoint_dir",
                f"Checkpoint directory does not exist: {root}",
                details={"checkpoint_dir": str(root)},
            )
        resolved_config = root / "config.json" if config_path is None else pathlib.Path(config_path)
        resolved_index: pathlib.Path | None = (
            root / "model.safetensors.index.json"
            if index_path is None
            else pathlib.Path(index_path)
        )
    else:
        if config_path is None:
            raise ArchFingerprintError(
                "invalid_verification_options",
                "Provide either checkpoint_dir or config_path.",
            )
        resolved_config = pathlib.Path(config_path)
        resolved_index = pathlib.Path(index_path) if index_path is not None else None

    if not resolved_config.is_file():
        raise ArchFingerprintError(
            "missing_config_file",
            f"Config file not found: {resolved_config}",
            details={"config_path": str(resolved_config)},
        )
    if resolved_index is not None and not resolved_index.is_file():
        raise ArchFingerprintError(
            "missing_index_file",
            f"Index file not found: {resolved_index}",
            details={"index_path": str(resolved_index)},
        )

    if verify_pinned_source:
        if allow_reduced_fixture or not include_vision:
            raise ArchFingerprintError(
                "invalid_verification_options",
                "verify_pinned_source=True requires full-release mode "
                "(allow_reduced_fixture=False and include_vision=True).",
            )
        if resolved_index is None:
            raise ArchFingerprintError(
                "invalid_verification_options",
                "verify_pinned_source=True requires both config.json and "
                "model.safetensors.index.json.",
            )

    # Read each input file once so SHA-256 verification and JSON parsing operate
    # on the exact same byte buffer (eliminating TOCTOU races and duplicate I/O).
    try:
        config_bytes = resolved_config.read_bytes()
    except OSError as exc:
        raise ArchFingerprintError(
            "invalid_config_json",
            f"Failed to read config JSON at {resolved_config}: {exc}",
        ) from exc

    index_bytes: bytes | None = None
    if resolved_index is not None:
        try:
            index_bytes = resolved_index.read_bytes()
        except OSError as exc:
            raise ArchFingerprintError(
                "invalid_index_json",
                f"Failed to read index JSON at {resolved_index}: {exc}",
            ) from exc

    pinned_source: dict[str, Any] | None = None
    if verify_pinned_source:
        manifest = load_pinned_manifest()
        cfg_spec = manifest.artifact_map["config.json"]
        idx_spec = manifest.artifact_map["model.safetensors.index.json"]

        actual_cfg_size = len(config_bytes)
        actual_cfg_sha = hashlib.sha256(config_bytes).hexdigest()
        if actual_cfg_size != cfg_spec.size_bytes or actual_cfg_sha != cfg_spec.sha256:
            raise ArchFingerprintError(
                "pinned_source_digest_mismatch",
                f"Raw config.json digest/size mismatch against item 01 manifest: "
                f"expected ({cfg_spec.size_bytes} bytes, {cfg_spec.sha256}), "
                f"got ({actual_cfg_size} bytes, {actual_cfg_sha}). Note: release_config.json "
                "appends a trailing LF; pass the raw HuggingFace config.json.",
                details={
                    "file": "config.json",
                    "expected_size_bytes": cfg_spec.size_bytes,
                    "actual_size_bytes": actual_cfg_size,
                    "expected_sha256": cfg_spec.sha256,
                    "actual_sha256": actual_cfg_sha,
                },
            )

        if index_bytes is None:  # pragma: no cover - guarded above
            raise ArchFingerprintError(
                "invalid_verification_options",
                "verify_pinned_source=True requires model.safetensors.index.json.",
            )
        actual_idx_size = len(index_bytes)
        actual_idx_sha = hashlib.sha256(index_bytes).hexdigest()
        if actual_idx_size != idx_spec.size_bytes or actual_idx_sha != idx_spec.sha256:
            raise ArchFingerprintError(
                "pinned_source_digest_mismatch",
                f"Raw model.safetensors.index.json digest/size mismatch against item 01 "
                f"manifest: expected ({idx_spec.size_bytes} bytes, {idx_spec.sha256}), "
                f"got ({actual_idx_size} bytes, {actual_idx_sha}).",
                details={
                    "file": "model.safetensors.index.json",
                    "expected_size_bytes": idx_spec.size_bytes,
                    "actual_size_bytes": actual_idx_size,
                    "expected_sha256": idx_spec.sha256,
                    "actual_sha256": actual_idx_sha,
                },
            )

        pinned_source = {
            "repo_id": manifest.repo_id,
            "commit_sha": manifest.commit_sha,
            "manifest_digest": compute_manifest_digest(manifest),
            "config_size_bytes": actual_cfg_size,
            "config_sha256": actual_cfg_sha,
            "index_size_bytes": actual_idx_size,
            "index_sha256": actual_idx_sha,
        }

    try:
        config_dict = json.loads(
            config_bytes.decode("utf-8"),
            object_pairs_hook=_make_duplicate_key_rejector("invalid_config_json", "config JSON"),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchFingerprintError(
            "invalid_config_json",
            f"Failed to parse config JSON at {resolved_config}: {exc}",
        ) from exc

    config = KimiK31Config.from_dict(config_dict, allow_reduced_fixture=allow_reduced_fixture)
    fingerprint = KimiK31ArchFingerprint.from_config(config)
    fp_digest = compute_arch_fingerprint_digest(fingerprint)

    key_validation: dict[str, Any] | None = None
    if index_bytes is not None:
        try:
            idx_obj = json.loads(
                index_bytes.decode("utf-8"),
                object_pairs_hook=_make_duplicate_key_rejector(
                    "duplicate_weight_map_keys", "weight index JSON"
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchFingerprintError(
                "invalid_index_json",
                f"Failed to parse index JSON at {resolved_index}: {exc}",
            ) from exc
        if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
            raise ArchFingerprintError(
                "invalid_index_json",
                f"Index JSON at {resolved_index} must contain a 'weight_map' object.",
            )
        key_validation = validate_weight_map_keys(
            idx_obj["weight_map"].keys(),
            config,
            include_vision=include_vision,
        )

    report: dict[str, Any] = {
        "schema_version": ARCH_REPORT_SCHEMA_VERSION,
        "is_full_model": config.is_full_model,
        "allow_reduced_fixture": allow_reduced_fixture,
        "include_vision": include_vision,
        "verify_pinned_source": verify_pinned_source,
        "fingerprint_digest": fp_digest,
        "pinned_source": pinned_source,
        "num_keys_verified": (
            key_validation["num_keys_verified"] if key_validation is not None else None
        ),
        "keyset_sha256": key_validation["keyset_sha256"] if key_validation is not None else None,
        "fingerprint": fingerprint.to_dict(),
        "attn_res_blocks": [b.to_dict() for b in config.attn_res_blocks()],
        "key_validation": key_validation,
    }
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Kimi-K3.1-Pro architecture fingerprint and parameter-key schema."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing config.json and model.safetensors.index.json (both required).",
    )
    parser.add_argument(
        "--config-path",
        type=pathlib.Path,
        default=None,
        help="Explicit path to config.json.",
    )
    parser.add_argument(
        "--index-path",
        type=pathlib.Path,
        default=None,
        help="Explicit path to model.safetensors.index.json.",
    )
    parser.add_argument(
        "--allow-reduced-fixture",
        action="store_true",
        help=(
            "Allow reduced layer-prefix fixtures (4 <= num_hidden_layers < 93) preserving all "
            "original tensor shapes (including 896 experts)."
        ),
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Validate text-decoder keys only (omit the 168 vision_tower + mm_projector keys).",
    )
    parser.add_argument(
        "--verify-pinned-source",
        action="store_true",
        help=(
            "Verify raw config.json and model.safetensors.index.json SHA-256 digests against "
            "item 01's packaged official manifest (full-release mode only)."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Write structured JSON report to this path (with trailing LF).",
    )
    parser.add_argument(
        "--print-fingerprint-digest",
        action="store_true",
        help=(
            "Print the canonical SHA-256 architecture fingerprint of release_config.json and exit."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.print_fingerprint_digest:
        fp = KimiK31ArchFingerprint.from_config(KimiK31Config.from_release_config())
        print(compute_arch_fingerprint_digest(fp))
        return 0

    if args.checkpoint_dir is None and args.config_path is None:
        parser.error("Provide --checkpoint-dir or --config-path (or --print-fingerprint-digest).")

    report = verify_architecture_fingerprint(
        checkpoint_dir=args.checkpoint_dir,
        config_path=args.config_path,
        index_path=args.index_path,
        allow_reduced_fixture=args.allow_reduced_fixture,
        include_vision=not args.text_only,
        verify_pinned_source=args.verify_pinned_source,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
