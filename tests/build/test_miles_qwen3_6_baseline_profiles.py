# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-only validation for the Qwen3.6-35B-A3B miles Hopper baseline profiles.

Covers RFC #642 Task 5 invariants: both JSON profiles parse and follow the
declared schema, mirror the Task 1 model manifest (model, revision, BF16,
text-only scope), keep the retained upstream MTP reference profile separate
from ordinary BF16 acceptance, and leave live H100 runs, digests and acceptance
claims honestly pending.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "configs" / "integrations" / "orchestrators" / "miles"
MODEL_MANIFEST = ROOT / "configs" / "models" / "qwen3_6_35b_a3b.json"
HARDWARE_MANIFEST_REL = "configs/hardware/qwen3_6_miles_h100.json"
PR_1042_URL = "https://github.com/RL-Align/RL-Kernel/pull/1042"
MILES_REPOSITORY = "https://github.com/radixark/miles"
MILES_REVISION = "65feb4a616bd935890cdac6ca06b1dca5cee28dd"
LOCAL_MILES_CHECKOUT = Path("/root/src/miles")
SCHEMA_VERSION = "rlkernel.miles.profile.v1"
ORDINARY_NAME = "qwen3_6_hopper_bf16_ordinary"
MTP_NAME = "qwen3_6_hopper_mtp_upstream"
PROFILE_NAMES = (ORDINARY_NAME, MTP_NAME)
UPSTREAM_PATHS = {
    "recipe_doc": "docs/models/qwen/qwen3-6-moe.md",
    "recipe_launcher": "scripts/run_qwen3_6_35b_a3b_mtp.py",
    "model_arguments": "scripts/models/qwen3.6-35B-A3B.py",
    "model_spec": "miles_plugins/models/qwen3_5.py",
}
MTP_UPSTREAM_FLAGS = (
    "--enable-mtp-training",
    "--mtp-num-layers 1",
    "--mtp-loss-scaling-factor 0.2",
    "--sglang-speculative-algorithm EAGLE",
    "--sglang-speculative-num-steps 2",
    "--sglang-speculative-eagle-topk 1",
    "--sglang-speculative-num-draft-tokens 3",
)
MTP_EXCLUDED_FLAGS = (
    "--enable-mtp-training",
    "--mtp-num-layers",
    "--mtp-loss-scaling-factor",
    "--sglang-speculative-algorithm",
    "--sglang-speculative-num-steps",
    "--sglang-speculative-eagle-topk",
    "--sglang-speculative-num-draft-tokens",
)
ORDINARY_ENV_EXCLUDED = ("SGLANG_ENABLE_SPEC_V2",)
ORDINARY_MODEL_ARGS_OVERRIDES = ("--mtp-num-layers 0",)
RETAINED_UPSTREAM_ARGS = (
    "--advantage-estimator grpo",
    "--use-kl-loss",
    "--kl-loss-coef 0.00",
    "--kl-loss-type low_var_kl",
    "--optimizer adam",
    "--lr 1e-6",
    "--lr-decay-style constant",
    "--weight-decay 0.1",
    "--rollout-temperature 1",
    "--apply-chat-template",
    "--sglang-mem-fraction-static 0.7",
    "--sglang-max-running-requests 256",
    "--sglang-mamba-radix-cache-strategy extra_buffer",
    "--attention-backend flash",
    "--moe-token-dispatcher-type flex",
    "--colocate",
)
UPSTREAM_LAUNCHER_HARDWARE_NOTE = (
    "The pinned upstream launcher docstring names an 8xH200 configuration; "
    "no live Hopper run is recorded here."
)
REFERENCE_DRIVER_NOTE = (
    "See PR #1042 (https://github.com/RL-Align/RL-Kernel/pull/1042): its "
    "pod-reported driver version is unverified and is not duplicated here; "
    "driver_version stays null until a live pinned H100 run records it."
)
INITIAL_SCOPE_PROFILE_FIELDS = {
    "text_backbone": "text_only",
    "bf16_execution": "dtype",
    "ordinary_decode_generation": "ordinary_decode",
    "vision_tower_and_image_video_inputs": "vision_inputs",
    "mtp_training": "mtp_training",
    "speculative_decoding": "speculative_decoding",
    "fp8_quantization": "fp8_quantization",
    "lora_adapters": "lora_adapters",
    "prefill_decode_disaggregation": "prefill_decode_disaggregation",
}
BASE_TOP_LEVEL_KEYS = {
    "schema_version",
    "profile_id",
    "name",
    "description",
    "rfc",
    "task",
    "ordinary_baseline_eligible",
    "scope",
    "model",
    "upstream",
    "mtp",
    "hardware",
    "acceptance",
}
ORDINARY_TOP_LEVEL_KEYS = BASE_TOP_LEVEL_KEYS | {
    "upstream_env_excluded",
    "model_args_overrides",
    "retained_upstream_args",
    "derivation_note",
}
MTP_TOP_LEVEL_KEYS = BASE_TOP_LEVEL_KEYS
SCOPE_KEYS = {
    "acceptance_scope",
    "text_only",
    "dtype",
    "ordinary_decode",
    "mtp_enabled",
    "mtp_training",
    "speculative_decoding",
    "vision_inputs",
    "fp8_quantization",
    "lora_adapters",
    "prefill_decode_disaggregation",
}
SCOPE_BOOL_KEYS = SCOPE_KEYS - {"acceptance_scope", "dtype"}
MODEL_KEYS = {
    "manifest_path",
    "manifest_id",
    "model_id",
    "hf_repo",
    "revision",
    "architecture",
    "model_type",
    "text_model_type",
    "config_fingerprint_model_type",
    "dtype",
    "num_hidden_layers",
    "mtp_num_hidden_layers",
}
UPSTREAM_KEYS = {"repository", "revision", *UPSTREAM_PATHS}
ORDINARY_MTP_KEYS = {
    "enabled",
    "training",
    "speculative_decoding",
    "upstream_args_excluded",
    "note",
}
MTP_KEYS = {
    "enabled",
    "training",
    "speculative_decoding",
    "algorithm",
    "num_layers",
    "loss_scaling_factor",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "upstream_args",
    "note",
}
HARDWARE_KEYS = {
    "target",
    "reference_gpu_model",
    "reference_manifest",
    "reference_manifest_pr",
    "reference_manifest_status",
    "upstream_launcher_hardware_note",
    "gpu_count",
    "gpu_count_status",
    "topology",
    "topology_status",
    "container_digest",
    "container_digest_status",
    "driver_version",
    "driver_version_status",
    "reference_driver_note",
    "live_h100_run",
    "live_h100_run_status",
}
ACCEPTANCE_KEYS = {"status", "gate", "bitwise_claim", "live_h100_run", "evidence", "note"}


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path} must contain a JSON object"
    return data


def _miles_checkout_at_pinned_revision() -> Path | None:
    # The probe may itself raise on hardened layouts: on a non-root CI runner
    # the mode-700 /root prefix makes stat() fail with EACCES, and pathlib
    # only swallows ENOENT/ENOTDIR-class errors. Treat any inaccessible
    # checkout the same as an absent one and skip the deepened verification.
    try:
        if not LOCAL_MILES_CHECKOUT.is_dir():
            return None
    except OSError:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(LOCAL_MILES_CHECKOUT), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or result.stdout.strip() != MILES_REVISION:
        return None
    return LOCAL_MILES_CHECKOUT


def _expected_initial_scope_values(profile_name: str) -> dict[str, Any]:
    mtp_reference = profile_name == MTP_NAME
    return {
        "text_backbone": True,
        "bf16_execution": "bfloat16",
        "ordinary_decode_generation": not mtp_reference,
        "vision_tower_and_image_video_inputs": False,
        "mtp_training": mtp_reference,
        "speculative_decoding": mtp_reference,
        "fp8_quantization": False,
        "lora_adapters": False,
        "prefill_decode_disaggregation": False,
    }


def _assert_container_digest_consistency(profile: dict[str, Any]) -> None:
    hardware = profile["hardware"]
    digest = hardware["container_digest"]
    status = hardware["container_digest_status"]
    assert isinstance(status, str)
    if digest is None:
        assert status.lower().startswith("pending")
    else:
        assert isinstance(digest, str)
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
        assert "pending" not in status.lower()


@pytest.fixture(scope="module")
def model_manifest() -> dict[str, Any]:
    return _load_json(MODEL_MANIFEST)


@pytest.fixture(scope="module")
def profiles() -> dict[str, dict[str, Any]]:
    return {name: _load_json(PROFILE_DIR / f"{name}.json") for name in PROFILE_NAMES}


def _assert_profile_schema(profile: dict[str, Any], expected_name: str) -> None:
    expected_top_level_keys = (
        ORDINARY_TOP_LEVEL_KEYS if expected_name == ORDINARY_NAME else MTP_TOP_LEVEL_KEYS
    )
    assert set(profile) == expected_top_level_keys
    assert profile["schema_version"] == SCHEMA_VERSION
    assert profile["profile_id"] == f"miles_{expected_name}"
    assert profile["name"] == expected_name
    assert isinstance(profile["description"], str) and profile["description"].strip()
    assert profile["rfc"] == 642
    assert profile["task"] == 5
    assert isinstance(profile["ordinary_baseline_eligible"], bool)

    scope = profile["scope"]
    assert isinstance(scope, dict)
    assert set(scope) == SCOPE_KEYS
    assert isinstance(scope["acceptance_scope"], str) and scope["acceptance_scope"].strip()
    assert scope["dtype"] == "bfloat16"
    for key in SCOPE_BOOL_KEYS:
        assert isinstance(scope[key], bool), f"scope.{key} must be a boolean"

    model = profile["model"]
    assert isinstance(model, dict)
    assert set(model) == MODEL_KEYS
    assert model["manifest_path"] == "configs/models/qwen3_6_35b_a3b.json"
    assert model["dtype"] == "bfloat16"
    assert model["num_hidden_layers"] == 40
    assert model["mtp_num_hidden_layers"] == 1
    assert model["config_fingerprint_model_type"] == "qwen3_5_moe_text"
    assert re.fullmatch(r"[0-9a-f]{40}", str(model["revision"]))

    upstream = profile["upstream"]
    assert isinstance(upstream, dict)
    assert set(upstream) == UPSTREAM_KEYS
    assert upstream["repository"] == MILES_REPOSITORY
    assert re.fullmatch(r"[0-9a-f]{40}", str(upstream["revision"]))
    for key, expected in UPSTREAM_PATHS.items():
        assert upstream[key] == expected

    if expected_name == ORDINARY_NAME:
        assert set(profile["upstream_env_excluded"]) == set(ORDINARY_ENV_EXCLUDED)
        assert set(profile["model_args_overrides"]) == set(ORDINARY_MODEL_ARGS_OVERRIDES)
        retained = profile["retained_upstream_args"]
        assert isinstance(retained, list)
        assert all(isinstance(flag, str) and flag.strip() for flag in retained)
        assert isinstance(profile["derivation_note"], str)
        assert profile["derivation_note"].strip()

    mtp = profile["mtp"]
    assert isinstance(mtp, dict)
    for key in ("enabled", "training", "speculative_decoding"):
        assert isinstance(mtp[key], bool), f"mtp.{key} must be a boolean"
    assert isinstance(mtp["note"], str) and mtp["note"].strip()
    if expected_name == ORDINARY_NAME:
        assert set(mtp) == ORDINARY_MTP_KEYS
        assert isinstance(mtp["upstream_args_excluded"], list)
        assert all(isinstance(flag, str) for flag in mtp["upstream_args_excluded"])
    else:
        assert set(mtp) == MTP_KEYS
        assert isinstance(mtp["algorithm"], str) and mtp["algorithm"].strip()
        assert isinstance(mtp["num_layers"], int)
        assert isinstance(mtp["loss_scaling_factor"], float)
        for key in (
            "speculative_num_steps",
            "speculative_eagle_topk",
            "speculative_num_draft_tokens",
        ):
            assert isinstance(mtp[key], int), f"mtp.{key} must be an integer"
        assert isinstance(mtp["upstream_args"], list)
        assert all(isinstance(flag, str) for flag in mtp["upstream_args"])

    hardware = profile["hardware"]
    assert isinstance(hardware, dict)
    assert set(hardware) == HARDWARE_KEYS
    assert hardware["target"] == "hopper"
    assert hardware["reference_gpu_model"] == "NVIDIA H100 80GB HBM3"
    assert hardware["reference_manifest"] == HARDWARE_MANIFEST_REL
    assert hardware["reference_manifest_pr"] == PR_1042_URL
    assert hardware["reference_manifest_status"] == "pending_pr_1042_merge"
    assert hardware["upstream_launcher_hardware_note"] == UPSTREAM_LAUNCHER_HARDWARE_NOTE
    assert hardware["gpu_count"] is None
    assert hardware["gpu_count_status"] == "pending"
    assert hardware["topology"] is None
    assert hardware["topology_status"] == "pending"
    assert hardware["driver_version"] is None
    assert hardware["driver_version_status"] == "pending"
    assert hardware["reference_driver_note"] == REFERENCE_DRIVER_NOTE
    assert hardware["live_h100_run"] is None
    assert hardware["live_h100_run_status"] == "pending"
    _assert_container_digest_consistency(profile)

    acceptance = profile["acceptance"]
    assert isinstance(acceptance, dict)
    assert set(acceptance) == ACCEPTANCE_KEYS
    assert acceptance["status"] == "pending"
    assert isinstance(acceptance["gate"], str) and acceptance["gate"].strip()
    assert acceptance["bitwise_claim"] is False
    assert acceptance["live_h100_run"] is None
    assert acceptance["evidence"] is None
    assert isinstance(acceptance["note"], str) and acceptance["note"].strip()


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_json_schema(profiles: dict[str, dict[str, Any]], name: str) -> None:
    assert (PROFILE_DIR / f"{name}.json").is_file()
    _assert_profile_schema(profiles[name], name)


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profiles_mirror_task1_model_manifest(
    profiles: dict[str, dict[str, Any]],
    model_manifest: dict[str, Any],
    name: str,
) -> None:
    profile = profiles[name]
    model = profile["model"]
    identity = model_manifest["model_identity"]
    fingerprint = identity["config_fingerprint"]

    assert ROOT / model["manifest_path"] == MODEL_MANIFEST
    assert model["manifest_id"] == model_manifest["manifest_id"]
    assert model["model_id"] == identity["model_id"]
    assert model["hf_repo"] == identity["hf_repo"]
    assert model["revision"] == identity["revision"]
    assert model["architecture"] == identity["architecture"]
    assert model["model_type"] == identity["model_type"] == "qwen3_5_moe"
    assert model["text_model_type"] == identity["text_model_type"] == "qwen3_5_moe_text"
    assert model["config_fingerprint_model_type"] == fingerprint["model_type"]
    assert model["config_fingerprint_model_type"] == "qwen3_5_moe_text"
    assert model["dtype"] == fingerprint["dtype"] == profile["scope"]["dtype"] == "bfloat16"
    assert model["num_hidden_layers"] == fingerprint["num_hidden_layers"] == 40
    assert model["mtp_num_hidden_layers"] == fingerprint["mtp_num_hidden_layers"] == 1


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profiles_cross_check_all_initial_scope_entries(
    profiles: dict[str, dict[str, Any]],
    model_manifest: dict[str, Any],
    name: str,
) -> None:
    initial_scope = model_manifest["initial_scope"]
    included = initial_scope["included"]
    excluded = initial_scope["excluded"]
    assert len(included) == 3
    assert len(excluded) == 6
    assert len(set(included)) == 3
    assert len(set(excluded)) == 6
    assert set(included).isdisjoint(excluded)
    manifest_entries = set(included) | set(excluded)
    assert manifest_entries == set(INITIAL_SCOPE_PROFILE_FIELDS)
    expected_values = _expected_initial_scope_values(name)
    assert set(expected_values) == manifest_entries

    profile_scope = profiles[name]["scope"]
    for entry in included:
        field = INITIAL_SCOPE_PROFILE_FIELDS[entry]
        assert (
            profile_scope[field] == expected_values[entry]
        ), f"{name}: included initial_scope entry {entry} should map to scope.{field}"
    for entry in excluded:
        field = INITIAL_SCOPE_PROFILE_FIELDS[entry]
        assert (
            profile_scope[field] == expected_values[entry]
        ), f"{name}: excluded initial_scope entry {entry} should map to scope.{field}"

    if name == ORDINARY_NAME:
        assert all(
            profile_scope[INITIAL_SCOPE_PROFILE_FIELDS[entry]] is False for entry in excluded
        )


def test_ordinary_profile_is_bf16_text_only_with_mtp_disabled(
    profiles: dict[str, dict[str, Any]],
) -> None:
    profile = profiles[ORDINARY_NAME]
    scope = profile["scope"]
    mtp = profile["mtp"]

    assert profile["ordinary_baseline_eligible"] is True
    assert scope["acceptance_scope"] == "rfc642_task5_ordinary_bf16_hopper_baseline"
    assert scope["text_only"] is True
    assert scope["dtype"] == "bfloat16"
    assert scope["ordinary_decode"] is True
    assert scope["mtp_enabled"] is False
    assert scope["mtp_training"] is False
    assert scope["speculative_decoding"] is False
    assert mtp["enabled"] is False
    assert mtp["training"] is False
    assert mtp["speculative_decoding"] is False
    assert tuple(mtp["upstream_args_excluded"]) == MTP_EXCLUDED_FLAGS
    assert tuple(profile["upstream_env_excluded"]) == ORDINARY_ENV_EXCLUDED
    assert tuple(profile["model_args_overrides"]) == ORDINARY_MODEL_ARGS_OVERRIDES
    assert tuple(profile["retained_upstream_args"]) == RETAINED_UPSTREAM_ARGS
    derivation_note = profile["derivation_note"]
    assert "scripts/run_qwen3_6_35b_a3b_mtp.py" in derivation_note
    assert "scripts/models/qwen3.6-35B-A3B.py" in derivation_note
    assert "SGLANG_ENABLE_SPEC_V2=1" in derivation_note
    assert "SGLANG_ENABLE_SPEC_V2 must be unset" in derivation_note
    assert "--mtp-num-layers 1" in derivation_note
    assert "--mtp-num-layers 0" in derivation_note
    assert "does not disable MTP layer construction" in derivation_note


def test_mtp_profile_is_explicitly_separate_from_ordinary_acceptance(
    profiles: dict[str, dict[str, Any]],
) -> None:
    ordinary = profiles[ORDINARY_NAME]
    mtp_profile = profiles[MTP_NAME]
    scope = mtp_profile["scope"]
    mtp = mtp_profile["mtp"]

    assert ordinary["ordinary_baseline_eligible"] is True
    assert mtp_profile["ordinary_baseline_eligible"] is False
    assert scope["acceptance_scope"] == "upstream_mtp_reference_only"
    assert ordinary["scope"]["acceptance_scope"] == "rfc642_task5_ordinary_bf16_hopper_baseline"
    assert scope["acceptance_scope"] != ordinary["scope"]["acceptance_scope"]
    assert scope["text_only"] is True
    assert scope["dtype"] == "bfloat16"
    assert scope["ordinary_decode"] is False
    assert ordinary["scope"]["ordinary_decode"] is True
    assert scope["mtp_enabled"] is True
    assert ordinary["scope"]["mtp_enabled"] is False
    assert scope["mtp_training"] is True
    assert ordinary["scope"]["mtp_training"] is False
    assert scope["speculative_decoding"] is True
    assert ordinary["scope"]["speculative_decoding"] is False
    assert mtp["enabled"] is True
    assert ordinary["mtp"]["enabled"] is False
    assert mtp["training"] is True
    assert ordinary["mtp"]["training"] is False
    assert mtp["speculative_decoding"] is True
    assert ordinary["mtp"]["speculative_decoding"] is False
    assert mtp["algorithm"] == "EAGLE"
    assert mtp["num_layers"] == 1
    assert mtp["loss_scaling_factor"] == 0.2
    assert mtp["speculative_num_steps"] == 2
    assert mtp["speculative_eagle_topk"] == 1
    assert mtp["speculative_num_draft_tokens"] == 3
    assert tuple(mtp["upstream_args"]) == MTP_UPSTREAM_FLAGS
    assert [arg.split(" ", 1)[0] for arg in mtp["upstream_args"]] == list(
        ordinary["mtp"]["upstream_args_excluded"]
    )
    assert mtp_profile["acceptance"]["gate"] != ordinary["acceptance"]["gate"]
    assert mtp_profile["acceptance"]["status"] == "pending"
    assert ordinary["acceptance"]["status"] == "pending"


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profiles_pin_expected_upstream_refs(
    profiles: dict[str, dict[str, Any]], name: str
) -> None:
    upstream = profiles[name]["upstream"]

    assert upstream["repository"] == MILES_REPOSITORY
    assert upstream["revision"] == MILES_REVISION
    for key, expected in UPSTREAM_PATHS.items():
        assert upstream[key] == expected

    checkout = _miles_checkout_at_pinned_revision()
    if checkout is None:
        return
    for relative_path in UPSTREAM_PATHS.values():
        assert (checkout / relative_path).is_file()
    launcher_text = (checkout / UPSTREAM_PATHS["recipe_launcher"]).read_text(encoding="utf-8")
    assert "SGLANG_ENABLE_SPEC_V2" in launcher_text
    for retained_arg in RETAINED_UPSTREAM_ARGS:
        assert retained_arg in launcher_text
    model_args_text = (checkout / UPSTREAM_PATHS["model_arguments"]).read_text(encoding="utf-8")
    assert "--mtp-num-layers 1" in model_args_text


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profiles_keep_run_digest_and_acceptance_honestly_pending(
    profiles: dict[str, dict[str, Any]], name: str
) -> None:
    profile = profiles[name]
    acceptance = profile["acceptance"]

    assert acceptance["status"] == "pending"
    assert acceptance["live_h100_run"] is None
    assert acceptance["evidence"] is None
    assert acceptance["bitwise_claim"] is False
    _assert_container_digest_consistency(profile)

    serialized = json.dumps(profile)
    assert "pass" not in serialized.lower()
