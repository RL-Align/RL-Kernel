# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired native / RL-Kernel profiles for Qwen3-8B Dense on one Ascend 910B.

The paired profiles pin every reproducibility input and differ only in the
operator implementation selection (and the hook/plugin flags those selections
need).  This module validates that contract and builds the dry-run evidence
record consumed by Task 39/40 tooling.  It never claims NPU execution: the
record is explicitly marked as dry-run unless a real hardware run fills it in.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from rl_engine.integrations.orchestrators.verl.launch import (
    WORKER_HOOK_ENV,
    WORKER_HOOK_MODULE,
)
from rl_engine.integrations.orchestrators.verl import launch as verl_launch

PAIRED_SCHEMA_VERSION = "rlkernel.verl.ascend.qwen3_8b_dense_paired.v1"
VALIDATION_RECORD_SCHEMA_VERSION = "rlkernel.verl.ascend.paired_validation_record.v1"
DEFAULT_CONFIG_DIR = (
    Path(__file__).resolve().parents[4]
    / "configs"
    / "integrations"
    / "orchestrators"
    / "verl"
    / "ascend"
)
DEFAULT_NATIVE_CONFIG_NAME = "qwen3-8b-dense-tp1-cp1-native.json"
DEFAULT_RLKERNEL_CONFIG_NAME = "qwen3-8b-dense-tp1-cp1-rlkernel.json"

SUPPORTED_ROLES = frozenset({"native", "rl_kernel"})
SUPPORTED_CHIPS = frozenset({"Ascend 910B", "Ascend910B"})
SUPPORTED_PLATFORMS = frozenset({"ascend", "npu"})
SUPPORTED_ASCEND_TRANSPORTS = frozenset({"shared-memory", "local-clone"})
SUPPORTED_ASCEND_INSTALL_ADAPTERS = frozenset({"in-process-reload", "checkpoint-reload"})
TRAINING_NATIVE_ENTRYPOINT = "megatron.training.initialize"
TRAINING_RL_KERNEL_ENTRYPOINT = (
    "rl_engine.integrations.engines.train.megatron.runtime.initialize_from_environment"
)
ROLLOUT_NATIVE_ENTRYPOINT = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
ROLLOUT_RL_KERNEL_ENTRYPOINT = (
    "rl_engine.integrations.engines.rollout.vllm.runtime.register_vllm_plugin"
)
ORCHESTRATOR_ENTRYPOINT = "verl.trainer.main_ppo"
LAUNCHER_MODULE = "rl_engine.integrations.orchestrators.verl.launch"
PLUGIN_ENTRY_POINT_NAME = "rl_kernel"
PLUGIN_ENTRY_POINT_GROUP = "vllm.general_plugins"
PLUGIN_ENTRY_POINT_VALUE = (
    "rl_engine.integrations.engines.rollout.vllm.runtime:register_vllm_plugin"
)
PLUGIN_ENTRY_POINT = f"{PLUGIN_ENTRY_POINT_NAME} = {PLUGIN_ENTRY_POINT_VALUE}"
FORBIDDEN_ORCHESTRATOR_FLAGS = ("--custom-megatron-init-path",)
LOCKED_HYDRA_CONFIG_NAME = "ppo_megatron_trainer"
LOCKED_HYDRA_CONFIG_NAME_TOKEN = f"--config-name={LOCKED_HYDRA_CONFIG_NAME}"
LOCKED_VERL_ROLLOUT_NAME = "vllm"
LOCKED_VERL_TRAINER_DEVICE = "npu"
PINNED_MODEL_REPO_ID = "Qwen/Qwen3-8B"
PINNED_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PINNED_TOKENIZER_REPO_ID = "Qwen/Qwen3-8B"
PINNED_TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
REJECTED_VERL_V060_OVERRIDE_KEYS = frozenset(
    {
        "actor_rollout_ref.model.revision",
        "actor_rollout_ref.model.tokenizer_path",
        "actor_rollout_ref.rollout.seed",
    }
)
RL_KERNEL_ONLY_ENV_PREFIXES = ("RL_KERNEL_",)
LOCKED_HYDRA_TOPOLOGY_OVERRIDES = {
    "actor_rollout_ref.actor.megatron.tensor_model_parallel_size": "1",
    "actor_rollout_ref.actor.megatron.context_parallel_size": "1",
    "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size": "1",
    "actor_rollout_ref.actor.megatron.sequence_parallel": "false",
    "actor_rollout_ref.rollout.tensor_model_parallel_size": "1",
}
LOCKED_HYDRA_PROFILE_OVERRIDE_KEYS = (
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
    "actor_rollout_ref.rollout.name",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
    "critic.ppo_mini_batch_size",
    "critic.ppo_micro_batch_size_per_gpu",
    "trainer.device",
    "trainer.nnodes",
    "trainer.n_gpus_per_node",
)
LOCKED_HYDRA_CONFIG_PREFIXES = (
    "actor_rollout_ref.actor.megatron",
    "actor_rollout_ref.rollout",
)
ALLOWED_HYDRA_OVERRIDE_KEYS = frozenset(
    {
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.ppo_mini_batch_size",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
        "actor_rollout_ref.actor.megatron.seed",
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size",
        "actor_rollout_ref.actor.megatron.context_parallel_size",
        "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size",
        "actor_rollout_ref.actor.megatron.sequence_parallel",
        "actor_rollout_ref.rollout.name",
        "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "actor_rollout_ref.rollout.temperature",
        "actor_rollout_ref.rollout.top_p",
        "actor_rollout_ref.rollout.top_k",
        "actor_rollout_ref.rollout.max_model_len",
        "actor_rollout_ref.rollout.max_num_seqs",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.calculate_log_probs",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
        "critic.ppo_mini_batch_size",
        "critic.ppo_micro_batch_size_per_gpu",
        "data.tokenizer",
        "data.train_files",
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "trainer.device",
        "trainer.nnodes",
        "trainer.n_gpus_per_node",
        "trainer.total_training_steps",
        "trainer.save_freq",
    }
)
_HYDRA_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_HYDRA_PLACEHOLDER_PATTERN = re.compile(r"^\{[a-z_][a-z0-9_]*\}$")
_HYDRA_FORBIDDEN_VALUE_CHARS = frozenset("{}[]'\"`,;\\<>")
_ALLOWED_PLACEHOLDER_NAMES = frozenset(
    {
        "python",
        "launch_target",
        "model_path",
        "tokenizer_path",
        "model_revision",
        "prompt_data",
        "learning_rate",
        "seed",
        "temperature",
        "top_p",
        "top_k",
        "rollout_seed",
        "max_model_len",
        "rollout_batch_size",
        "samples_per_prompt",
        "train_global_batch_size",
        "max_prompt_len",
        "max_response_len",
        "rollout_steps",
        "generation_update_interval",
        "save_freq",
    }
)
SUPPORTED_OPERATOR_IMPLEMENTATIONS = frozenset({"production", "rl_kernel"})
REQUIRED_OPERATOR_MODULES = ("attention", "ffn", "logp")
REQUIRED_TOP_LEVEL_KEYS = (
    "schema_version",
    "name",
    "description",
    "pair",
    "provenance",
    "model",
    "hardware",
    "software",
    "precision",
    "batching",
    "sampling",
    "data",
    "operators",
    "weight_update",
    "launch",
    "paths",
    "defaults",
)
REQUIRED_MODEL_KEYS = (
    "repo_id",
    "revision",
    "tokenizer_repo_id",
    "tokenizer_revision",
    "architecture",
    "model_type",
    "density",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "padded_vocab_size",
    "max_position_embeddings",
    "rope_theta",
    "rms_norm_eps",
    "hidden_act",
    "swiglu",
    "tie_word_embeddings",
    "attention_bias",
    "qk_norm",
    "dtype",
    "quantization",
)
REQUIRED_SOFTWARE_KEYS = (
    "python",
    "torch",
    "torch_npu",
    "cann",
    "hccn_tool",
    "vllm",
    "vllm_ascend",
    "verl",
    "megatron_core",
    "mindspeed",
    "rl_kernel_target_commit",
    "rl_kernel_pr_752_commit",
    "rl_kernel_pr_1372_commit",
    "rl_kernel_pr_1375_commit",
    "rl_kernel_pr_1507_commit",
    "rl_kernel_pr_1509_commit",
    "rl_kernel_pr_1510_commit",
)
REQUIRED_PRECISION_KEYS = (
    "weights",
    "activations",
    "logits",
    "logprob",
    "accumulation",
    "reduction",
)
REQUIRED_BATCHING_KEYS = (
    "train_global_batch_size",
    "train_micro_batch_size",
    "rollout_batch_size",
    "samples_per_prompt",
    "max_prompt_len",
    "max_response_len",
    "max_model_len",
    "max_tokens_per_gpu",
    "rollout_steps",
    "generation_update_interval",
    "save_freq",
)
REQUIRED_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "top_k_disabled",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "seed",
    "rollout_seed",
    "logprobs_mode",
    "skip_special_tokens",
)
REQUIRED_DATA_KEYS = (
    "dataset",
    "revision",
    "split",
    "source_file",
    "prompt_format",
    "seed",
    "deduplicate_by_source_index",
    "prepare_script",
)
REQUIRED_WEIGHT_UPDATE_KEYS = (
    "protocol",
    "transport",
    "staging",
    "install_adapter",
    "cache_fence",
    "full_state_only",
    "lora_supported",
    "require_parameter_change",
    "fail_closed",
)
REQUIRED_LAUNCH_KEYS = (
    "orchestrator",
    "entrypoint",
    "launcher",
    "training",
    "rollout",
    "env",
    "command_template",
    "repro_command",
)
REQUIRED_PATHS_KEYS = (
    "workspace",
    "model_root",
    "tokenizer_root",
    "prompt_data",
    "output_root",
    "verl_root",
    "vllm_root",
    "megatron_root",
    "mindspeed_root",
    "python",
)
ALLOWED_PAIR_TOP_LEVEL_DIFFERENCES = frozenset(
    {"name", "description", "pair", "operators", "launch"}
)
ALLOWED_LAUNCH_DIFFERENCES = frozenset(
    {
        "launcher",
        "training.custom_init_path",
        "rollout.plugin",
        "env.RL_KERNEL_ATTENTION_CASE",
        "env.RL_KERNEL_FFN_CASE",
        "env.RL_KERNEL_LOGP_CASE",
        "env.RL_KERNEL_VLLM_INTEGRATION",
        "env.RL_KERNEL_VLLM_REAL_VOCAB_SIZE",
        "env.RL_KERNEL_VLLM_PADDED_VOCAB_SIZE",
        f"env.{WORKER_HOOK_ENV}",
    }
)
EXPECTED_PROVENANCE_PRS = {
    752: {
        "state": "merged",
        "commit": "5ba0e5f836d2c3e577e0f13c035a3ec6268ef19f",
    },
    1372: {
        "state": "merged",
        "commit": "891764cbc9cdac7c110fc0a5a12bdd8d73664ce1",
    },
    1375: {
        "state": "merged",
        "commit": "b7ff09f42dbb60e887e9e9a5a61bd4769952e333",
    },
    1507: {
        "state": "merged",
        "commit": "9819c1a42c928d7a4be0a5accdd0c72310b05d6b",
    },
    1509: {
        "state": "merged",
        "commit": "6203ee4ed74644aeca1fca4ae75c2fd556d19e2b",
    },
    1510: {
        "state": "merged",
        "commit": "367022afdecd5cf4d9f6c0dad0a0e34c128e05d4",
    },
}


class PairedConfigError(ValueError):
    """Raised when a paired Ascend verl profile violates its contract."""


def _expect_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PairedConfigError(f"{path} must be a mapping, got {type(value).__name__}")
    return value


def _expect_keys(
    mapping: Mapping[str, Any],
    required: Sequence[str],
    path: str,
    *,
    allow_extra: bool = False,
) -> None:
    missing = [key for key in required if key not in mapping]
    if missing:
        raise PairedConfigError(f"{path} is missing required keys: {', '.join(missing)}")
    if not allow_extra:
        extra = sorted(set(mapping) - set(required))
        if extra:
            raise PairedConfigError(f"{path} has unsupported keys: {', '.join(extra)}")


def _expect_str(value: Any, path: str, *, non_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise PairedConfigError(f"{path} must be a string, got {type(value).__name__}")
    if non_empty and not value.strip():
        raise PairedConfigError(f"{path} must not be empty")
    return value


def _expect_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise PairedConfigError(f"{path} must be a boolean, got {type(value).__name__}")
    return value


def _expect_int(value: Any, path: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PairedConfigError(f"{path} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise PairedConfigError(f"{path} must be >= {minimum}, got {value}")
    return value


def _expect_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PairedConfigError(f"{path} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise PairedConfigError(f"{path} must be finite, got {value!r}")
    return number


def _expect_sha256(value: Any, path: str) -> str:
    text = _expect_str(value, path)
    if len(text) != 40 or any(ch not in "0123456789abcdef" for ch in text):
        raise PairedConfigError(
            f"{path} must be a 40-character lowercase hex revision, got {text!r}"
        )
    return text


def _expect_exact(value: Any, expected: Any, path: str) -> None:
    if value != expected:
        raise PairedConfigError(f"{path} must be {expected!r}, got {value!r}")


def load_profile(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PairedConfigError(f"paired profile does not exist: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise PairedConfigError(f"invalid JSON in paired profile {config_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PairedConfigError(f"paired profile must be a JSON object: {config_path}")
    return payload


def resolve_config_paths(
    *,
    config_dir: str | Path | None = None,
    native_config: str | Path | None = None,
    rl_kernel_config: str | Path | None = None,
) -> tuple[Path, Path]:
    base = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    native = Path(native_config) if native_config is not None else base / DEFAULT_NATIVE_CONFIG_NAME
    rl_kernel = (
        Path(rl_kernel_config)
        if rl_kernel_config is not None
        else base / DEFAULT_RLKERNEL_CONFIG_NAME
    )
    return native, rl_kernel


def _official_model_fingerprint() -> Mapping[str, Any]:
    from rl_engine.models.qwen3.spec import OFFICIAL_FINGERPRINT

    return OFFICIAL_FINGERPRINT


def _validate_provenance(profile: Mapping[str, Any]) -> None:
    provenance = _expect_mapping(profile["provenance"], "provenance")
    _expect_keys(
        provenance,
        (
            "issue",
            "tasks",
            "prs",
            "base_main_commit",
            "base_target_commit",
            "hardware_validation",
        ),
        "provenance",
    )
    issue = _expect_str(provenance["issue"], "provenance.issue")
    if "#563" not in issue:
        raise PairedConfigError("provenance.issue must reference RL-Align/RL-Kernel#563")
    tasks = provenance["tasks"]
    if not isinstance(tasks, list) or not {"Task 39", "Task 40"} <= set(tasks):
        raise PairedConfigError("provenance.tasks must list Task 39 and Task 40")
    _expect_sha256(provenance["base_main_commit"], "provenance.base_main_commit")
    _expect_sha256(provenance["base_target_commit"], "provenance.base_target_commit")
    prs = provenance["prs"]
    if not isinstance(prs, list):
        raise PairedConfigError("provenance.prs must be a list")
    by_number: dict[int, Mapping[str, Any]] = {}
    for index, entry in enumerate(prs):
        item = _expect_mapping(entry, f"provenance.prs[{index}]")
        number = _expect_int(item.get("number"), f"provenance.prs[{index}].number", minimum=1)
        by_number[number] = item
    for number, expected in EXPECTED_PROVENANCE_PRS.items():
        if number not in by_number:
            raise PairedConfigError(f"provenance.prs must pin PR #{number}")
        item = by_number[number]
        for key, value in expected.items():
            _expect_exact(item.get(key), value, f"provenance.prs[#{number}].{key}")
    hardware = _expect_mapping(provenance["hardware_validation"], "provenance.hardware_validation")
    _expect_keys(hardware, ("executed", "status", "note"), "provenance.hardware_validation")
    executed = _expect_bool(hardware["executed"], "provenance.hardware_validation.executed")
    if executed:
        raise PairedConfigError(
            "v1 paired profile must not claim hardware execution; "
            "record real Ascend evidence in a separate run report"
        )
    _expect_str(hardware["status"], "provenance.hardware_validation.status")
    _expect_str(hardware["note"], "provenance.hardware_validation.note")


def _validate_model(model: Mapping[str, Any]) -> None:
    _expect_keys(model, REQUIRED_MODEL_KEYS, "model")
    for key in (
        "repo_id",
        "revision",
        "tokenizer_repo_id",
        "tokenizer_revision",
        "architecture",
        "model_type",
        "density",
        "dtype",
        "quantization",
    ):
        _expect_str(model[key], f"model.{key}")
    _expect_sha256(model["revision"], "model.revision")
    _expect_sha256(model["tokenizer_revision"], "model.tokenizer_revision")
    _expect_exact(model["repo_id"], PINNED_MODEL_REPO_ID, "model.repo_id")
    _expect_exact(model["revision"], PINNED_MODEL_REVISION, "model.revision")
    _expect_exact(
        model["tokenizer_repo_id"],
        PINNED_TOKENIZER_REPO_ID,
        "model.tokenizer_repo_id",
    )
    _expect_exact(
        model["tokenizer_revision"],
        PINNED_TOKENIZER_REVISION,
        "model.tokenizer_revision",
    )
    _expect_exact(model["architecture"], "Qwen3ForCausalLM", "model.architecture")
    _expect_exact(model["model_type"], "qwen3", "model.model_type")
    _expect_exact(model["density"], "dense", "model.density")
    _expect_exact(model["dtype"], "bfloat16", "model.dtype")
    _expect_exact(model["quantization"], "none", "model.quantization")
    _expect_int(model["padded_vocab_size"], "model.padded_vocab_size", minimum=1)
    if model["padded_vocab_size"] < model["vocab_size"]:
        raise PairedConfigError("model.padded_vocab_size must be >= model.vocab_size")

    fingerprint = _official_model_fingerprint()
    for key, expected in fingerprint.items():
        actual = model.get(key)
        if actual != expected:
            raise PairedConfigError(
                f"model.{key} drifted from pinned Qwen3-8B spec: "
                f"expected {expected!r}, got {actual!r}"
            )


def _validate_hardware(hardware: Mapping[str, Any]) -> None:
    _expect_keys(
        hardware,
        ("platform", "device_type", "chip", "node_count", "device_count", "topology"),
        "hardware",
    )
    platform = _expect_str(hardware["platform"], "hardware.platform").lower()
    if platform not in SUPPORTED_PLATFORMS:
        raise PairedConfigError(
            f"unsupported hardware.platform {hardware['platform']!r}; "
            "this v1 profile supports Ascend NPU only"
        )
    _expect_exact(hardware["device_type"], "npu", "hardware.device_type")
    chip = _expect_str(hardware["chip"], "hardware.chip")
    if chip not in SUPPORTED_CHIPS:
        raise PairedConfigError(
            f"unsupported Ascend chip {chip!r}; this v1 profile supports Ascend 910B only"
        )
    _expect_exact(
        _expect_int(hardware["node_count"], "hardware.node_count", minimum=1),
        1,
        "hardware.node_count",
    )
    _expect_exact(
        _expect_int(hardware["device_count"], "hardware.device_count", minimum=1),
        1,
        "hardware.device_count",
    )
    topology = _expect_mapping(hardware["topology"], "hardware.topology")
    expected_topology_keys = (
        "tensor_parallel",
        "context_parallel",
        "pipeline_parallel",
        "data_parallel",
        "expert_parallel",
        "sequence_parallel",
        "rollout_prefill_context_parallel",
        "rollout_decode_context_parallel",
    )
    _expect_keys(topology, expected_topology_keys, "hardware.topology")
    for key in expected_topology_keys:
        if key == "sequence_parallel":
            continue
        _expect_exact(
            _expect_int(topology[key], f"hardware.topology.{key}", minimum=1),
            1,
            f"hardware.topology.{key}",
        )
    _expect_exact(
        _expect_bool(topology["sequence_parallel"], "hardware.topology.sequence_parallel"),
        False,
        "hardware.topology.sequence_parallel",
    )


def _validate_software(software: Mapping[str, Any], provenance: Mapping[str, Any]) -> None:
    _expect_keys(software, REQUIRED_SOFTWARE_KEYS, "software")
    for key in REQUIRED_SOFTWARE_KEYS:
        _expect_str(software[key], f"software.{key}")
    _expect_exact(
        software["rl_kernel_target_commit"],
        provenance["base_target_commit"],
        "software.rl_kernel_target_commit",
    )
    pr_commits = {item["number"]: item for item in provenance["prs"] if isinstance(item, Mapping)}
    for number in EXPECTED_PROVENANCE_PRS:
        key = f"rl_kernel_pr_{number}_commit"
        _expect_exact(
            software[key],
            pr_commits[number].get("commit"),
            f"software.{key}",
        )


def _validate_precision(precision: Mapping[str, Any]) -> None:
    _expect_keys(precision, REQUIRED_PRECISION_KEYS, "precision")
    expected = {
        "weights": "bfloat16",
        "activations": "bfloat16",
        "logits": "float32",
        "logprob": "float32",
        "accumulation": "float32",
        "reduction": "float32",
    }
    for key in REQUIRED_PRECISION_KEYS:
        _expect_exact(precision[key], expected[key], f"precision.{key}")


def _validate_batching(batching: Mapping[str, Any]) -> None:
    _expect_keys(batching, REQUIRED_BATCHING_KEYS, "batching")
    for key in REQUIRED_BATCHING_KEYS:
        _expect_int(batching[key], f"batching.{key}", minimum=1)
    if (
        batching["train_global_batch_size"]
        != batching["rollout_batch_size"] * batching["samples_per_prompt"]
    ):
        raise PairedConfigError(
            "batching.train_global_batch_size must equal rollout_batch_size * samples_per_prompt"
        )
    if batching["max_model_len"] < batching["max_prompt_len"] + batching["max_response_len"]:
        raise PairedConfigError(
            "batching.max_model_len must cover max_prompt_len + max_response_len"
        )
    if batching["max_tokens_per_gpu"] > batching["max_model_len"]:
        raise PairedConfigError("batching.max_tokens_per_gpu must not exceed max_model_len")
    if batching["rollout_steps"] < 2:
        raise PairedConfigError("batching.rollout_steps must be >= 2 to cover V0 and V1")
    if batching["generation_update_interval"] != 1:
        raise PairedConfigError(
            "batching.generation_update_interval must be 1 for per-update V0->V1 validation"
        )
    if batching["save_freq"] < 1:
        raise PairedConfigError("batching.save_freq must be >= 1 for paired launch evidence")


def _validate_sampling(sampling: Mapping[str, Any]) -> None:
    _expect_keys(sampling, REQUIRED_SAMPLING_KEYS, "sampling")
    _expect_exact(
        _expect_number(sampling["temperature"], "sampling.temperature"), 1.0, "sampling.temperature"
    )
    _expect_exact(_expect_number(sampling["top_p"], "sampling.top_p"), 1.0, "sampling.top_p")
    _expect_exact(_expect_int(sampling["top_k"], "sampling.top_k"), -1, "sampling.top_k")
    _expect_exact(
        _expect_bool(sampling["top_k_disabled"], "sampling.top_k_disabled"),
        True,
        "sampling.top_k_disabled",
    )
    for key in ("min_p", "frequency_penalty", "presence_penalty"):
        _expect_exact(
            _expect_number(sampling[key], f"sampling.{key}"),
            0.0,
            f"sampling.{key}",
        )
    _expect_exact(
        _expect_number(sampling["repetition_penalty"], "sampling.repetition_penalty"),
        1.0,
        "sampling.repetition_penalty",
    )
    _expect_int(sampling["seed"], "sampling.seed", minimum=0)
    _expect_int(sampling["rollout_seed"], "sampling.rollout_seed", minimum=0)
    _expect_exact(
        sampling["logprobs_mode"],
        "processed_logprobs",
        "sampling.logprobs_mode",
    )
    _expect_exact(
        _expect_bool(sampling["skip_special_tokens"], "sampling.skip_special_tokens"),
        False,
        "sampling.skip_special_tokens",
    )


def _validate_data(data: Mapping[str, Any], sampling: Mapping[str, Any]) -> None:
    _expect_keys(data, REQUIRED_DATA_KEYS, "data")
    for key in ("dataset", "revision", "split", "source_file", "prompt_format", "prepare_script"):
        _expect_str(data[key], f"data.{key}")
    _expect_sha256(data["revision"], "data.revision")
    seed = _expect_int(data["seed"], "data.seed", minimum=0)
    if seed != sampling["seed"]:
        raise PairedConfigError("data.seed must equal sampling.seed")
    _expect_exact(
        _expect_bool(
            data["deduplicate_by_source_index"],
            "data.deduplicate_by_source_index",
        ),
        True,
        "data.deduplicate_by_source_index",
    )


def _validate_operators(operators: Mapping[str, Any], role: str) -> None:
    _expect_keys(operators, REQUIRED_OPERATOR_MODULES, "operators")
    expected = "production" if role == "native" else "rl_kernel"
    for module in REQUIRED_OPERATOR_MODULES:
        entry = _expect_mapping(operators[module], f"operators.{module}")
        _expect_keys(entry, ("training", "rollout"), f"operators.{module}")
        for target in ("training", "rollout"):
            value = _expect_str(entry[target], f"operators.{module}.{target}")
            if value not in SUPPORTED_OPERATOR_IMPLEMENTATIONS:
                raise PairedConfigError(
                    f"operators.{module}.{target} has unsupported implementation {value!r}"
                )
            if value != expected:
                raise PairedConfigError(
                    f"operators.{module}.{target} must be {expected!r} "
                    f"for role {role!r}, got {value!r}"
                )


def _validate_weight_update(weight_update: Mapping[str, Any]) -> None:
    _expect_keys(weight_update, REQUIRED_WEIGHT_UPDATE_KEYS, "weight_update")
    _expect_exact(
        weight_update["protocol"],
        "versioned-publish-import-ack-reject-release",
        "weight_update.protocol",
    )
    transport = _expect_str(weight_update["transport"], "weight_update.transport")
    if transport not in SUPPORTED_ASCEND_TRANSPORTS:
        raise PairedConfigError(
            f"weight_update.transport {transport!r} is not supported on Ascend; "
            f"choose one of {sorted(SUPPORTED_ASCEND_TRANSPORTS)}"
        )
    _expect_exact(weight_update["staging"], "cpu-full-state", "weight_update.staging")
    adapter = _expect_str(weight_update["install_adapter"], "weight_update.install_adapter")
    if adapter not in SUPPORTED_ASCEND_INSTALL_ADAPTERS:
        raise PairedConfigError(
            f"weight_update.install_adapter {adapter!r} is not supported on Ascend; "
            f"choose one of {sorted(SUPPORTED_ASCEND_INSTALL_ADAPTERS)}"
        )
    _expect_exact(
        weight_update["cache_fence"],
        "VLLMWeightUpdateCacheFence",
        "weight_update.cache_fence",
    )
    _expect_exact(
        _expect_bool(weight_update["full_state_only"], "weight_update.full_state_only"),
        True,
        "weight_update.full_state_only",
    )
    _expect_exact(
        _expect_bool(weight_update["lora_supported"], "weight_update.lora_supported"),
        False,
        "weight_update.lora_supported",
    )
    _expect_exact(
        _expect_bool(
            weight_update["require_parameter_change"],
            "weight_update.require_parameter_change",
        ),
        True,
        "weight_update.require_parameter_change",
    )
    _expect_exact(
        _expect_bool(weight_update["fail_closed"], "weight_update.fail_closed"),
        True,
        "weight_update.fail_closed",
    )


def _override_leaf(key: str) -> str:
    leaf = key.rsplit(".", 1)[-1]
    return leaf.replace("-", "_").lower()


def _parse_hydra_override(
    token: str,
    *,
    path: str,
    allow_placeholders: bool = False,
) -> tuple[str, str]:
    if not isinstance(token, str) or not token:
        raise PairedConfigError(f"{path} Hydra override must be a non-empty string")
    if token != token.strip() or any(
        character.isspace() or ord(character) < 32 for character in token
    ):
        raise PairedConfigError(
            f"{path} rejects whitespace/control characters in Hydra override {token!r}"
        )
    if token[0] in "+~?@":
        kind = {
            "+": "forced/add",
            "~": "deletion",
            "?": "weak",
            "@": "package",
        }[token[0]]
        raise PairedConfigError(
            f"{path} rejects {kind} Hydra override syntax {token!r}; only explicit "
            "allowlisted key=value overrides are permitted"
        )
    if token.count("=") != 1:
        raise PairedConfigError(
            f"{path} requires exactly one '=' in scalar Hydra override {token!r}"
        )
    key, value = token.split("=", 1)
    if not _HYDRA_KEY_PATTERN.fullmatch(key):
        raise PairedConfigError(
            f"{path} has an invalid Hydra override key in {token!r}; quoted, nested, "
            "dict/list, deletion and forced override forms are rejected"
        )
    if not value:
        raise PairedConfigError(f"{path} Hydra override {token!r} has an empty value")
    if _HYDRA_PLACEHOLDER_PATTERN.fullmatch(value):
        placeholder_name = value[1:-1]
        if not allow_placeholders:
            raise PairedConfigError(
                f"{path} contains unrendered placeholder value in Hydra override {token!r}"
            )
        if placeholder_name not in _ALLOWED_PLACEHOLDER_NAMES:
            raise PairedConfigError(
                f"{path} references unknown placeholder {{{placeholder_name}}} "
                f"in Hydra override {token!r}"
            )
    elif any(character in value for character in _HYDRA_FORBIDDEN_VALUE_CHARS):
        raise PairedConfigError(
            f"{path} rejects dictionary/list/quoted/nested Hydra override value in {token!r}"
        )
    return key, value


def _validate_hydra_override_entry(
    key: str,
    value: str,
    token: str,
    seen: dict[str, str],
    *,
    path: str,
    locked_overrides: Mapping[str, str],
) -> None:
    for prefix in LOCKED_HYDRA_CONFIG_PREFIXES:
        if (key == prefix or key.startswith(prefix + ".")) and key not in (
            ALLOWED_HYDRA_OVERRIDE_KEYS
        ):
            raise PairedConfigError(
                f"{path} rejects non-whitelisted Hydra override targeting locked config "
                f"prefix {prefix!r}: {token!r}"
            )
    if key not in ALLOWED_HYDRA_OVERRIDE_KEYS:
        raise PairedConfigError(
            f"{path} rejects non-whitelisted Hydra override key {key!r} in {token!r}"
        )
    if key in seen:
        raise PairedConfigError(
            f"{path} has a duplicate Hydra override for {key!r}: {token!r}"
        )
    expected = locked_overrides.get(key)
    if expected is not None and value != expected:
        if key in LOCKED_HYDRA_TOPOLOGY_OVERRIDES:
            leaf = _override_leaf(key)
            raise PairedConfigError(
                f"{path} must keep {leaf}={expected} locked for Ascend single-device "
                f"TP=1/CP=1 profiles; got {token!r}"
            )
        raise PairedConfigError(
            f"{path} must keep locked verl 0.6.0 override {key}={expected!r} "
            f"for the paired Ascend profile; got {token!r}"
        )
    seen[key] = value


def _locked_profile_overrides(profile: Mapping[str, Any]) -> dict[str, str]:
    hardware = _expect_mapping(profile["hardware"], "hardware")
    batching = _expect_mapping(profile["batching"], "batching")
    device = hardware["device_type"]
    if device != LOCKED_VERL_TRAINER_DEVICE:
        raise PairedConfigError(
            f"trainer.device must match profile hardware.device_type "
            f"{LOCKED_VERL_TRAINER_DEVICE!r}, got {device!r}"
        )
    train_global_batch_size = str(batching["train_global_batch_size"])
    train_micro_batch_size = str(batching["train_micro_batch_size"])
    return {
        **LOCKED_HYDRA_TOPOLOGY_OVERRIDES,
        "actor_rollout_ref.actor.ppo_mini_batch_size": train_global_batch_size,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": train_micro_batch_size,
        "actor_rollout_ref.rollout.name": LOCKED_VERL_ROLLOUT_NAME,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": (
            train_micro_batch_size
        ),
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": train_micro_batch_size,
        "critic.ppo_mini_batch_size": train_global_batch_size,
        "critic.ppo_micro_batch_size_per_gpu": train_micro_batch_size,
        "trainer.device": device,
        "trainer.nnodes": str(hardware["node_count"]),
        "trainer.n_gpus_per_node": str(hardware["device_count"]),
    }


def _locked_overrides_for_profile(
    profile: Optional[Mapping[str, Any]],
) -> dict[str, str]:
    if profile is None:
        return dict(LOCKED_HYDRA_TOPOLOGY_OVERRIDES)
    return _locked_profile_overrides(profile)


def _require_locked_override_keys(
    seen: Mapping[str, str],
    locked_overrides: Mapping[str, str],
    *,
    path: str,
) -> None:
    for key, expected in locked_overrides.items():
        if seen.get(key) != expected:
            if key in LOCKED_HYDRA_TOPOLOGY_OVERRIDES:
                raise PairedConfigError(
                    f"{path} must pin the locked topology override {key}={expected!r} "
                    "for Ascend single-device TP=1/CP=1 profiles"
                )
            raise PairedConfigError(
                f"{path} must pin the locked verl 0.6.0 override {key}={expected!r} "
                "for the paired Ascend profile"
            )


def validate_hydra_override_sequence(
    tokens: Sequence[str],
    *,
    path: str = "launch.command_template",
    allow_placeholders: bool = False,
    profile: Optional[Mapping[str, Any]] = None,
) -> dict[str, str]:
    """Strictly validate an ordered sequence of Hydra key=value overrides."""

    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise PairedConfigError(f"{path} Hydra overrides must be a sequence of tokens")
    locked_overrides = _locked_overrides_for_profile(profile)
    seen: dict[str, str] = {}
    for token in tokens:
        key, value = _parse_hydra_override(
            token,
            path=path,
            allow_placeholders=allow_placeholders,
        )
        _validate_hydra_override_entry(
            key,
            value,
            token,
            seen,
            path=path,
            locked_overrides=locked_overrides,
        )
    _require_locked_override_keys(seen, locked_overrides, path=path)
    return seen


def validate_locked_topology_overrides(
    tokens: Sequence[str],
    *,
    path: str = "launch.command_template",
    allow_placeholders: bool = False,
    profile: Optional[Mapping[str, Any]] = None,
) -> dict[str, str]:
    """Fail closed on any TP/CP/parallel override that escapes TP=1/CP=1."""

    locked_overrides = _locked_overrides_for_profile(profile)
    seen: dict[str, str] = {}
    for token in tokens:
        if not isinstance(token, str):
            raise PairedConfigError(f"{path} Hydra override must be a string, got {token!r}")
        if token == LOCKED_HYDRA_CONFIG_NAME_TOKEN:
            continue
        candidate = (
            "=" in token
            or token.startswith(("~", "+", "?", "@"))
            or any(character in token for character in "{}[]'\"")
            or not token.strip()
        )
        if not candidate:
            continue
        key, value = _parse_hydra_override(
            token,
            path=path,
            allow_placeholders=allow_placeholders,
        )
        _validate_hydra_override_entry(
            key,
            value,
            token,
            seen,
            path=path,
            locked_overrides=locked_overrides,
        )
    _require_locked_override_keys(seen, locked_overrides, path=path)
    return seen


def _validate_hydra_config_selection(tokens: Sequence[str], *, path: str) -> None:
    config_tokens = [token for token in tokens if token.startswith("--config-name")]
    if config_tokens != [LOCKED_HYDRA_CONFIG_NAME_TOKEN]:
        raise PairedConfigError(
            f"{path} must select the verl 0.6.0 Megatron config exactly once via "
            f"{LOCKED_HYDRA_CONFIG_NAME_TOKEN!r}; got {config_tokens!r}"
        )


def _hydra_override_tokens(tokens: Sequence[str], *, path: str) -> list[str]:
    _validate_hydra_config_selection(tokens, path=path)
    return [token for token in tokens if token != LOCKED_HYDRA_CONFIG_NAME_TOKEN]


def _reject_invalid_verl_060_override_tokens(tokens: Sequence[str], *, path: str) -> None:
    for token in tokens:
        for key in REJECTED_VERL_V060_OVERRIDE_KEYS:
            if token == key or token.startswith(key + "="):
                raise PairedConfigError(
                    f"{path} must not emit verl 0.6.0 rejected override {key!r}: {token!r}"
                )


def _validate_launch_command_template(
    launch: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> None:
    path = "launch.command_template"
    command = launch["command_template"]
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        raise PairedConfigError(f"{path} must be a non-empty list of strings")
    for flag in FORBIDDEN_ORCHESTRATOR_FLAGS:
        for token in command:
            if flag in token:
                raise PairedConfigError(
                    f"{path} emits the unverified Vime flag {flag!r}; verl.trainer.main_ppo "
                    "does not consume it. Wire the Ascend Megatron training hook through the "
                    "configured launcher instead."
                )
    if command[:3] != ["{python}", "-m", "{launch_target}"]:
        raise PairedConfigError(
            f"{path} must invoke the resolved Python module entry point as "
            "'{python} -m {launch_target}'"
        )
    override_tokens = _hydra_override_tokens(command[3:], path=path)
    _reject_invalid_verl_060_override_tokens(command[3:], path=path)
    validate_hydra_override_sequence(
        override_tokens,
        path=path,
        allow_placeholders=True,
        profile=profile,
    )
    save_freq_tokens = [token for token in command if token.startswith("trainer.save_freq=")]
    expected_token = "trainer.save_freq={save_freq}"
    if save_freq_tokens != [expected_token]:
        raise PairedConfigError(
            f"{path} must contain exactly one '{expected_token}' override so "
            "batching.save_freq is honored for both paired paths"
        )


def _validate_launch(launch: Mapping[str, Any], profile: Mapping[str, Any], role: str) -> None:
    _expect_keys(launch, REQUIRED_LAUNCH_KEYS, "launch")
    _expect_exact(launch["orchestrator"], "verl", "launch.orchestrator")
    _expect_exact(launch["entrypoint"], ORCHESTRATOR_ENTRYPOINT, "launch.entrypoint")
    launcher = launch["launcher"]
    if launcher is not None:
        _expect_str(launcher, "launch.launcher")
    training = _expect_mapping(launch["training"], "launch.training")
    _expect_keys(
        training,
        ("custom_init_path", "native_entrypoint"),
        "launch.training",
    )
    _expect_exact(
        training["native_entrypoint"],
        TRAINING_NATIVE_ENTRYPOINT,
        "launch.training.native_entrypoint",
    )
    rollout = _expect_mapping(launch["rollout"], "launch.rollout")
    _expect_keys(
        rollout,
        ("plugin", "plugin_entry_point", "native_entrypoint", "attention_backend_env"),
        "launch.rollout",
    )
    _expect_exact(
        rollout["native_entrypoint"],
        ROLLOUT_NATIVE_ENTRYPOINT,
        "launch.rollout.native_entrypoint",
    )
    _expect_exact(
        rollout["plugin_entry_point"],
        PLUGIN_ENTRY_POINT,
        "launch.rollout.plugin_entry_point",
    )
    if rollout["attention_backend_env"] is not None:
        raise PairedConfigError(
            "launch.rollout.attention_backend_env must be null on Ascend; "
            "vLLM-Ascend selects AscendAttentionBackend via NPUPlatform"
        )
    env = _expect_mapping(launch["env"], "launch.env")
    expected_case = "P/P" if role == "native" else "R/R"
    expected_integration = "0" if role == "native" else "1"
    expected_custom_init = None if role == "native" else TRAINING_RL_KERNEL_ENTRYPOINT
    expected_plugin = None if role == "native" else ROLLOUT_RL_KERNEL_ENTRYPOINT
    expected_launcher = None if role == "native" else LAUNCHER_MODULE
    _expect_exact(launcher, expected_launcher, "launch.launcher")
    _expect_exact(
        training["custom_init_path"], expected_custom_init, "launch.training.custom_init_path"
    )
    _expect_exact(rollout["plugin"], expected_plugin, "launch.rollout.plugin")
    for key in (
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
    ):
        _expect_exact(
            _expect_str(env.get(key), f"launch.env.{key}"), expected_case, f"launch.env.{key}"
        )
    _expect_exact(
        _expect_str(env.get("RL_KERNEL_VLLM_INTEGRATION"), "launch.env.RL_KERNEL_VLLM_INTEGRATION"),
        expected_integration,
        "launch.env.RL_KERNEL_VLLM_INTEGRATION",
    )
    _expect_exact(
        _expect_str(env.get("RL_KERNEL_CUDA_ONLY"), "launch.env.RL_KERNEL_CUDA_ONLY"),
        "0",
        "launch.env.RL_KERNEL_CUDA_ONLY",
    )
    _expect_exact(
        _expect_str(env.get("RL_KERNEL_SEED"), "launch.env.RL_KERNEL_SEED"),
        str(profile["sampling"]["seed"]),
        "launch.env.RL_KERNEL_SEED",
    )
    _expect_exact(
        _expect_str(env.get("RL_KERNEL_ROLLOUT_SEED"), "launch.env.RL_KERNEL_ROLLOUT_SEED"),
        str(profile["sampling"]["rollout_seed"]),
        "launch.env.RL_KERNEL_ROLLOUT_SEED",
    )
    if role == "rl_kernel":
        _expect_exact(
            _expect_str(
                env.get(WORKER_HOOK_ENV),
                f"launch.env.{WORKER_HOOK_ENV}",
            ),
            WORKER_HOOK_MODULE,
            f"launch.env.{WORKER_HOOK_ENV}",
        )
        _expect_exact(
            _expect_str(
                env.get("RL_KERNEL_VLLM_REAL_VOCAB_SIZE"),
                "launch.env.RL_KERNEL_VLLM_REAL_VOCAB_SIZE",
            ),
            str(profile["model"]["vocab_size"]),
            "launch.env.RL_KERNEL_VLLM_REAL_VOCAB_SIZE",
        )
        _expect_exact(
            _expect_str(
                env.get("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"),
                "launch.env.RL_KERNEL_VLLM_PADDED_VOCAB_SIZE",
            ),
            str(profile["model"]["padded_vocab_size"]),
            "launch.env.RL_KERNEL_VLLM_PADDED_VOCAB_SIZE",
        )
    required_env = {
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
        "RL_KERNEL_VLLM_INTEGRATION",
        "RL_KERNEL_CUDA_ONLY",
        "RL_KERNEL_SEED",
        "RL_KERNEL_ROLLOUT_SEED",
    }
    if role == "rl_kernel":
        required_env |= {
            WORKER_HOOK_ENV,
            "RL_KERNEL_VLLM_REAL_VOCAB_SIZE",
            "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE",
        }
    extra_env = sorted(set(env) - required_env)
    if extra_env:
        raise PairedConfigError(f"launch.env has unexpected keys: {', '.join(extra_env)}")
    _validate_launch_command_template(launch, profile)
    _expect_str(launch["repro_command"], "launch.repro_command")


def _validate_defaults(defaults: Mapping[str, Any]) -> None:
    _expect_keys(
        defaults,
        (
            "learning_rate",
            "weight_decay",
            "max_grad_norm",
            "optimizer",
            "gradient_accumulation_steps",
            "kl_coefficient",
        ),
        "defaults",
    )
    if _expect_number(defaults["learning_rate"], "defaults.learning_rate") <= 0.0:
        raise PairedConfigError("defaults.learning_rate must be > 0")
    if _expect_number(defaults["weight_decay"], "defaults.weight_decay") < 0.0:
        raise PairedConfigError("defaults.weight_decay must be >= 0")
    if _expect_number(defaults["max_grad_norm"], "defaults.max_grad_norm") <= 0.0:
        raise PairedConfigError("defaults.max_grad_norm must be > 0")
    _expect_exact(defaults["optimizer"], "adamw", "defaults.optimizer")
    _expect_int(
        defaults["gradient_accumulation_steps"],
        "defaults.gradient_accumulation_steps",
        minimum=1,
    )
    if _expect_number(defaults["kl_coefficient"], "defaults.kl_coefficient") < 0.0:
        raise PairedConfigError("defaults.kl_coefficient must be >= 0")


def _validate_paths(paths: Mapping[str, Any]) -> None:
    _expect_keys(paths, REQUIRED_PATHS_KEYS, "paths")
    for key in REQUIRED_PATHS_KEYS:
        value = paths[key]
        if value is not None and not isinstance(value, str):
            raise PairedConfigError(f"paths.{key} must be null or a string")


def _validate_path_overrides(paths: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    if paths is None:
        return None
    mapping = _expect_mapping(paths, "paths overrides")
    unsupported = sorted(set(mapping) - set(REQUIRED_PATHS_KEYS))
    if unsupported:
        raise PairedConfigError(
            "paths overrides contain unsupported keys: " + ", ".join(unsupported)
        )
    normalized: dict[str, Any] = {}
    for key, value in mapping.items():
        if value is not None and not isinstance(value, str):
            raise PairedConfigError(f"paths override {key} must be null or a string")
        if isinstance(value, str) and not value.strip():
            raise PairedConfigError(f"paths override {key} must not be an empty string")
        normalized[key] = value
    return normalized


def _validate_save_freq_override(save_freq: Optional[int]) -> Optional[int]:
    if save_freq is None:
        return None
    return _expect_int(save_freq, "save_freq override", minimum=1)


def apply_profile_overrides(
    profile: Mapping[str, Any],
    *,
    paths: Optional[Mapping[str, Any]] = None,
    save_freq: Optional[int] = None,
) -> dict[str, Any]:
    """Merge explicit overrides before validating the effective profile."""

    effective = copy.deepcopy(dict(_expect_mapping(profile, "profile")))
    path_overrides = _validate_path_overrides(paths)
    if path_overrides is not None:
        profile_paths = _expect_mapping(effective.get("paths"), "profile.paths")
        merged = dict(profile_paths)
        merged.update(path_overrides)
        effective["paths"] = merged
    normalized_save_freq = _validate_save_freq_override(save_freq)
    if normalized_save_freq is not None:
        batching = _expect_mapping(effective.get("batching"), "profile.batching")
        effective_batching = dict(batching)
        effective_batching["save_freq"] = normalized_save_freq
        effective["batching"] = effective_batching
    return effective


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _declared_plugin_entry_point() -> str:
    pyproject = _repo_root() / "pyproject.toml"
    try:
        import tomllib

        payload = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PairedConfigError(
            f"cannot read declared vLLM plugin entry point from {pyproject}: {exc}"
        ) from exc
    group = (
        payload.get("project", {})
        .get("entry-points", {})
        .get(PLUGIN_ENTRY_POINT_GROUP, {})
    )
    if not isinstance(group, Mapping):
        raise PairedConfigError(
            f"pyproject.toml project.entry-points.{PLUGIN_ENTRY_POINT_GROUP} must be a table"
        )
    value = group.get(PLUGIN_ENTRY_POINT_NAME)
    if value != PLUGIN_ENTRY_POINT_VALUE:
        raise PairedConfigError(
            f"pyproject.toml must declare {PLUGIN_ENTRY_POINT_GROUP}.{PLUGIN_ENTRY_POINT_NAME} = "
            f"{PLUGIN_ENTRY_POINT_VALUE!r}, got {value!r}"
        )
    return f"{PLUGIN_ENTRY_POINT_NAME} = {value}"


def validate_plugin_entry_point(*, require_installed: bool = False) -> dict[str, Any]:
    """Verify the vLLM general-plugin wiring consumed by Ascend rollout."""

    declared = _declared_plugin_entry_point()
    source = "pyproject.toml"
    installed_distribution = None
    try:
        installed_distribution = importlib.metadata.distribution("RL-Kernel")
    except importlib.metadata.PackageNotFoundError as exc:
        if require_installed:
            raise PairedConfigError(
                "RL-Kernel distribution is not installed in this environment; vLLM cannot "
                f"discover the {PLUGIN_ENTRY_POINT_GROUP}.{PLUGIN_ENTRY_POINT_NAME} entry point"
            ) from exc
    if installed_distribution is not None:
        source = "installed-metadata"
        entries = [
            entry_point
            for entry_point in importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
            if getattr(entry_point, "name", None) == PLUGIN_ENTRY_POINT_NAME
        ]
        if not entries:
            raise PairedConfigError(
                "installed RL-Kernel does not expose the "
                f"{PLUGIN_ENTRY_POINT_GROUP}.{PLUGIN_ENTRY_POINT_NAME} entry point"
            )
        matching = [
            entry_point
            for entry_point in entries
            if getattr(entry_point, "value", None) == PLUGIN_ENTRY_POINT_VALUE
        ]
        if not matching:
            values = sorted({str(getattr(entry_point, "value", None)) for entry_point in entries})
            raise PairedConfigError(
                f"installed {PLUGIN_ENTRY_POINT_NAME} vLLM plugin entry point has an "
                f"unexpected target: {values!r}"
            )
    return {
        "group": PLUGIN_ENTRY_POINT_GROUP,
        "name": PLUGIN_ENTRY_POINT_NAME,
        "value": PLUGIN_ENTRY_POINT_VALUE,
        "declared_entry_point": declared,
        "source": source,
        "verified": True,
    }


def validate_profile(
    profile: Mapping[str, Any],
    *,
    expected_role: Optional[str] = None,
    require_paths: bool = False,
) -> None:
    """Validate one paired profile completely or raise ``PairedConfigError``."""

    profile = _expect_mapping(profile, "profile")
    _expect_keys(profile, REQUIRED_TOP_LEVEL_KEYS, "profile")
    _expect_exact(profile["schema_version"], PAIRED_SCHEMA_VERSION, "schema_version")
    _expect_str(profile["name"], "name")
    _expect_str(profile["description"], "description")
    pair = _expect_mapping(profile["pair"], "pair")
    _expect_keys(pair, ("pair_id", "role", "counterpart"), "pair")
    _expect_str(pair["pair_id"], "pair.pair_id")
    role = _expect_str(pair["role"], "pair.role")
    if role not in SUPPORTED_ROLES:
        raise PairedConfigError(f"pair.role must be one of {sorted(SUPPORTED_ROLES)}, got {role!r}")
    if expected_role is not None and role != expected_role:
        raise PairedConfigError(f"profile role must be {expected_role!r}, got {role!r}")
    _expect_str(pair["counterpart"], "pair.counterpart")
    _validate_provenance(profile)
    _validate_model(_expect_mapping(profile["model"], "model"))
    _validate_hardware(_expect_mapping(profile["hardware"], "hardware"))
    _validate_software(_expect_mapping(profile["software"], "software"), profile["provenance"])
    _validate_precision(_expect_mapping(profile["precision"], "precision"))
    _validate_batching(_expect_mapping(profile["batching"], "batching"))
    _validate_sampling(_expect_mapping(profile["sampling"], "sampling"))
    _validate_data(_expect_mapping(profile["data"], "data"), profile["sampling"])
    _validate_operators(_expect_mapping(profile["operators"], "operators"), role)
    _validate_weight_update(_expect_mapping(profile["weight_update"], "weight_update"))
    _validate_launch(_expect_mapping(profile["launch"], "launch"), profile, role)
    _validate_defaults(_expect_mapping(profile["defaults"], "defaults"))
    _validate_paths(_expect_mapping(profile["paths"], "paths"))
    if require_paths:
        paths = profile["paths"]
        for key in REQUIRED_PATHS_KEYS:
            value = paths[key]
            if value is None:
                raise PairedConfigError(
                    f"paths.{key} is not set; provide a local path for the hardware execution run"
                )
            resolved = Path(value).expanduser()
            if not resolved.exists():
                raise PairedConfigError(f"paths.{key} does not exist: {value}")
            if key == "workspace" and not resolved.is_dir():
                raise PairedConfigError(f"paths.workspace must be a directory: {value}")


def _diff_paths(
    left: Any,
    right: Any,
    prefix: str = "",
) -> dict[str, tuple[Any, Any]]:
    differences: dict[str, tuple[Any, Any]] = {}
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left:
                differences[path] = (None, right[key])
            elif key not in right:
                differences[path] = (left[key], None)
            else:
                differences.update(_diff_paths(left[key], right[key], path))
        return differences
    if left != right:
        differences[prefix] = (left, right)
    return differences


def validate_paired_profiles(
    native_profile: Mapping[str, Any],
    rl_kernel_profile: Mapping[str, Any],
) -> None:
    """Validate both roles and the P-vs-R pairing invariants."""

    validate_profile(native_profile, expected_role="native")
    validate_profile(rl_kernel_profile, expected_role="rl_kernel")
    native_pair = native_profile["pair"]
    rl_pair = rl_kernel_profile["pair"]
    if native_pair["pair_id"] != rl_pair["pair_id"]:
        raise PairedConfigError("paired profiles must share the same pair.pair_id")
    if not native_pair["counterpart"].endswith(".json") or not rl_pair["counterpart"].endswith(
        ".json"
    ):
        raise PairedConfigError("pair.counterpart must name the counterpart profile JSON file")

    all_differences = _diff_paths(native_profile, rl_kernel_profile)
    outside_allowed = sorted(
        path
        for path in all_differences
        if not any(
            path == allowed or path.startswith(allowed + ".")
            for allowed in ALLOWED_PAIR_TOP_LEVEL_DIFFERENCES
        )
    )
    if outside_allowed:
        raise PairedConfigError(
            "native and RL-Kernel profiles must differ only in implementation selection and "
            f"launch hooks; unexpected differences: {', '.join(outside_allowed)}"
        )
    launch_differences = set()
    for path in all_differences:
        if path.startswith("launch."):
            launch_differences.add(path[len("launch.") :])
    unexpected_launch = sorted(launch_differences - ALLOWED_LAUNCH_DIFFERENCES)
    if unexpected_launch:
        raise PairedConfigError(
            "paired launch sections differ outside the intended hook/plugin flags: "
            + ", ".join(unexpected_launch)
        )


def _resolve_reference(reference: str) -> dict[str, Any]:
    if ":" in reference:
        module_name, _, attr_name = reference.partition(":")
    else:
        module_name, attr_name = reference, ""
        try:
            module_spec = importlib.util.find_spec(reference)
        except (ImportError, ModuleNotFoundError, ValueError):
            module_spec = None
        if module_spec is None:
            module_name, _, attr_name = reference.rpartition(".")
    result: dict[str, Any] = {
        "reference": reference,
        "module": module_name,
        "attribute": attr_name,
        "kind": "attribute" if attr_name else "module",
        "available": False,
        "callable": False,
        "reason": None,
    }
    if not module_name:
        result["reason"] = "reference must be a module.attribute or module:attribute path"
        return result
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        result["reason"] = f"module {module_name!r} is not installed in this environment"
        return result
    result["available"] = True
    if module_name.startswith("rl_engine."):
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - defensive import failure
            result["available"] = False
            result["reason"] = f"importing {module_name!r} failed: {exc}"
            return result
        if not attr_name:
            result["kind"] = "module"
            return result
        attribute = getattr(module, attr_name, None)
        if attribute is None:
            result["available"] = False
            result["reason"] = f"{module_name}.{attr_name} is missing"
            return result
        result["callable"] = callable(attribute)
    return result


def _resolve_launcher(reference: str) -> dict[str, Any]:
    module_info = _resolve_reference(reference)
    main_info = _resolve_reference(f"{reference}.main")
    available = bool(module_info["available"] and main_info["available"] and main_info["callable"])
    return {
        "module": reference,
        "entry": f"{reference}.main",
        "available": available,
        "callable": bool(main_info["callable"]),
        "reason": main_info["reason"] or module_info["reason"],
    }


def _resolve_module_reference(reference: str) -> dict[str, Any]:
    """Resolve an importable module without executing its import side effects."""

    module_name, _, attribute = reference.partition(":")
    if not module_name:
        return {
            "reference": reference,
            "module": "",
            "available": False,
            "callable": False,
            "reason": "module reference must be non-empty",
        }
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception as exc:
        spec = None
        reason = f"module {module_name!r} cannot be resolved: {exc}"
    else:
        reason = None if spec is not None else f"module {module_name!r} is not installed"
    return {
        "reference": reference,
        "module": module_name,
        "attribute": attribute,
        "available": spec is not None,
        "callable": False,
        "reason": reason,
    }


def resolve_entrypoints(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the configured launch entry points and merged Task 36 Ascend hooks."""

    validate_profile(profile)
    role = profile["pair"]["role"]
    launch = profile["launch"]
    training = launch["training"]
    rollout = launch["rollout"]
    orchestrator = _resolve_reference(launch["entrypoint"])
    launcher = _resolve_launcher(launch["launcher"]) if launch["launcher"] else None
    training_native = _resolve_reference(training["native_entrypoint"])
    training_rl_kernel = _resolve_reference(
        training["custom_init_path"] or TRAINING_RL_KERNEL_ENTRYPOINT
    )
    rollout_native = _resolve_reference(rollout["native_entrypoint"])
    rollout_rl_kernel = _resolve_reference(rollout["plugin"] or ROLLOUT_RL_KERNEL_ENTRYPOINT)
    training_worker_hook = _resolve_module_reference(WORKER_HOOK_MODULE)
    megatron_runtime = importlib.import_module(
        "rl_engine.integrations.engines.train.megatron.runtime"
    )
    common_ascend_qk = importlib.import_module("rl_engine.integrations.common.ascend_qk")
    common_ascend_block_norm = importlib.import_module(
        "rl_engine.integrations.common.ascend_block_norm"
    )
    common_linear_logp = importlib.import_module("rl_engine.integrations.common.linear_logp")
    vllm_runtime = importlib.import_module("rl_engine.integrations.engines.rollout.vllm.runtime")
    vllm_ascend_attention = importlib.import_module(
        "rl_engine.integrations.engines.rollout.vllm.ascend_attention"
    )
    vllm_ascend_qk = importlib.import_module(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk"
    )
    vllm_ascend_block_norm = importlib.import_module(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm"
    )
    vllm_operators = importlib.import_module(
        "rl_engine.integrations.engines.rollout.vllm.operators"
    )
    hooks = {
        "training_npu_logp_hook": callable(getattr(megatron_runtime, "_patch_npu_logp", None)),
        "training_npu_dispatch_tp1_guard": callable(
            getattr(megatron_runtime, "install_megatron_integration", None)
        ),
        "training_ascend_qk_hook": callable(getattr(common_ascend_qk, "bind_training_qk", None)),
        "training_ascend_block_norm_hook": callable(
            getattr(common_ascend_block_norm, "bind_training", None)
        ),
        "rollout_npu_detector": callable(getattr(vllm_runtime, "_npu_available", None)),
        "rollout_ascend_attention_hook": callable(
            getattr(vllm_ascend_attention, "install_ascend_attention", None)
        ),
        "rollout_ascend_qk_hook": callable(getattr(vllm_ascend_qk, "install_ascend_qk", None)),
        "rollout_ascend_block_norm_hook": callable(
            getattr(vllm_ascend_block_norm, "install_ascend_block_norm", None)
        ),
        "rollout_plugin_hook": callable(getattr(vllm_runtime, "register_vllm_plugin", None)),
        "rollout_attention_operator": hasattr(vllm_ascend_attention, "AscendRolloutAttention"),
        "rollout_ffn_operator": hasattr(vllm_operators, "VllmFFNOperator"),
        "rollout_logp_operator": hasattr(vllm_operators, "VllmLogpOperator"),
        "common_linear_logp_wrapper": hasattr(common_linear_logp, "LinearLogpWrapper"),
        "training_worker_hook_module": bool(training_worker_hook["available"]),
    }
    plugin_entry_point = None
    if role == "rl_kernel":
        missing = [
            name
            for name, present in hooks.items()
            if not present and name != "training_worker_hook_module"
        ]
        if missing:
            raise PairedConfigError(
                "RL-Kernel Ascend Task 36 hooks are missing: " + ", ".join(missing)
            )
        if not training_rl_kernel["available"] or not training_rl_kernel["callable"]:
            raise PairedConfigError(
                f"RL-Kernel training entry point is unavailable: {training_rl_kernel['reason']}"
            )
        if not training_worker_hook["available"]:
            raise PairedConfigError(
                "RL-Kernel training worker hook module is unavailable: "
                f"{training_worker_hook['reason']}"
            )
        if not rollout_rl_kernel["available"] or not rollout_rl_kernel["callable"]:
            raise PairedConfigError(
                "RL-Kernel rollout plugin entry point is unavailable: "
                f"{rollout_rl_kernel['reason']}"
            )
        if launcher is None or not launcher["available"] or not launcher["callable"]:
            reason = launcher["reason"] if launcher is not None else "no launcher configured"
            raise PairedConfigError(
                "RL-Kernel verl launcher wrapping the Megatron training init hook is unavailable: "
                f"{reason}"
            )
        plugin_entry_point = validate_plugin_entry_point(require_installed=False)
        plugin_callable = _resolve_reference(ROLLOUT_RL_KERNEL_ENTRYPOINT)
        if not plugin_callable["available"] or not plugin_callable["callable"]:
            raise PairedConfigError(
                "RL-Kernel vLLM general-plugin entry point target is unavailable: "
                f"{PLUGIN_ENTRY_POINT_VALUE}"
            )
    return {
        "role": role,
        "orchestrator": orchestrator,
        "launch_target": launch["launcher"] or launch["entrypoint"],
        "launcher": launcher,
        "training": {
            "selected": training_rl_kernel if role == "rl_kernel" else training_native,
            "native": training_native,
            "rl_kernel": training_rl_kernel,
            "custom_init_path": training["custom_init_path"],
            "worker_hook_module": training_worker_hook,
        },
        "rollout": {
            "selected": rollout_rl_kernel if role == "rl_kernel" else rollout_native,
            "native": rollout_native,
            "rl_kernel": rollout_rl_kernel,
            "plugin_entry_point": rollout["plugin_entry_point"],
        },
        "plugin_entry_point": plugin_entry_point,
        "hooks_present": hooks,
    }


def _placeholder_values(
    profile: Mapping[str, Any],
    *,
    paths: Optional[Mapping[str, Any]] = None,
    python: Optional[str] = None,
) -> dict[str, str]:
    model = profile["model"]
    batching = profile["batching"]
    sampling = profile["sampling"]
    defaults = profile["defaults"]
    path_values = paths if paths is not None else profile["paths"]
    model_path = path_values.get("model_root") or "/model_root"
    tokenizer_path = path_values.get("tokenizer_root") or model_path
    prompt_data = path_values.get("prompt_data") or profile["data"]["source_file"]
    resolved_python = python or path_values.get("python") or "python3"
    launch_target = profile["launch"]["launcher"] or profile["launch"]["entrypoint"]
    return {
        "python": str(resolved_python),
        "launch_target": str(launch_target),
        "model_path": str(model_path),
        "tokenizer_path": str(tokenizer_path),
        "model_revision": str(model["revision"]),
        "prompt_data": str(prompt_data),
        "learning_rate": str(defaults["learning_rate"]),
        "seed": str(sampling["seed"]),
        "temperature": str(sampling["temperature"]),
        "top_p": str(sampling["top_p"]),
        "top_k": str(sampling["top_k"]),
        "rollout_seed": str(sampling["rollout_seed"]),
        "max_model_len": str(batching["max_model_len"]),
        "rollout_batch_size": str(batching["rollout_batch_size"]),
        "samples_per_prompt": str(batching["samples_per_prompt"]),
        "train_global_batch_size": str(batching["train_global_batch_size"]),
        "max_prompt_len": str(batching["max_prompt_len"]),
        "max_response_len": str(batching["max_response_len"]),
        "rollout_steps": str(batching["rollout_steps"]),
        "generation_update_interval": str(batching["generation_update_interval"]),
        "save_freq": str(batching["save_freq"]),
    }


def build_launch_command(
    profile: Mapping[str, Any],
    *,
    paths: Optional[Mapping[str, Any]] = None,
    python: Optional[str] = None,
    save_freq: Optional[int] = None,
) -> list[str]:
    effective = apply_profile_overrides(profile, paths=paths, save_freq=save_freq)
    validate_profile(effective)
    values = _placeholder_values(effective, python=python)
    try:
        command = [token.format_map(values) for token in effective["launch"]["command_template"]]
    except KeyError as exc:
        raise PairedConfigError(
            f"launch.command_template references unknown placeholder {{{exc.args[0]}}}"
        ) from exc
    expected_prefix = [values["python"], "-m", values["launch_target"]]
    if command[:3] != expected_prefix:
        raise PairedConfigError(
            "rendered launch command must invoke the resolved Python module entry point as "
            "'{python} -m {launch_target}'"
        )
    for flag in FORBIDDEN_ORCHESTRATOR_FLAGS:
        if any(flag in token for token in command):
            raise PairedConfigError(
                f"rendered launch command emits unverified Vime flag {flag!r}"
            )
    override_tokens = _hydra_override_tokens(command[3:], path="rendered launch command")
    _reject_invalid_verl_060_override_tokens(command[3:], path="rendered launch command")
    validate_hydra_override_sequence(
        override_tokens,
        path="rendered launch command",
        allow_placeholders=False,
        profile=effective,
    )
    expected_save_freq = f"trainer.save_freq={effective['batching']['save_freq']}"
    if command.count(expected_save_freq) != 1:
        raise PairedConfigError(
            "rendered launch command must contain exactly one "
            f"{expected_save_freq!r} override so batching.save_freq is honored"
        )
    if effective["pair"]["role"] == "rl_kernel":
        resolve_entrypoints(effective)
    return command


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _untested_fields() -> list[str]:
    return [
        "real_ascend_hardware_execution",
        "vllm_ascend_runtime_install_and_import",
        "ascend_task36_rollout_and_training_hooks_on_npu",
        "end_to_end_train_rollout_logprob_parity_on_npu",
        "npu_peak_memory_per_rank",
        "npu_step_and_iteration_time",
        "ascend_910b_cann_torch_npu_version_verification",
    ]


def load_effective_paired_profiles(
    native_path: str | Path,
    rl_kernel_path: str | Path,
    *,
    paths: Optional[Mapping[str, Any]] = None,
    save_freq: Optional[int] = None,
    require_paths: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load profiles, merge all overrides first, then validate the effective pair."""

    native_path = Path(native_path)
    rl_kernel_path = Path(rl_kernel_path)
    native_raw = load_profile(native_path)
    rl_kernel_raw = load_profile(rl_kernel_path)
    native_profile = apply_profile_overrides(native_raw, paths=paths, save_freq=save_freq)
    rl_kernel_profile = apply_profile_overrides(rl_kernel_raw, paths=paths, save_freq=save_freq)
    validate_profile(
        native_profile,
        expected_role="native",
        require_paths=require_paths,
    )
    validate_profile(
        rl_kernel_profile,
        expected_role="rl_kernel",
        require_paths=require_paths,
    )
    validate_paired_profiles(native_profile, rl_kernel_profile)
    if native_profile["pair"]["counterpart"] != rl_kernel_path.name:
        raise PairedConfigError(
            "native pair.counterpart must equal the RL-Kernel profile filename "
            f"{rl_kernel_path.name!r}"
        )
    if rl_kernel_profile["pair"]["counterpart"] != native_path.name:
        raise PairedConfigError(
            "RL-Kernel pair.counterpart must equal the native profile filename "
            f"{native_path.name!r}"
        )
    return native_profile, rl_kernel_profile


def build_dry_run_record(
    native_path: str | Path,
    rl_kernel_path: str | Path,
    *,
    paths: Optional[Mapping[str, Any]] = None,
    save_freq: Optional[int] = None,
    require_paths: bool = False,
) -> dict[str, Any]:
    native_path = Path(native_path)
    rl_kernel_path = Path(rl_kernel_path)
    native_profile, rl_kernel_profile = load_effective_paired_profiles(
        native_path,
        rl_kernel_path,
        paths=paths,
        save_freq=save_freq,
        require_paths=require_paths,
    )
    native_entrypoints = resolve_entrypoints(native_profile)
    rl_kernel_entrypoints = resolve_entrypoints(rl_kernel_profile)
    return {
        "schema_version": VALIDATION_RECORD_SCHEMA_VERSION,
        "status": "dry_run",
        "mode": "dry_run",
        "hardware_executed": False,
        "pair": {
            "pair_id": native_profile["pair"]["pair_id"],
            "native": {
                "path": str(native_path),
                "sha256": _file_sha256(native_path),
                "name": native_profile["name"],
                "role": "native",
            },
            "rl_kernel": {
                "path": str(rl_kernel_path),
                "sha256": _file_sha256(rl_kernel_path),
                "name": rl_kernel_profile["name"],
                "role": "rl_kernel",
            },
        },
        "paths": copy.deepcopy(native_profile["paths"]),
        "pinned": {
            "model": {
                "repo_id": native_profile["model"]["repo_id"],
                "revision": native_profile["model"]["revision"],
                "tokenizer_repo_id": native_profile["model"]["tokenizer_repo_id"],
                "tokenizer_revision": native_profile["model"]["tokenizer_revision"],
                "dtype": native_profile["model"]["dtype"],
                "fingerprint": dict(_official_model_fingerprint()),
            },
            "hardware": copy.deepcopy(native_profile["hardware"]),
            "software": copy.deepcopy(native_profile["software"]),
            "precision": copy.deepcopy(native_profile["precision"]),
            "batching": copy.deepcopy(native_profile["batching"]),
            "sampling": copy.deepcopy(native_profile["sampling"]),
            "data": copy.deepcopy(native_profile["data"]),
            "weight_update": copy.deepcopy(native_profile["weight_update"]),
        },
        "resolved_entrypoints": {
            "native": native_entrypoints,
            "rl_kernel": rl_kernel_entrypoints,
        },
        "operator_selection": {
            "native": copy.deepcopy(native_profile["operators"]),
            "rl_kernel": copy.deepcopy(rl_kernel_profile["operators"]),
        },
        "launch": {
            "native": {
                "env": copy.deepcopy(native_profile["launch"]["env"]),
                "command": build_launch_command(native_profile),
                "repro_command": native_profile["launch"]["repro_command"],
                "launch_target": native_entrypoints["launch_target"],
                "save_freq": native_profile["batching"]["save_freq"],
            },
            "rl_kernel": {
                "env": copy.deepcopy(rl_kernel_profile["launch"]["env"]),
                "command": build_launch_command(rl_kernel_profile),
                "repro_command": rl_kernel_profile["launch"]["repro_command"],
                "launch_target": rl_kernel_entrypoints["launch_target"],
                "save_freq": rl_kernel_profile["batching"]["save_freq"],
            },
        },
        "result": {
            "correctness": {
                "status": "not_run",
                "comparison": "rollout_vs_training_selected_token_logprob",
                "compared_tokens": None,
                "raw_bit_mismatches": None,
                "max_abs_dlogp": None,
                "approx_kl0": None,
                "clipfrac0": None,
            },
            "peak_memory": {
                "status": "not_run",
                "per_rank_gb": None,
                "scope": "npu_device_memory",
            },
            "step_time": {
                "status": "not_run",
                "training_step_seconds": None,
                "iteration_seconds": None,
            },
            "operator_provenance": {
                "status": "expected_only",
                "expected": {
                    "native": copy.deepcopy(native_profile["operators"]),
                    "rl_kernel": copy.deepcopy(rl_kernel_profile["operators"]),
                },
                "runtime_readbacks": None,
            },
            "untested": _untested_fields(),
        },
        "limitations": [
            (
                "Merged Task 36 Ascend training/rollout hooks (#752, #1372, #1375, #1507, "
                "#1509, #1510) are resolved on test-qwen36-ascend (62868953) but were not "
                "executed on an Ascend 910B host in this dry run."
            ),
            "No Ascend 910B host, CANN/torch_npu stack, vLLM-Ascend or verl runtime was executed.",
            "Hardware correctness, memory and timing fields are intentionally null.",
        ],
        "provenance": copy.deepcopy(native_profile["provenance"]),
    }


def _npu_available() -> bool:
    try:
        import torch

        npu = getattr(torch, "npu", None)
        is_available = getattr(npu, "is_available", None)
        if callable(is_available) and bool(is_available()):
            return True
        import torch_npu  # noqa: F401

        return bool(callable(is_available) and is_available())
    except Exception:
        return False


class PairedExecutionError(PairedConfigError):
    """Raised when hardware execution fails; carries the structured attempt record."""

    def __init__(self, message: str, record: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.record = copy.deepcopy(dict(record))


DEFAULT_EXECUTION_TIMEOUT_SECONDS = 3600.0
_MAX_CAPTURE_CHARS = 65536


def _truncate_output(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
    if len(text) <= _MAX_CAPTURE_CHARS:
        return text
    omitted = len(text) - _MAX_CAPTURE_CHARS
    return f"...[truncated {omitted} chars]...\n" + text[-_MAX_CAPTURE_CHARS:]


def _build_execution_env(
    declared_env: Mapping[str, Any],
    paths: Mapping[str, Any],
    role: Optional[str] = None,
) -> dict[str, str]:
    if role is None:
        declared_keys = {str(key) for key in declared_env}
        role = "rl_kernel" if WORKER_HOOK_ENV in declared_keys else "native"
    if role not in SUPPORTED_ROLES:
        raise PairedConfigError(f"unsupported execution env role {role!r}")
    env = dict(os.environ)
    if role == "native":
        # The native P path must never inherit the RL-Kernel worker import hook
        # or RL-Kernel-only environment from a parent shell that previously ran
        # the R path. Declared native env vars are re-applied below.
        for key in list(env):
            if key == WORKER_HOOK_ENV or key.startswith(RL_KERNEL_ONLY_ENV_PREFIXES):
                env.pop(key, None)
    env.update({str(key): str(value) for key, value in declared_env.items()})
    if role == "native":
        env.pop(WORKER_HOOK_ENV, None)
    python_paths = [str(_repo_root())]
    for key in ("workspace", "verl_root", "vllm_root", "megatron_root", "mindspeed_root"):
        value = paths.get(key)
        if value:
            python_paths.append(str(Path(value).expanduser()))
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        python_paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _default_command_runner(
    command: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _runner_field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _validate_execution_entrypoints(record: Mapping[str, Any]) -> None:
    for role in ("native", "rl_kernel"):
        resolved = record["resolved_entrypoints"][role]
        orchestrator = resolved["orchestrator"]
        if not orchestrator["available"]:
            raise PairedConfigError(
                f"{role} orchestrator entry point {orchestrator['reference']} is unavailable: "
                f"{orchestrator['reason']}"
            )
        selected_training = resolved["training"]["selected"]
        if not selected_training["available"]:
            raise PairedConfigError(
                f"{role} training entry point {selected_training['reference']} is unavailable: "
                f"{selected_training['reason']}"
            )
        selected_rollout = resolved["rollout"]["selected"]
        if not selected_rollout["available"]:
            raise PairedConfigError(
                f"{role} rollout entry point {selected_rollout['reference']} is unavailable: "
                f"{selected_rollout['reason']}"
            )
        if role == "rl_kernel":
            launcher = resolved["launcher"]
            if launcher is None or not launcher["available"] or not launcher["callable"]:
                reason = launcher["reason"] if launcher is not None else "no launcher configured"
                raise PairedConfigError(
                    f"rl_kernel training hook launcher {LAUNCHER_MODULE} is unavailable: {reason}"
                )
            validate_plugin_entry_point(require_installed=True)
    try:
        verl_launch.validate_required_external_modules()
    except verl_launch.VerlLaunchError as exc:
        raise PairedConfigError(str(exc)) from exc


def _invoke_execution_command(
    runner: Callable[..., Any],
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    declaration_env: Mapping[str, Any],
) -> dict[str, Any]:
    started_at = time.perf_counter()
    try:
        completed = runner(list(command), cwd=str(cwd), env=env, timeout=float(timeout))
    except Exception as exc:
        finished_at = time.perf_counter()
        return {
            "command": [str(token) for token in command],
            "cwd": str(cwd),
            "declared_env": {str(k): str(v) for k, v in declaration_env.items()},
            "returncode": None,
            "stdout": None,
            "stderr": None,
            "duration_seconds": finished_at - started_at,
            "started_at": started_at,
            "finished_at": finished_at,
            "error": str(exc),
        }
    finished_at = time.perf_counter()
    returncode = _runner_field(completed, "returncode")
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise PairedConfigError(
            f"command runner returned invalid returncode {returncode!r} for {list(command)!r}"
        )
    return {
        "command": [str(token) for token in command],
        "cwd": str(cwd),
        "declared_env": {str(k): str(v) for k, v in declaration_env.items()},
        "returncode": returncode,
        "stdout": _truncate_output(_runner_field(completed, "stdout")),
        "stderr": _truncate_output(_runner_field(completed, "stderr")),
        "duration_seconds": finished_at - started_at,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def execute_paired_launches(
    native_path: str | Path,
    rl_kernel_path: str | Path,
    *,
    paths: Mapping[str, Any],
    save_freq: Optional[int] = None,
    runner: Optional[Callable[..., Any]] = None,
    timeout: float = DEFAULT_EXECUTION_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute the validated paired native and RL-Kernel verl commands.

    The default runner invokes the resolved commands as subprocesses in the
    effective workspace.  Tests can inject ``runner`` to prove the execution
    path without claiming Ascend hardware evidence (injected runs record
    ``hardware_executed=False`` and explicit execution provenance).
    """

    if not _npu_available():
        raise PairedConfigError(
            "hardware execution requested but Ascend NPU is not available in this process; "
            "use dry-run for local CPU validation"
        )
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise PairedConfigError("execution timeout must be a positive number of seconds")
    record = build_dry_run_record(
        native_path,
        rl_kernel_path,
        paths=paths,
        save_freq=save_freq,
        require_paths=True,
    )
    effective_paths = record["paths"]
    for key in ("workspace", "verl_root", "vllm_root", "megatron_root", "mindspeed_root"):
        if effective_paths.get(key) is None:
            raise PairedConfigError(f"paths.{key} is required for hardware execution")
    workspace = Path(effective_paths["workspace"]).expanduser().resolve()
    if not workspace.is_dir():
        raise PairedConfigError(f"effective workspace is not a directory: {workspace}")
    _validate_execution_entrypoints(record)

    execution_runner = _default_command_runner if runner is None else runner
    executions: list[dict[str, Any]] = []
    execution_record = copy.deepcopy(record)
    execution_record["status"] = "executing"
    execution_record["mode"] = "execute"
    execution_record["hardware_executed"] = False
    execution_record["execution"] = {
        "runner": "subprocess" if runner is None else "injected",
        "workspace": str(workspace),
        "timeout_seconds": float(timeout),
        "commands": executions,
    }
    for role in ("native", "rl_kernel"):
        command = record["launch"][role]["command"]
        declared_env = record["launch"][role]["env"]
        env = _build_execution_env(declared_env, effective_paths, role=role)
        attempt = _invoke_execution_command(
            execution_runner,
            command,
            cwd=workspace,
            env=env,
            timeout=float(timeout),
            declaration_env=declared_env,
        )
        executions.append({"profile": role, **attempt})
        if attempt["returncode"] != 0:
            execution_record["status"] = "failed"
            execution_record["limitations"] = [
                *execution_record["limitations"],
                f"{role} launch command did not exit cleanly; see execution.commands for details.",
            ]
            raise PairedExecutionError(
                f"hardware execution failed for {role} profile: "
                f"returncode={attempt['returncode']!r}, error={attempt.get('error')!r}; "
                "no correctness/hardware result is claimed",
                execution_record,
            )
    execution_record["status"] = "executed"
    execution_record["hardware_executed"] = runner is None
    execution_record["limitations"] = [
        *execution_record["limitations"],
        (
            "Launch commands were invoked; correctness, memory and timing fields remain "
            "unparsed unless a separate hardware run report is produced."
        ),
    ]
    return execution_record
