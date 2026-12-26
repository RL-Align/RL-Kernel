# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import contextlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from rl_engine.integrations.orchestrators.verl import ascend_qwen3_8b as paired
from rl_engine.integrations.orchestrators.verl import launch as verl_launch
from rl_engine.integrations.orchestrators.verl.ascend_qwen3_8b import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_NATIVE_CONFIG_NAME,
    DEFAULT_RLKERNEL_CONFIG_NAME,
    PairedConfigError,
    PairedExecutionError,
    build_dry_run_record,
    build_launch_command,
    execute_paired_launches,
    load_profile,
    resolve_entrypoints,
    validate_locked_topology_overrides,
    validate_paired_profiles,
    validate_profile,
)

REPO_ROOT = Path(__file__).parents[4]

# Frozen subset of the verl 0.6.0 ppo_megatron_trainer Hydra schema keys used
# by the paired launch commands.  This fixture keeps the schema regression test
# runnable without installing Hydra or the external verl checkout.
VERL_V060_PPO_MEGATRON_OVERRIDE_SCHEMA = frozenset(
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


def _paths() -> tuple[Path, Path]:
    config_dir = REPO_ROOT / "configs/integrations/orchestrators/verl/ascend"
    return config_dir / DEFAULT_NATIVE_CONFIG_NAME, config_dir / DEFAULT_RLKERNEL_CONFIG_NAME


def _profiles() -> tuple[dict, dict]:
    native_path, rl_kernel_path = _paths()
    return load_profile(native_path), load_profile(rl_kernel_path)


def _set_path(profile: dict, path: str, value: object) -> None:
    target = profile
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value


def _command_overrides(profile: dict) -> dict[str, str]:
    command = build_launch_command(profile, python="python3")
    return {
        token.split("=", 1)[0]: token.split("=", 1)[1]
        for token in command[3:]
        if token != paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN
    }


def test_paired_profiles_are_complete_and_pinned():
    native, rl_kernel = _profiles()

    validate_profile(native, expected_role="native")
    validate_profile(rl_kernel, expected_role="rl_kernel")
    validate_paired_profiles(native, rl_kernel)

    assert native["schema_version"] == paired.PAIRED_SCHEMA_VERSION
    assert native["pair"]["pair_id"] == rl_kernel["pair"]["pair_id"]
    assert native["pair"]["role"] == "native"
    assert rl_kernel["pair"]["role"] == "rl_kernel"
    assert native["model"]["repo_id"] == "Qwen/Qwen3-8B"
    assert native["model"]["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    assert native["hardware"]["platform"] == "ascend"
    assert native["hardware"]["chip"] == "Ascend 910B"
    assert native["hardware"]["topology"]["tensor_parallel"] == 1
    assert native["hardware"]["topology"]["context_parallel"] == 1
    assert native["sampling"]["temperature"] == 1.0
    assert native["sampling"]["top_p"] == 1.0
    assert native["sampling"]["top_k"] == -1
    assert native["sampling"]["top_k_disabled"] is True
    assert native["weight_update"]["transport"] == "shared-memory"
    assert native["weight_update"]["lora_supported"] is False
    assert native["provenance"]["hardware_validation"]["executed"] is False
    assert set(native["software"]) >= set(paired.REQUIRED_SOFTWARE_KEYS)
    assert set(native["operators"]) == {"attention", "ffn", "logp"}
    assert set(rl_kernel["operators"]) == {"attention", "ffn", "logp"}


def test_native_and_rl_kernel_profiles_differ_only_in_intended_fields():
    native, rl_kernel = _profiles()

    differences = paired._diff_paths(native, rl_kernel)
    assert differences

    native_ops = {
        (module, target): value
        for module, entry in native["operators"].items()
        for target, value in entry.items()
    }
    rl_ops = {
        (module, target): value
        for module, entry in rl_kernel["operators"].items()
        for target, value in entry.items()
    }
    assert set(native_ops.values()) == {"production"}
    assert set(rl_ops.values()) == {"rl_kernel"}

    assert native["launch"]["env"]["RL_KERNEL_ATTENTION_CASE"] == "P/P"
    assert rl_kernel["launch"]["env"]["RL_KERNEL_ATTENTION_CASE"] == "R/R"
    assert native["launch"]["env"]["RL_KERNEL_VLLM_INTEGRATION"] == "0"
    assert rl_kernel["launch"]["env"]["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert native["launch"]["training"]["custom_init_path"] is None
    assert (
        rl_kernel["launch"]["training"]["custom_init_path"] == paired.TRAINING_RL_KERNEL_ENTRYPOINT
    )
    assert native["launch"]["rollout"]["plugin"] is None
    assert rl_kernel["launch"]["rollout"]["plugin"] == paired.ROLLOUT_RL_KERNEL_ENTRYPOINT
    assert native["launch"]["launcher"] is None
    assert rl_kernel["launch"]["launcher"] == paired.LAUNCHER_MODULE
    assert "custom_init_argument" not in native["launch"]["training"]
    assert "custom_init_argument" not in rl_kernel["launch"]["training"]

    native_command = build_launch_command(native, python="python3")
    rl_kernel_command = build_launch_command(rl_kernel, python="python3")
    assert native_command[: len(native["launch"]["command_template"])] == [
        token.format_map(paired._placeholder_values(native, python="python3"))
        for token in native["launch"]["command_template"]
    ]
    assert native_command[:3] == ["python3", "-m", paired.ORCHESTRATOR_ENTRYPOINT]
    assert rl_kernel_command[:3] == ["python3", "-m", paired.LAUNCHER_MODULE]
    assert native_command[3:] == rl_kernel_command[3:]
    assert "--custom-megatron-init-path" not in native_command
    assert "--custom-megatron-init-path" not in rl_kernel_command
    assert "trainer.save_freq=1" in native_command
    assert "trainer.save_freq=1" in rl_kernel_command


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("hardware.topology.tensor_parallel", 2, "tensor_parallel"),
        ("hardware.topology.context_parallel", 2, "context_parallel"),
        ("hardware.topology.pipeline_parallel", 2, "pipeline_parallel"),
        ("hardware.topology.sequence_parallel", True, "sequence_parallel"),
        ("hardware.platform", "cuda", "unsupported hardware.platform"),
        ("hardware.device_type", "cuda", "hardware.device_type"),
        ("hardware.node_count", 2, "hardware.node_count"),
        ("hardware.device_count", 8, "hardware.device_count"),
        ("hardware.chip", "H100", "unsupported Ascend chip"),
        ("model.dtype", "float16", "model.dtype"),
        ("model.revision", "not-a-sha", "model.revision"),
        ("model.head_dim", 64, "model.head_dim"),
        ("precision.logits", "bfloat16", "precision.logits"),
        ("sampling.temperature", 0.7, "sampling.temperature"),
        ("sampling.top_p", 0.95, "sampling.top_p"),
        ("sampling.top_k", 50, "sampling.top_k"),
        ("sampling.top_k_disabled", False, "sampling.top_k_disabled"),
        ("weight_update.transport", "cuda-vmm", "not supported on Ascend"),
        ("weight_update.transport", "cuda-ipc", "not supported on Ascend"),
        ("weight_update.install_adapter", "cuda-vmm-external-storage", "not supported on Ascend"),
        ("weight_update.lora_supported", True, "lora_supported"),
        ("weight_update.full_state_only", False, "full_state_only"),
        ("weight_update.fail_closed", False, "fail_closed"),
        ("launch.env.RL_KERNEL_CUDA_ONLY", "1", "RL_KERNEL_CUDA_ONLY"),
        ("launch.rollout.attention_backend_env", "FLASH_ATTN", "attention_backend_env"),
    ],
)
def test_unsupported_topology_device_or_operator_selection_fails_closed(path, value, match):
    native, _ = _profiles()
    mutated = copy.deepcopy(native)
    _set_path(mutated, path, value)

    with pytest.raises(PairedConfigError, match=match):
        validate_profile(mutated, expected_role="native")


def test_unsupported_operator_selection_and_missing_hook_flags_fail_closed():
    _, rl_kernel = _profiles()
    mixed = copy.deepcopy(rl_kernel)
    mixed["operators"]["ffn"]["rollout"] = "production"
    with pytest.raises(PairedConfigError, match="operators.ffn.rollout"):
        validate_profile(mixed, expected_role="rl_kernel")

    frozen_native = copy.deepcopy(_profiles()[0])
    frozen_native["operators"]["attention"]["training"] = "rl_kernel"
    with pytest.raises(PairedConfigError, match="operators.attention.training"):
        validate_profile(frozen_native, expected_role="native")

    missing_plugin = copy.deepcopy(rl_kernel)
    missing_plugin["launch"]["rollout"]["plugin"] = None
    with pytest.raises(PairedConfigError, match="launch.rollout.plugin"):
        validate_profile(missing_plugin, expected_role="rl_kernel")

    missing_vocab = copy.deepcopy(rl_kernel)
    del missing_vocab["launch"]["env"]["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"]
    with pytest.raises(PairedConfigError, match="RL_KERNEL_VLLM_REAL_VOCAB_SIZE"):
        validate_profile(missing_vocab, expected_role="rl_kernel")


def test_provenance_execution_claim_and_schema_completeness_fail_closed():
    native, _ = _profiles()

    claimed = copy.deepcopy(native)
    claimed["provenance"]["hardware_validation"]["executed"] = True
    with pytest.raises(PairedConfigError, match="must not claim hardware execution"):
        validate_profile(claimed)

    missing = copy.deepcopy(native)
    del missing["sampling"]
    with pytest.raises(PairedConfigError, match="missing required keys: sampling"):
        validate_profile(missing)

    extra = copy.deepcopy(native)
    extra["unexpected"] = 1
    with pytest.raises(PairedConfigError, match="unsupported keys: unexpected"):
        validate_profile(extra)

    bad_pr = copy.deepcopy(native)
    bad_pr["provenance"]["prs"][0]["commit"] = "0" * 40
    with pytest.raises(PairedConfigError, match=r"prs\[#752\]"):
        validate_profile(bad_pr)

    bad_rollout_pr = copy.deepcopy(native)
    for item in bad_rollout_pr["provenance"]["prs"]:
        if item["number"] == 1507:
            item["commit"] = "0" * 40
            break
    with pytest.raises(PairedConfigError, match=r"prs\[#1507\]"):
        validate_profile(bad_rollout_pr)


def test_pairing_invariant_rejects_drift_outside_launch_hooks():
    native, rl_kernel = _profiles()
    drifted = copy.deepcopy(rl_kernel)
    drifted["defaults"]["weight_decay"] = 0.01
    with pytest.raises(PairedConfigError, match="must differ only"):
        validate_paired_profiles(native, drifted)

    unexpected_launch = copy.deepcopy(rl_kernel)
    template = list(unexpected_launch["launch"]["command_template"])
    template[template.index("actor_rollout_ref.rollout.temperature={temperature}")] = (
        "actor_rollout_ref.rollout.temperature=0.5"
    )
    unexpected_launch["launch"]["command_template"] = template
    with pytest.raises(PairedConfigError, match="intended hook/plugin flags"):
        validate_paired_profiles(native, unexpected_launch)

    removed_vime_field = copy.deepcopy(rl_kernel)
    removed_vime_field["launch"]["training"]["custom_init_argument"] = "--other-hook"
    with pytest.raises(PairedConfigError, match="unsupported keys"):
        validate_profile(removed_vime_field, expected_role="rl_kernel")

    same_role = copy.deepcopy(rl_kernel)
    same_role["pair"]["role"] = "native"
    with pytest.raises(PairedConfigError, match="profile role must be"):
        validate_paired_profiles(native, same_role)


def test_resolve_entrypoints_finds_native_and_rl_kernel_hooks():
    native, rl_kernel = _profiles()

    native_resolved = resolve_entrypoints(native)
    rl_resolved = resolve_entrypoints(rl_kernel)

    assert native_resolved["role"] == "native"
    assert native_resolved["training"]["selected"]["reference"] == paired.TRAINING_NATIVE_ENTRYPOINT
    assert native_resolved["rollout"]["selected"]["reference"] == paired.ROLLOUT_NATIVE_ENTRYPOINT

    assert rl_resolved["role"] == "rl_kernel"
    selected_training = rl_resolved["training"]["selected"]
    selected_rollout = rl_resolved["rollout"]["selected"]
    assert selected_training["reference"] == paired.TRAINING_RL_KERNEL_ENTRYPOINT
    assert selected_training["available"] is True
    assert selected_training["callable"] is True
    assert selected_rollout["reference"] == paired.ROLLOUT_RL_KERNEL_ENTRYPOINT
    assert selected_rollout["available"] is True
    assert selected_rollout["callable"] is True

    hooks = rl_resolved["hooks_present"]
    assert hooks
    assert all(hooks.values())
    assert {
        "training_npu_logp_hook",
        "training_npu_dispatch_tp1_guard",
        "training_ascend_qk_hook",
        "training_ascend_block_norm_hook",
        "rollout_npu_detector",
        "rollout_ascend_attention_hook",
        "rollout_ascend_qk_hook",
        "rollout_ascend_block_norm_hook",
        "rollout_plugin_hook",
        "rollout_attention_operator",
        "rollout_ffn_operator",
        "rollout_logp_operator",
        "common_linear_logp_wrapper",
        "training_worker_hook_module",
    } <= set(hooks)


def test_dry_run_record_marks_hardware_fields_untested(tmp_path: Path):
    native_path, rl_kernel_path = _paths()
    record = build_dry_run_record(native_path, rl_kernel_path)
    output = tmp_path / "record.json"
    output.write_text(json.dumps(record), encoding="utf-8")

    assert record["status"] == "dry_run"
    assert record["hardware_executed"] is False
    assert record["result"]["correctness"]["status"] == "not_run"
    assert record["result"]["correctness"]["compared_tokens"] is None
    assert record["result"]["peak_memory"]["status"] == "not_run"
    assert record["result"]["step_time"]["status"] == "not_run"
    assert record["result"]["operator_provenance"]["status"] == "expected_only"
    assert "real_ascend_hardware_execution" in record["result"]["untested"]
    assert record["pair"]["native"]["sha256"] == paired._file_sha256(native_path)
    assert record["pair"]["rl_kernel"]["sha256"] == paired._file_sha256(rl_kernel_path)
    assert record["launch"]["native"]["env"]["RL_KERNEL_ATTENTION_CASE"] == "P/P"
    assert record["launch"]["rl_kernel"]["env"]["RL_KERNEL_ATTENTION_CASE"] == "R/R"
    assert record["resolved_entrypoints"]["rl_kernel"]["hooks_present"]
    assert all(record["resolved_entrypoints"]["rl_kernel"]["hooks_present"].values())


def test_validation_script_matches_configs_and_fails_closed_for_execute(
    tmp_path: Path, monkeypatch
):
    script = REPO_ROOT / "scripts/check_ascend_qwen3_8b_paired_config.py"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    output_path = tmp_path / "dry-run.json"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "dry-run",
            "--config-dir",
            str(DEFAULT_CONFIG_DIR),
            "--output",
            str(output_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert json.loads(output_path.read_text(encoding="utf-8")) == record
    assert record["mode"] == "dry_run"
    assert record["hardware_executed"] is False
    assert record["launch"]["native"]["command"][:3] == [
        "python3",
        "-m",
        paired.ORCHESTRATOR_ENTRYPOINT,
    ]
    assert record["launch"]["rl_kernel"]["command"][:3] == [
        "python3",
        "-m",
        paired.LAUNCHER_MODULE,
    ]
    for role in ("native", "rl_kernel"):
        assert "--custom-megatron-init-path" not in record["launch"][role]["command"]

    native, rl_kernel = _profiles()
    assert record["launch"]["native"]["env"] == native["launch"]["env"]
    assert record["launch"]["rl_kernel"]["env"] == rl_kernel["launch"]["env"]

    execute = subprocess.run(
        [sys.executable, str(script), "--mode", "execute", "--config-dir", str(DEFAULT_CONFIG_DIR)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert execute.returncode == 2
    if paired._npu_available():
        assert "paths.workspace is not set" in execute.stderr
    else:
        assert "Ascend NPU is not available" in execute.stderr

    native_path, rl_kernel_path = _paths()
    monkeypatch.setattr(paired, "_npu_available", lambda: False)
    with pytest.raises(PairedConfigError, match="Ascend NPU is not available"):
        execute_paired_launches(
            native_path,
            rl_kernel_path,
            paths=_effective_paths(tmp_path),
            runner=lambda *args, **kwargs: None,
        )


def _effective_paths(root: Path) -> dict[str, str]:
    directories = {
        "workspace": root / "workspace",
        "model_root": root / "model",
        "tokenizer_root": root / "tokenizer",
        "output_root": root / "output",
        "verl_root": root / "verl",
        "vllm_root": root / "vllm",
        "megatron_root": root / "megatron",
        "mindspeed_root": root / "mindspeed",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    prompt_data = root / "prompt.jsonl"
    prompt_data.write_text("{}\n", encoding="utf-8")
    python = root / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    paths = {key: str(value) for key, value in directories.items()}
    paths["prompt_data"] = str(prompt_data)
    paths["python"] = str(python)
    return paths


def _write_fake_runtime(root: Path, *, missing: tuple[str, ...] = ()) -> None:
    if "verl" not in missing:
        (root / "verl/trainer").mkdir(parents=True)
        (root / "verl/__init__.py").write_text("", encoding="utf-8")
        (root / "verl/trainer/__init__.py").write_text("", encoding="utf-8")
        (root / "verl/trainer/main_ppo.py").write_text(
            "def main():\n    return 0\n",
            encoding="utf-8",
        )
    if "megatron" not in missing:
        (root / "megatron").mkdir()
        (root / "megatron/__init__.py").write_text("", encoding="utf-8")
        (root / "megatron/training.py").write_text(
            "def initialize(*args, **kwargs):\n    return None\n",
            encoding="utf-8",
        )
    if "vllm_ascend" not in missing:
        (root / "vllm_ascend/attention").mkdir(parents=True)
        (root / "vllm_ascend/__init__.py").write_text("", encoding="utf-8")
        (root / "vllm_ascend/attention/__init__.py").write_text("", encoding="utf-8")
        (root / "vllm_ascend/attention/attention_v1.py").write_text(
            "class AscendAttentionBackend:\n    pass\n",
            encoding="utf-8",
        )
    for package in ("hydra", "vllm"):
        if package not in missing:
            (root / package).mkdir()
            (root / package / "__init__.py").write_text("", encoding="utf-8")


def _pop_fake_modules(modules_before: set[str], fake_root: Path) -> None:
    """Remove only modules loaded from ``fake_root`` without disturbing real packages."""
    resolved_root = str(fake_root.resolve())
    for name in set(sys.modules) - modules_before:
        module = sys.modules.get(name)
        if module is None:
            continue
        mod_file = getattr(module, "__file__", None)
        mod_paths = list(getattr(module, "__path__", ()) or ())
        locations = ([mod_file] if mod_file else []) + mod_paths
        if any(str(Path(loc).resolve()).startswith(resolved_root) for loc in locations):
            sys.modules.pop(name, None)


def _mutated_profile_files(tmp_path: Path, *, role: str, mutate) -> tuple[Path, Path]:
    native_path, rl_kernel_path = _paths()
    directory = tmp_path / ("mutated-" + role)
    directory.mkdir()
    native_copy = directory / native_path.name
    rl_copy = directory / rl_kernel_path.name
    native_copy.write_text(native_path.read_text(encoding="utf-8"), encoding="utf-8")
    rl_copy.write_text(rl_kernel_path.read_text(encoding="utf-8"), encoding="utf-8")
    target = native_copy if role == "native" else rl_copy
    payload = json.loads(target.read_text(encoding="utf-8"))
    mutate(payload)
    target.write_text(json.dumps(payload), encoding="utf-8")
    return native_copy, rl_copy


def test_locked_tp_cp_overrides_rejected_across_validation_resolver_builder_and_execute(
    tmp_path: Path, monkeypatch
):
    native, rl_kernel = _profiles()
    mutations = (
        ("actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1", "=8"),
        ("actor_rollout_ref.actor.megatron.context_parallel_size=1", "=8"),
        ("actor_rollout_ref.actor.megatron.sequence_parallel=false", "=true"),
        ("actor_rollout_ref.rollout.tensor_model_parallel_size=1", "=8"),
    )
    for profile, role in ((native, "native"), (rl_kernel, "rl_kernel")):
        for old_token, suffix in mutations:
            mutated = copy.deepcopy(profile)
            template = mutated["launch"]["command_template"]
            index = template.index(old_token)
            template[index] = old_token.split("=")[0] + suffix
            with pytest.raises(PairedConfigError, match="Ascend single-device"):
                validate_profile(mutated, expected_role=role)
            with pytest.raises(PairedConfigError, match="Ascend single-device"):
                build_launch_command(mutated)
            with pytest.raises(PairedConfigError, match="Ascend single-device"):
                resolve_entrypoints(mutated)

    with pytest.raises(PairedConfigError, match="tensor_model_parallel_size"):
        validate_locked_topology_overrides(
            ["actor_rollout_ref.actor.megatron.tensor_model_parallel_size=8"]
        )
    locked = validate_locked_topology_overrides(
        [
            "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.context_parallel_size=1",
            "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.sequence_parallel=false",
            "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        ]
    )
    assert locked["actor_rollout_ref.actor.megatron.tensor_model_parallel_size"] == "1"

    def mutate(payload):
        template = payload["launch"]["command_template"]
        index = template.index("actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1")
        template[index] = "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=8"

    mutated_native, mutated_rl = _mutated_profile_files(tmp_path, role="native", mutate=mutate)
    with pytest.raises(PairedConfigError, match="Ascend single-device"):
        build_dry_run_record(mutated_native, mutated_rl)
    monkeypatch.setattr(paired, "_npu_available", lambda: True)
    with pytest.raises(PairedConfigError, match="Ascend single-device"):
        execute_paired_launches(
            mutated_native,
            mutated_rl,
            paths=_effective_paths(tmp_path),
            runner=lambda *args, **kwargs: None,
        )


def test_composed_paired_configs_pin_verl_v060_runtime_required_fields():
    native, rl_kernel = _profiles()
    micro_keys = (
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
        "critic.ppo_micro_batch_size_per_gpu",
    )
    for profile in (native, rl_kernel):
        overrides = _command_overrides(profile)
        assert set(paired.LOCKED_HYDRA_PROFILE_OVERRIDE_KEYS) <= set(overrides)
        assert overrides["actor_rollout_ref.rollout.name"] == "vllm"
        assert overrides["trainer.device"] == profile["hardware"]["device_type"] == "npu"
        assert (
            overrides["trainer.n_gpus_per_node"]
            == str(profile["hardware"]["device_count"])
            == "1"
        )
        assert overrides["trainer.nnodes"] == str(profile["hardware"]["node_count"]) == "1"
        expected_micro = str(profile["batching"]["train_micro_batch_size"])
        assert expected_micro == "1"
        for key in micro_keys:
            value = overrides[key]
            assert value.isdigit()
            assert int(value) == int(expected_micro) > 0
        expected_mini = str(profile["batching"]["train_global_batch_size"])
        assert expected_mini == "8"
        assert overrides["actor_rollout_ref.actor.ppo_mini_batch_size"] == expected_mini
        assert overrides["critic.ppo_mini_batch_size"] == expected_mini
        for legacy in (
            "actor_rollout_ref.actor.ppo_micro_batch_size",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size",
            "actor_rollout_ref.ref.log_prob_micro_batch_size",
            "critic.ppo_micro_batch_size",
        ):
            assert legacy not in overrides


def test_locked_verl_v060_rollout_device_and_micro_batch_overrides_rejected():
    native, rl_kernel = _profiles()
    forbidden_values = {
        "actor_rollout_ref.rollout.name": "hf",
        "trainer.device": "cuda",
        "trainer.nnodes": "2",
        "trainer.n_gpus_per_node": "8",
        "actor_rollout_ref.actor.ppo_mini_batch_size": "256",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": "0",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": "0",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": "0",
        "critic.ppo_mini_batch_size": "256",
        "critic.ppo_micro_batch_size_per_gpu": "0",
    }
    assert set(forbidden_values) == set(paired.LOCKED_HYDRA_PROFILE_OVERRIDE_KEYS)
    for profile, role in ((native, "native"), (rl_kernel, "rl_kernel")):
        locked_overrides = paired._locked_profile_overrides(profile)
        locked_tokens = [
            f"{key}={value}" for key, value in locked_overrides.items()
        ]
        assert (
            validate_locked_topology_overrides(locked_tokens, profile=profile)
            == locked_overrides
        )
        for key, forbidden in forbidden_values.items():
            mutated = copy.deepcopy(profile)
            template = mutated["launch"]["command_template"]
            current = next(token for token in template if token.startswith(key + "="))
            template[template.index(current)] = f"{key}={forbidden}"
            with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
                validate_profile(mutated, expected_role=role)
            with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
                build_launch_command(mutated)
            with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
                resolve_entrypoints(mutated)
            bad_tokens = [
                f"{key}={forbidden}" if token.startswith(key + "=") else token
                for token in locked_tokens
            ]
            with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
                validate_locked_topology_overrides(bad_tokens, profile=profile)

            missing = copy.deepcopy(profile)
            missing["launch"]["command_template"] = [
                token
                for token in missing["launch"]["command_template"]
                if not token.startswith(key + "=")
            ]
            with pytest.raises(
                PairedConfigError,
                match="must pin the locked verl 0.6.0 override",
            ):
                validate_profile(missing, expected_role=role)
            with pytest.raises(
                PairedConfigError,
                match="must pin the locked verl 0.6.0 override",
            ):
                build_launch_command(missing)

    duplicate = copy.deepcopy(native)
    duplicate["launch"]["command_template"].append("actor_rollout_ref.rollout.name=vllm")
    with pytest.raises(PairedConfigError, match="duplicate Hydra override"):
        validate_profile(duplicate, expected_role="native")

    appended_override = copy.deepcopy(native)
    appended_override["launch"]["command_template"].append(
        "actor_rollout_ref.rollout.name=hf"
    )
    with pytest.raises(PairedConfigError, match="duplicate Hydra override|locked verl"):
        validate_profile(appended_override, expected_role="native")


def test_locked_profile_override_values_must_match_declared_profile_settings():
    native, rl_kernel = _profiles()
    for profile, role in ((native, "native"), (rl_kernel, "rl_kernel")):
        changed_micro = copy.deepcopy(profile)
        changed_micro["batching"]["train_micro_batch_size"] = 2
        with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
            validate_profile(changed_micro, expected_role=role)

        changed_mini = copy.deepcopy(profile)
        changed_mini["batching"]["samples_per_prompt"] = 16
        changed_mini["batching"]["train_global_batch_size"] = 16
        with pytest.raises(PairedConfigError, match="locked verl 0.6.0 override"):
            validate_profile(changed_mini, expected_role=role)


def test_save_freq_is_explicit_validated_and_honored_for_both_paths(tmp_path: Path):
    native, rl_kernel = _profiles()
    assert native["batching"]["save_freq"] == rl_kernel["batching"]["save_freq"] == 1
    assert "trainer.save_freq=1" in build_launch_command(native)
    assert "trainer.save_freq=1" in build_launch_command(rl_kernel)
    assert "trainer.save_freq=3" in build_launch_command(native, save_freq=3)
    assert "trainer.save_freq=3" in build_launch_command(rl_kernel, save_freq=3)

    native_path, rl_kernel_path = _paths()
    record = build_dry_run_record(native_path, rl_kernel_path, save_freq=5)
    assert record["pinned"]["batching"]["save_freq"] == 5
    for role in ("native", "rl_kernel"):
        assert record["launch"][role]["save_freq"] == 5
        assert "trainer.save_freq=5" in record["launch"][role]["command"]

    invalid = copy.deepcopy(native)
    invalid["batching"]["save_freq"] = 0
    with pytest.raises(PairedConfigError, match="save_freq"):
        validate_profile(invalid, expected_role="native")
    with pytest.raises(PairedConfigError, match="save_freq"):
        build_launch_command(native, save_freq=0)

    missing_token = copy.deepcopy(native)
    missing_token["launch"]["command_template"] = [
        token
        for token in missing_token["launch"]["command_template"]
        if not token.startswith("trainer.save_freq=")
    ]
    with pytest.raises(PairedConfigError, match="save_freq"):
        validate_profile(missing_token, expected_role="native")

    literal_token = copy.deepcopy(native)
    template = literal_token["launch"]["command_template"]
    template[template.index("trainer.save_freq={save_freq}")] = "trainer.save_freq=7"
    with pytest.raises(PairedConfigError, match="save_freq"):
        validate_profile(literal_token, expected_role="native")

    script = REPO_ROOT / "scripts/check_ascend_qwen3_8b_paired_config.py"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    override_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "dry-run",
            "--config-dir",
            str(DEFAULT_CONFIG_DIR),
            "--save-freq",
            "3",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert override_run.returncode == 0, override_run.stderr
    override_record = json.loads(override_run.stdout)
    for role in ("native", "rl_kernel"):
        assert override_record["launch"][role]["save_freq"] == 3
        assert "trainer.save_freq=3" in override_record["launch"][role]["command"]

    invalid_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "validate",
            "--config-dir",
            str(DEFAULT_CONFIG_DIR),
            "--save-freq",
            "0",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid_run.returncode == 2
    assert "save_freq" in invalid_run.stderr


def test_overrides_are_merged_before_effective_workspace_validation(
    tmp_path: Path, monkeypatch
):
    native_path, rl_kernel_path = _paths()
    paths = _effective_paths(tmp_path)

    record = build_dry_run_record(
        native_path,
        rl_kernel_path,
        paths=paths,
        require_paths=True,
    )
    assert record["status"] == "dry_run"
    assert record["paths"]["workspace"] == paths["workspace"]
    for role in ("native", "rl_kernel"):
        command = record["launch"][role]["command"]
        assert command[0] == paths["python"]
        assert any(paths["model_root"] in token for token in command)
        assert any(paths["prompt_data"] in token for token in command)

    calls: list[dict] = []
    original_validate = paired.validate_profile

    def spy(profile, **kwargs):
        calls.append(
            {
                "workspace": profile["paths"]["workspace"],
                "require_paths": kwargs.get("require_paths", False),
            }
        )
        return original_validate(profile, **kwargs)

    monkeypatch.setattr(paired, "validate_profile", spy)
    build_dry_run_record(native_path, rl_kernel_path, paths=paths, require_paths=True)
    assert calls
    assert all(call["workspace"] == paths["workspace"] for call in calls)
    assert any(call["require_paths"] for call in calls)

    empty_workspace = {**paths, "workspace": None}
    with pytest.raises(PairedConfigError, match="paths.workspace is not set"):
        build_dry_run_record(
            native_path,
            rl_kernel_path,
            paths=empty_workspace,
            require_paths=True,
        )
    with pytest.raises(PairedConfigError, match="paths.workspace is not set"):
        build_dry_run_record(native_path, rl_kernel_path, paths={}, require_paths=True)
    file_workspace = {**paths, "workspace": paths["prompt_data"]}
    with pytest.raises(PairedConfigError, match="paths.workspace must be a directory"):
        build_dry_run_record(
            native_path,
            rl_kernel_path,
            paths=file_workspace,
            require_paths=True,
        )
    with pytest.raises(PairedConfigError, match="unsupported keys"):
        build_dry_run_record(
            native_path,
            rl_kernel_path,
            paths={**paths, "not_a_path": str(tmp_path)},
        )

    native, _ = _profiles()
    command = build_launch_command(
        native,
        paths={
            "model_root": paths["model_root"],
            "prompt_data": paths["prompt_data"],
            "python": paths["python"],
        },
    )
    assert command[0] == paths["python"]
    assert any(paths["model_root"] in token for token in command)


def test_entrypoint_hook_resolution_validates_plugin_and_fails_closed(monkeypatch):
    _, rl_kernel = _profiles()
    resolved = resolve_entrypoints(rl_kernel)
    assert resolved["launch_target"] == paired.LAUNCHER_MODULE
    assert resolved["launcher"]["available"] is True
    assert resolved["launcher"]["callable"] is True
    assert resolved["plugin_entry_point"]["verified"] is True
    assert resolved["plugin_entry_point"]["source"] in {
        "pyproject.toml",
        "installed-metadata",
    }
    assert resolved["training"]["selected"]["reference"] == paired.TRAINING_RL_KERNEL_ENTRYPOINT
    assert resolved["rollout"]["selected"]["reference"] == paired.ROLLOUT_RL_KERNEL_ENTRYPOINT

    original_resolve = paired._resolve_reference

    def missing_training_hook(reference):
        if reference == paired.TRAINING_RL_KERNEL_ENTRYPOINT:
            return {
                "reference": reference,
                "module": "missing",
                "attribute": "hook",
                "kind": "attribute",
                "available": False,
                "callable": False,
                "reason": "training hook module is missing",
            }
        return original_resolve(reference)

    monkeypatch.setattr(paired, "_resolve_reference", missing_training_hook)
    with pytest.raises(PairedConfigError, match="training entry point is unavailable"):
        resolve_entrypoints(rl_kernel)
    monkeypatch.setattr(paired, "_resolve_reference", original_resolve)

    def missing_plugin(reference):
        if reference == paired.ROLLOUT_RL_KERNEL_ENTRYPOINT:
            return {
                "reference": reference,
                "module": "missing",
                "attribute": "plugin",
                "kind": "attribute",
                "available": False,
                "callable": False,
                "reason": "rollout plugin module is missing",
            }
        return original_resolve(reference)

    monkeypatch.setattr(paired, "_resolve_reference", missing_plugin)
    with pytest.raises(PairedConfigError, match="rollout plugin entry point is unavailable"):
        resolve_entrypoints(rl_kernel)
    monkeypatch.setattr(paired, "_resolve_reference", original_resolve)

    original_launcher = paired._resolve_launcher

    def missing_launcher(reference):
        return {
            "module": reference,
            "entry": f"{reference}.main",
            "available": False,
            "callable": False,
            "reason": "launcher missing",
        }

    monkeypatch.setattr(paired, "_resolve_launcher", missing_launcher)
    with pytest.raises(
        PairedConfigError, match="launcher wrapping the Megatron training init hook"
    ):
        resolve_entrypoints(rl_kernel)
    monkeypatch.setattr(paired, "_resolve_launcher", original_launcher)

    try:
        importlib.metadata.distribution("RL-Kernel")
    except importlib.metadata.PackageNotFoundError:
        with pytest.raises(PairedConfigError, match="not installed"):
            paired.validate_plugin_entry_point(require_installed=True)


def test_verl_launcher_calls_training_hook_before_real_main_ppo(monkeypatch):
    events: list[tuple] = []
    monkeypatch.setattr(sys, "argv", ["launcher"])
    monkeypatch.setenv(verl_launch.WORKER_HOOK_ENV, "previous.worker.module")
    monkeypatch.setattr(
        verl_launch,
        "validate_required_external_modules",
        lambda: None,
    )

    def fake_resolve(reference):
        assert reference == verl_launch.TRAINING_HOOK_ENTRYPOINT
        return lambda: events.append(("hook",))

    def fake_run_module(name, *, run_name=None, alter_sys=False):
        events.append(("run_module", name, run_name, alter_sys))
        return {"ok": True}

    original_resolve = verl_launch.resolve_entrypoint
    monkeypatch.setattr(verl_launch, "resolve_entrypoint", fake_resolve)
    monkeypatch.setattr(verl_launch.runpy, "run_module", fake_run_module)
    assert verl_launch.main(argv=["data.train_files=/tmp/train.jsonl"]) == 0
    assert events == [
        ("hook",),
        ("run_module", verl_launch.ORCHESTRATOR_ENTRYPOINT, "__main__", True),
    ]
    assert sys.argv == ["launcher", "data.train_files=/tmp/train.jsonl"]
    assert os.environ[verl_launch.WORKER_HOOK_ENV] == (
        f"previous.worker.module,{verl_launch.WORKER_HOOK_MODULE}"
    )

    monkeypatch.setattr(verl_launch, "resolve_entrypoint", original_resolve)
    with pytest.raises(verl_launch.VerlLaunchError):
        verl_launch.resolve_entrypoint("rl_engine.integrations.no_such_module:fn")
    with pytest.raises(verl_launch.VerlLaunchError):
        verl_launch.resolve_entrypoint(
            "rl_engine.integrations.orchestrators.verl.launch:NOT_A_SYMBOL"
        )


def test_execute_paired_launches_reaches_runner_and_records_result(
    tmp_path: Path, monkeypatch
):
    _write_fake_runtime(tmp_path / "fakepkgs")
    monkeypatch.syspath_prepend(str(tmp_path / "fakepkgs"))
    monkeypatch.setattr(paired, "_npu_available", lambda: True)
    monkeypatch.setattr(
        paired,
        "validate_plugin_entry_point",
        lambda *, require_installed=False: {
            "verified": True,
            "source": "test",
            "require_installed": require_installed,
        },
    )
    paths = _effective_paths(tmp_path)
    calls: list[dict] = []

    def fake_runner(command, *, cwd, env, timeout):
        calls.append(
            {
                "command": list(command),
                "cwd": cwd,
                "env": dict(env),
                "timeout": timeout,
            }
        )
        return SimpleNamespace(
            returncode=0,
            stdout=f"ran {len(calls)}",
            stderr="",
        )

    native_path, rl_kernel_path = _paths()
    modules_before = set(sys.modules)
    try:
        record = execute_paired_launches(
            native_path,
            rl_kernel_path,
            paths=paths,
            runner=fake_runner,
            timeout=5.0,
        )
    finally:
        _pop_fake_modules(modules_before, tmp_path / "fakepkgs")
    assert record["status"] == "executed"
    assert record["mode"] == "execute"
    assert record["hardware_executed"] is False
    assert record["execution"]["runner"] == "injected"
    assert len(calls) == 2
    execution = record["execution"]["commands"]
    assert [item["profile"] for item in execution] == ["native", "rl_kernel"]
    assert all(item["returncode"] == 0 for item in execution)
    assert execution[0]["stdout"] == "ran 1"
    assert execution[1]["stdout"] == "ran 2"
    assert execution[0]["command"][:3] == [
        paths["python"],
        "-m",
        paired.ORCHESTRATOR_ENTRYPOINT,
    ]
    assert execution[1]["command"][:3] == [
        paths["python"],
        "-m",
        paired.LAUNCHER_MODULE,
    ]
    for item in execution:
        assert "--custom-megatron-init-path" not in item["command"]
        assert "trainer.save_freq=1" in item["command"]
        assert item["cwd"] == str(Path(paths["workspace"]).resolve())
        assert item["declared_env"]["RL_KERNEL_CUDA_ONLY"] == "0"
    assert calls[0]["env"]["RL_KERNEL_VLLM_INTEGRATION"] == "0"
    assert calls[1]["env"]["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert str(Path(paths["workspace"]).resolve()) in calls[0]["env"]["PYTHONPATH"]


def test_execute_paired_launches_fails_closed_and_dry_run_has_no_side_effects(
    tmp_path: Path, monkeypatch
):
    _write_fake_runtime(tmp_path / "fakepkgs")
    monkeypatch.syspath_prepend(str(tmp_path / "fakepkgs"))
    paths = _effective_paths(tmp_path)
    native_path, rl_kernel_path = _paths()

    def fail_subprocess(*args, **kwargs):
        raise AssertionError("dry-run must not invoke subprocesses")

    original_run = paired.subprocess.run
    monkeypatch.setattr(paired.subprocess, "run", fail_subprocess)
    dry_record = build_dry_run_record(
        native_path,
        rl_kernel_path,
        paths=paths,
        require_paths=True,
    )
    assert dry_record["status"] == "dry_run"
    assert dry_record["hardware_executed"] is False
    monkeypatch.setattr(paired.subprocess, "run", original_run)

    monkeypatch.setattr(paired, "_npu_available", lambda: True)
    monkeypatch.setattr(
        paired,
        "validate_plugin_entry_point",
        lambda *, require_installed=False: {"verified": True, "source": "test"},
    )

    def failing_runner(command, *, cwd, env, timeout):
        return SimpleNamespace(returncode=3, stdout="partial", stderr="boom")

    modules_before = set(sys.modules)
    try:
        with pytest.raises(PairedExecutionError, match="failed") as excinfo:
            execute_paired_launches(
                native_path,
                rl_kernel_path,
                paths=paths,
                runner=failing_runner,
                timeout=5.0,
            )
    finally:
        _pop_fake_modules(modules_before, tmp_path / "fakepkgs")
    failed_record = excinfo.value.record
    assert failed_record["status"] == "failed"
    assert failed_record["hardware_executed"] is False
    assert len(failed_record["execution"]["commands"]) == 1
    assert failed_record["execution"]["commands"][0]["returncode"] == 3


def test_execute_paired_launches_fails_closed_when_entrypoint_is_unavailable(
    tmp_path: Path, monkeypatch
):
    paths = _effective_paths(tmp_path)
    native_path, rl_kernel_path = _paths()
    original_find_spec = paired.importlib.util.find_spec

    def missing_external_entrypoints(name: str, package: str | None = None):
        if name.split(".", 1)[0] in {"verl", "megatron", "vllm_ascend"}:
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(paired.importlib.util, "find_spec", missing_external_entrypoints)
    monkeypatch.setattr(paired, "_npu_available", lambda: True)
    monkeypatch.setattr(
        paired,
        "validate_plugin_entry_point",
        lambda *, require_installed=False: {"verified": True, "source": "test"},
    )
    runner_calls: list[list[str]] = []

    def runner(command, *, cwd, env, timeout):
        runner_calls.append(list(command))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(PairedConfigError, match="orchestrator entry point"):
        execute_paired_launches(
            native_path,
            rl_kernel_path,
            paths=paths,
            runner=runner,
            timeout=5.0,
        )
    assert runner_calls == []


def _locked_topology_tokens() -> list[str]:
    return [
        f"{key}={value}"
        for key, value in paired.LOCKED_HYDRA_TOPOLOGY_OVERRIDES.items()
    ]


@pytest.mark.parametrize(
    "override",
    [
        (
            "actor_rollout_ref.actor.megatron="
            "{{tensor_model_parallel_size:8,context_parallel_size:2}}"
        ),
        "~actor_rollout_ref.actor.megatron.context_parallel_size",
        "~actor_rollout_ref.actor.megatron",
        "+actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
        "++actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
        "?actor_rollout_ref.actor.megatron.context_parallel_size=1",
        "actor_rollout_ref.rollout={tensor_model_parallel_size:8}",
        "actor_rollout_ref.rollout={tensor_model_parallel_size:1}",
        "actor_rollout_ref.rollout.seed=[1,2]",
        'actor_rollout_ref.rollout.temperature="1"',
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size={1}",
        "actor_rollout_ref.actor.megatron.extra.nested=1",
        "actor_rollout_ref.rollout.nested.override=1",
    ],
)
def test_hydra_nested_delete_forced_overrides_rejected_for_both_profiles_and_builders(
    override: str, tmp_path: Path, monkeypatch
):
    native, rl_kernel = _profiles()
    for profile, role in ((native, "native"), (rl_kernel, "rl_kernel")):
        mutated = copy.deepcopy(profile)
        mutated["launch"]["command_template"].append(override)
        with pytest.raises(PairedConfigError):
            validate_profile(mutated, expected_role=role)
        with pytest.raises(PairedConfigError):
            build_launch_command(mutated)
        with pytest.raises(PairedConfigError):
            resolve_entrypoints(mutated)

    def mutate(payload):
        payload["launch"]["command_template"].append(override)

    runner_calls: list[list[str]] = []

    def runner(command, *, cwd, env, timeout):
        runner_calls.append(list(command))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    for role in ("native", "rl_kernel"):
        runner_calls.clear()
        mutated_native, mutated_rl = _mutated_profile_files(tmp_path, role=role, mutate=mutate)
        with pytest.raises(PairedConfigError):
            build_dry_run_record(mutated_native, mutated_rl)
        monkeypatch.setattr(paired, "_npu_available", lambda: True)
        with pytest.raises(PairedConfigError):
            execute_paired_launches(
                mutated_native,
                mutated_rl,
                paths=_effective_paths(tmp_path / f"execute-{role}"),
                runner=runner,
                timeout=5.0,
            )
        assert runner_calls == []


def test_locked_topology_override_validator_rejects_all_structured_variants():
    locked = _locked_topology_tokens()
    valid = validate_locked_topology_overrides(locked)
    assert valid == dict(paired.LOCKED_HYDRA_TOPOLOGY_OVERRIDES)
    for override in (
        (
            "actor_rollout_ref.actor.megatron="
            "{{tensor_model_parallel_size:8,context_parallel_size:2}}"
        ),
        "~actor_rollout_ref.actor.megatron.context_parallel_size",
        "+actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
        "++actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout={tensor_model_parallel_size:8}",
        "actor_rollout_ref.rollout.seed=[1,2]",
        "actor_rollout_ref.rollout.temperature=\"1\"",
    ):
        with pytest.raises(PairedConfigError):
            validate_locked_topology_overrides(locked + [override])


def test_rendered_command_revalidates_values_after_path_overrides():
    native, _ = _profiles()
    with pytest.raises(PairedConfigError):
        build_launch_command(
            native,
            paths={"model_root": "{tensor_model_parallel_size:8}", "python": "python3"},
        )
    with pytest.raises(PairedConfigError):
        build_launch_command(
            native,
            paths={"model_root": "/tmp/model space", "python": "python3"},
        )
    command = build_launch_command(native, python="python3")
    assert command[3:] == [
        token.format_map(paired._placeholder_values(native, python="python3"))
        for token in native["launch"]["command_template"][3:]
    ]


def _write_worker_fake_packages(root: Path) -> None:
    (root / "verl").mkdir(parents=True)
    (root / "verl/__init__.py").write_text(
        "import importlib\n"
        "import os\n"
        "\n"
        "_modules = os.getenv('VERL_USE_EXTERNAL_MODULES', '')\n"
        "for _name in _modules.split(','):\n"
        "    if _name.strip():\n"
        "        importlib.import_module(_name.strip())\n",
        encoding="utf-8",
    )
    (root / "megatron/core/dist_checkpointing/strategies").mkdir(parents=True)
    for path in (
        "megatron/__init__.py",
        "megatron/core/__init__.py",
        "megatron/core/dist_checkpointing/__init__.py",
        "megatron/core/dist_checkpointing/strategies/__init__.py",
    ):
        (root / path).write_text("", encoding="utf-8")
    (root / "megatron/core/dist_checkpointing/strategies/torch.py").write_text(
        "def _replace_sharded_keys_with_state_dict_keys(state_dict, flat_mapping, "
        "rename_mapping):\n"
        "    return state_dict\n",
        encoding="utf-8",
    )


def test_verl_worker_subprocess_executes_training_hook_from_profile_env(tmp_path: Path):
    packages = tmp_path / "worker_packages"
    _write_worker_fake_packages(packages)
    _, rl_kernel = _profiles()
    declared_env = dict(rl_kernel["launch"]["env"])
    assert declared_env[verl_launch.WORKER_HOOK_ENV] == verl_launch.WORKER_HOOK_MODULE
    # Keep the fake Megatron minimal for the P/P hook path; the worker mechanics
    # under test are the inherited env delivery and hook import side effect.
    for key in ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE"):
        declared_env[key] = "P/P"
    marker = tmp_path / "worker-hook.json"
    child_code = (
        "import json, os\n"
        "import verl\n"
        "from rl_engine.integrations.common.state import get_active_integration\n"
        "integration = get_active_integration('megatron')\n"
        "payload = {\n"
        "    'pid': os.getpid(),\n"
        "    'hook_env': os.environ.get('VERL_USE_EXTERNAL_MODULES'),\n"
        "    'hook_loaded': integration is not None,\n"
        "    'plan': (\n"
        "        {name: case.case_id for name, case in integration.plan.cases.items()}\n"
        "        if integration is not None else None\n"
        "    ),\n"
        "}\n"
        "with open(os.environ['WORKER_HOOK_MARKER'], 'w', encoding='utf-8') as handle:\n"
        "    json.dump(payload, handle)\n"
    )
    env = {**os.environ}
    env.update({str(key): str(value) for key, value in declared_env.items()})
    env["WORKER_HOOK_MARKER"] = str(marker)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(packages), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["pid"] != os.getpid()
    assert payload["hook_env"] == verl_launch.WORKER_HOOK_MODULE
    assert payload["hook_loaded"] is True
    assert payload["plan"] == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}


def test_resolve_entrypoints_validates_worker_hook_module_without_import_side_effects(
    monkeypatch,
):
    _, rl_kernel = _profiles()
    resolved = resolve_entrypoints(rl_kernel)
    assert resolved["training"]["worker_hook_module"]["reference"] == (
        verl_launch.WORKER_HOOK_MODULE
    )
    assert resolved["training"]["worker_hook_module"]["available"] is True
    assert resolved["hooks_present"]["training_worker_hook_module"] is True

    original_resolve = paired._resolve_module_reference

    def missing_worker_hook(reference):
        if reference == verl_launch.WORKER_HOOK_MODULE:
            return {
                "reference": reference,
                "module": reference,
                "available": False,
                "callable": False,
                "reason": "worker hook module is missing",
            }
        return original_resolve(reference)

    monkeypatch.setattr(paired, "_resolve_module_reference", missing_worker_hook)
    with pytest.raises(PairedConfigError, match="worker hook module is unavailable"):
        resolve_entrypoints(rl_kernel)


def test_verl_launch_fails_closed_without_external_dependencies(monkeypatch):
    original_find_spec = verl_launch.importlib.util.find_spec

    def missing_external(name, package=None):
        if name in set(verl_launch.REQUIRED_EXTERNAL_MODULES):
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(verl_launch.importlib.util, "find_spec", missing_external)
    with pytest.raises(
        verl_launch.VerlLaunchError,
        match="missing modules: verl, hydra, megatron, vllm",
    ):
        verl_launch.validate_required_external_modules()

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run(
        [sys.executable, "-m", paired.LAUNCHER_MODULE, "data.train_files=/tmp/train.jsonl"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "verl/Megatron/Hydra/vLLM" in result.stderr
    assert "missing modules" in result.stderr


@pytest.mark.parametrize("missing_module", ["hydra", "vllm"])
def test_execute_paired_launches_fails_closed_when_external_dependency_missing(
    tmp_path: Path, monkeypatch, missing_module: str
):
    _write_fake_runtime(tmp_path / "fakepkgs", missing=(missing_module,))
    monkeypatch.syspath_prepend(str(tmp_path / "fakepkgs"))
    original_find_spec = verl_launch.importlib.util.find_spec

    def missing_external(name, package=None):
        if name == missing_module:
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(verl_launch.importlib.util, "find_spec", missing_external)
    monkeypatch.setattr(paired, "_npu_available", lambda: True)
    monkeypatch.setattr(
        paired,
        "validate_plugin_entry_point",
        lambda *, require_installed=False: {"verified": True, "source": "test"},
    )
    paths = _effective_paths(tmp_path)
    native_path, rl_kernel_path = _paths()
    runner_calls: list[list[str]] = []

    def runner(command, *, cwd, env, timeout):
        runner_calls.append(list(command))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    modules_before = set(sys.modules)
    try:
        with pytest.raises(PairedConfigError, match=f"missing modules: .*{missing_module}"):
            execute_paired_launches(
                native_path,
                rl_kernel_path,
                paths=paths,
                runner=runner,
                timeout=5.0,
            )
    finally:
        _pop_fake_modules(modules_before, tmp_path / "fakepkgs")
    assert runner_calls == []


def test_dry_run_does_not_require_external_launch_packages(monkeypatch):
    def reject_external_validation(*args, **kwargs):
        raise AssertionError("dry-run must not validate external launch dependencies")

    monkeypatch.setattr(
        verl_launch,
        "validate_required_external_modules",
        reject_external_validation,
    )
    native_path, rl_kernel_path = _paths()
    record = build_dry_run_record(native_path, rl_kernel_path)
    assert record["status"] == "dry_run"
    assert record["launch"]["rl_kernel"]["env"][verl_launch.WORKER_HOOK_ENV] == (
        verl_launch.WORKER_HOOK_MODULE
    )


def _local_verl_v060_config_dir() -> Path | None:
    roots: list[Path] = []
    for variable in ("VERL_V060_ROOT", "VERL_ROOT"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value))
    roots.append(Path("/private/tmp/verl-v060"))
    try:
        spec = importlib.util.find_spec("verl")
    except Exception:
        spec = None
    if spec is not None:
        for location in spec.submodule_search_locations or ():
            roots.append(Path(location).parent)
    for root in roots:
        config_dir = root / "verl/trainer/config"
        if (config_dir / "ppo_megatron_trainer.yaml").is_file():
            return config_dir
    return None


@contextlib.contextmanager
def _real_verl_v060_validate_config(config_dir: Path):
    verl_package_dir = config_dir.parents[1]
    validate_config_path = verl_package_dir / "utils/config.py"
    if not validate_config_path.is_file():
        pytest.skip("local verl 0.6.0 utils/config.py is not available")
    saved_verl_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "verl" or name.startswith("verl.")
    }
    try:
        for name in saved_verl_modules:
            sys.modules.pop(name, None)

        def package(name: str, path: Path) -> types.ModuleType:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            sys.modules[name] = module
            return module

        verl_package = package("verl", verl_package_dir)
        verl_package.__version__ = "0.6.0"
        package("verl.utils", verl_package_dir / "utils")
        profiler_package = package(
            "verl.utils.profiler", verl_package_dir / "utils/profiler"
        )
        profiler_config = importlib.import_module("verl.utils.profiler.config")
        profiler_package.ProfilerConfig = profiler_config.ProfilerConfig
        # The model config module requires the optional transformers stack, but
        # validate_config never instantiates HFModelConfig.
        model_stub = types.ModuleType("verl.workers.config.model")
        model_stub.HFModelConfig = type("HFModelConfig", (), {})
        model_stub.__all__ = ["HFModelConfig"]
        sys.modules["verl.workers.config.model"] = model_stub
        validate_module = importlib.import_module("verl.utils.config")
        importlib.import_module("verl.workers.config")
        yield validate_module.validate_config
    finally:
        for name in [
            name
            for name in sys.modules
            if name == "verl" or name.startswith("verl.")
        ]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_verl_modules)


def test_verl_v060_megatron_schema_fixture_and_locked_model_metadata_always_run():
    native_path, rl_kernel_path = _paths()
    native = load_profile(native_path)
    rl_kernel = load_profile(rl_kernel_path)
    validate_paired_profiles(native, rl_kernel)

    rejected_keys = {
        "actor_rollout_ref.model.revision",
        "actor_rollout_ref.model.tokenizer_path",
        "actor_rollout_ref.rollout.seed",
    }
    for profile in (native, rl_kernel):
        command = build_launch_command(profile, python="python3")
        tokens = command[3:]
        assert tokens.count(paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN) == 1
        assert "--config-name=ppo_megatron_trainer" in tokens
        override_tokens = [
            token for token in tokens if token != paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN
        ]
        override_keys = {token.split("=", 1)[0] for token in override_tokens}
        assert override_keys <= VERL_V060_PPO_MEGATRON_OVERRIDE_SCHEMA
        assert override_keys.isdisjoint(rejected_keys)
        assert {
            "actor_rollout_ref.actor.megatron.tensor_model_parallel_size",
            "actor_rollout_ref.actor.megatron.context_parallel_size",
            "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size",
            "actor_rollout_ref.actor.megatron.sequence_parallel",
            "actor_rollout_ref.rollout.tensor_model_parallel_size",
            "data.tokenizer",
            "trainer.save_freq",
        } <= override_keys
        assert set(paired.LOCKED_HYDRA_PROFILE_OVERRIDE_KEYS) <= override_keys
        overrides_by_key = {
            token.split("=", 1)[0]: token.split("=", 1)[1]
            for token in override_tokens
        }
        assert overrides_by_key["actor_rollout_ref.rollout.name"] == "vllm"
        assert overrides_by_key["trainer.device"] == profile["hardware"]["device_type"]
        assert overrides_by_key["trainer.n_gpus_per_node"] == str(
            profile["hardware"]["device_count"]
        )
        assert overrides_by_key["trainer.nnodes"] == str(profile["hardware"]["node_count"])
        for key in (
            "actor_rollout_ref.actor.ppo_mini_batch_size",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
            "critic.ppo_mini_batch_size",
            "critic.ppo_micro_batch_size_per_gpu",
        ):
            assert int(overrides_by_key[key]) > 0

    record = build_dry_run_record(native_path, rl_kernel_path)
    pinned_model = record["pinned"]["model"]
    assert pinned_model["revision"] == paired.PINNED_MODEL_REVISION
    assert pinned_model["tokenizer_revision"] == paired.PINNED_TOKENIZER_REVISION
    assert pinned_model["fingerprint"] == dict(paired._official_model_fingerprint())
    for role in ("native", "rl_kernel"):
        command = record["launch"][role]["command"]
        assert "--config-name=ppo_megatron_trainer" in command
        assert not any(
            token.startswith(key + "=")
            for token in command
            for key in rejected_keys
        )

    drifted = copy.deepcopy(native)
    drifted["model"]["revision"] = "0" * 40
    with pytest.raises(PairedConfigError, match="model.revision"):
        validate_profile(drifted, expected_role="native")
    drifted_tokenizer = copy.deepcopy(native)
    drifted_tokenizer["model"]["tokenizer_revision"] = "0" * 40
    with pytest.raises(PairedConfigError, match="model.tokenizer_revision"):
        validate_profile(drifted_tokenizer, expected_role="native")

    for rejected in rejected_keys:
        mutated = copy.deepcopy(native)
        mutated["launch"]["command_template"].append(f"{rejected}=1")
        with pytest.raises(PairedConfigError, match="rejected override|non-whitelisted"):
            validate_profile(mutated, expected_role="native")
        with pytest.raises(PairedConfigError, match="rejected override|non-whitelisted"):
            build_launch_command(mutated, python="python3")

    missing_config_name = copy.deepcopy(native)
    missing_config_name["launch"]["command_template"] = [
        token
        for token in missing_config_name["launch"]["command_template"]
        if token != paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN
    ]
    with pytest.raises(PairedConfigError, match="Megatron config"):
        validate_profile(missing_config_name, expected_role="native")

    wrong_config_name = copy.deepcopy(native)
    template = wrong_config_name["launch"]["command_template"]
    template[template.index(paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN)] = (
        "--config-name=ppo_trainer"
    )
    with pytest.raises(PairedConfigError, match="Megatron config"):
        validate_profile(wrong_config_name, expected_role="native")


def test_real_hydra_1_3_2_composes_both_built_commands_against_verl_v060():
    hydra = pytest.importorskip("hydra")
    omegaconf = pytest.importorskip("omegaconf")
    if getattr(hydra, "__version__", None) != "1.3.2":
        pytest.skip(f"Hydra 1.3.2 required, found {getattr(hydra, '__version__', None)!r}")
    config_dir = _local_verl_v060_config_dir()
    if config_dir is None:
        pytest.skip("local verl 0.6.0 config fixture is not available")
    from hydra import compose, initialize_config_dir

    validate_config_path = (config_dir.parents[1] / "utils/config.py").resolve()
    native_path, rl_kernel_path = _paths()
    with _real_verl_v060_validate_config(config_dir) as validate_config:
        assert Path(validate_config.__code__.co_filename).resolve() == validate_config_path
        native_overrides: list[str] | None = None
        for path in (native_path, rl_kernel_path):
            profile = load_profile(path)
            command = build_launch_command(profile, python="python3")
            tokens = command[3:]
            config_name_tokens = [
                token for token in tokens if token.startswith("--config-name=")
            ]
            assert config_name_tokens == ["--config-name=ppo_megatron_trainer"]
            config_name = config_name_tokens[0].split("=", 1)[1]
            overrides = [
                token
                for token in tokens
                if token != paired.LOCKED_HYDRA_CONFIG_NAME_TOKEN
            ]
            if native_overrides is None:
                native_overrides = overrides
            with initialize_config_dir(config_dir=str(config_dir), version_base=None):
                cfg = compose(config_name=config_name, overrides=overrides)
            assert cfg.actor_rollout_ref.model.path == "/model_root"
            assert cfg.data.tokenizer == "/model_root"
            assert cfg.actor_rollout_ref.actor.megatron.seed == 20260812
            assert cfg.actor_rollout_ref.actor.megatron.tensor_model_parallel_size == 1
            assert cfg.actor_rollout_ref.actor.megatron.context_parallel_size == 1
            assert cfg.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size == 1
            assert cfg.actor_rollout_ref.actor.megatron.sequence_parallel is False
            assert cfg.actor_rollout_ref.rollout.name == "vllm"
            assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
            assert cfg.trainer.device == "npu"
            assert cfg.trainer.n_gpus_per_node == profile["hardware"]["device_count"] == 1
            assert cfg.trainer.nnodes == profile["hardware"]["node_count"] == 1
            assert cfg.trainer.save_freq == 1
            assert "revision" not in cfg.actor_rollout_ref.model
            assert "tokenizer_path" not in cfg.actor_rollout_ref.model
            assert "seed" not in cfg.actor_rollout_ref.rollout
            for field in (
                "actor_rollout_ref.actor.ppo_mini_batch_size",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
                "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
                "critic.ppo_mini_batch_size",
                "critic.ppo_micro_batch_size_per_gpu",
            ):
                value = omegaconf.OmegaConf.select(cfg, field)
                assert isinstance(value, int) and not isinstance(value, bool)
                assert value > 0
            assert cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == (
                profile["batching"]["train_micro_batch_size"]
            )
            assert cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu == (
                profile["batching"]["train_micro_batch_size"]
            )
            assert cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu == (
                profile["batching"]["train_micro_batch_size"]
            )
            assert cfg.critic.ppo_micro_batch_size_per_gpu == (
                profile["batching"]["train_micro_batch_size"]
            )
            assert cfg.actor_rollout_ref.actor.ppo_mini_batch_size == (
                profile["batching"]["train_global_batch_size"]
            )
            assert cfg.critic.ppo_mini_batch_size == (
                profile["batching"]["train_global_batch_size"]
            )
            resolved = omegaconf.OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(resolved, dict)
            validate_config(cfg, use_reference_policy=True, use_critic=True)

        assert native_overrides is not None
        broken_overrides = [
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null"
            if token.startswith("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=")
            else token
            for token in native_overrides
        ]
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            broken_cfg = compose(
                config_name=paired.LOCKED_HYDRA_CONFIG_NAME,
                overrides=broken_overrides,
            )
        with pytest.raises((TypeError, ValueError, AssertionError)):
            validate_config(broken_cfg, use_reference_policy=True, use_critic=True)


def test_native_child_env_never_loads_inherited_worker_hook(monkeypatch, tmp_path: Path):
    native, rl_kernel = _profiles()
    paths = _effective_paths(tmp_path)
    monkeypatch.setenv(verl_launch.WORKER_HOOK_ENV, verl_launch.WORKER_HOOK_MODULE)
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "R/R")
    monkeypatch.setenv("RL_KERNEL_VLLM_INTEGRATION", "1")
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", "151936")
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "152064")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))

    native_env = paired._build_execution_env(
        native["launch"]["env"], paths, role="native"
    )
    inferred_native_env = paired._build_execution_env(native["launch"]["env"], paths)
    rl_kernel_env = paired._build_execution_env(
        rl_kernel["launch"]["env"], paths, role="rl_kernel"
    )
    for candidate in (native_env, inferred_native_env):
        assert verl_launch.WORKER_HOOK_ENV not in candidate
        assert candidate["RL_KERNEL_ATTENTION_CASE"] == "P/P"
        assert candidate["RL_KERNEL_VLLM_INTEGRATION"] == "0"
        assert "RL_KERNEL_VLLM_REAL_VOCAB_SIZE" not in candidate
        assert "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE" not in candidate
        assert "RL_KERNEL_READBACK_DIR" not in candidate
    assert rl_kernel_env[verl_launch.WORKER_HOOK_ENV] == verl_launch.WORKER_HOOK_MODULE
    assert rl_kernel_env["RL_KERNEL_ATTENTION_CASE"] == "R/R"
    assert rl_kernel_env["RL_KERNEL_VLLM_INTEGRATION"] == "1"

    packages = tmp_path / "native_worker_packages"
    _write_worker_fake_packages(packages)
    probe = packages / "hook_probe.py"
    marker = tmp_path / "hook-probe-loaded"
    probe.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('loaded', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(verl_launch.WORKER_HOOK_ENV, "hook_probe")
    native_env = paired._build_execution_env(
        native["launch"]["env"], paths, role="native"
    )
    child_env = dict(native_env)
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(packages), str(REPO_ROOT), child_env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", "import verl\n"],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_rl_kernel_child_env_still_propagates_and_loads_worker_hook(
    monkeypatch, tmp_path: Path
):
    _, rl_kernel = _profiles()
    paths = _effective_paths(tmp_path)
    monkeypatch.setenv(verl_launch.WORKER_HOOK_ENV, "foreign.parent.module")
    declared_env = dict(rl_kernel["launch"]["env"])
    for key in ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE"):
        declared_env[key] = "P/P"
    env = paired._build_execution_env(declared_env, paths, role="rl_kernel")
    assert env[verl_launch.WORKER_HOOK_ENV] == verl_launch.WORKER_HOOK_MODULE

    packages = tmp_path / "rl_worker_packages"
    _write_worker_fake_packages(packages)
    marker = tmp_path / "rl-worker-hook.json"
    child_code = (
        "import json, os\n"
        "import verl\n"
        "from rl_engine.integrations.common.state import get_active_integration\n"
        "integration = get_active_integration('megatron')\n"
        "payload = {\n"
        "    'hook_env': os.environ.get('VERL_USE_EXTERNAL_MODULES'),\n"
        "    'hook_loaded': integration is not None,\n"
        "    'plan': (\n"
        "        {name: case.case_id for name, case in integration.plan.cases.items()}\n"
        "        if integration is not None else None\n"
        "    ),\n"
        "}\n"
        "with open(os.environ['WORKER_HOOK_MARKER'], 'w', encoding='utf-8') as handle:\n"
        "    json.dump(payload, handle)\n"
    )
    child_env = dict(env)
    child_env["WORKER_HOOK_MARKER"] = str(marker)
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(packages), str(REPO_ROOT), child_env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["hook_env"] == verl_launch.WORKER_HOOK_MODULE
    assert payload["hook_loaded"] is True
    assert payload["plan"] == {"attention": "P/P", "ffn": "P/P", "logp": "P/P"}
