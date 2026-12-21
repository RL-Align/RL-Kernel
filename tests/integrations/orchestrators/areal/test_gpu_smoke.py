# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from rl_engine.integrations.orchestrators.areal import gpu_smoke
from rl_engine.integrations.orchestrators.areal.gpu_smoke_probe import (
    _forward_differences,
    _run_areal_entrypoint,
    forward_zero_mismatch_verdict,
    validate_forward_probe,
    validate_forward_zero_mismatch,
)


@pytest.fixture
def invocation(tmp_path):
    areal = tmp_path / "AReaL"
    for file in (areal / "areal/__init__.py", areal / "examples/math/gsm8k_rl.py"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    model = tmp_path / "model with spaces"
    model.mkdir()
    (model / "config.json").write_text('{"vocab_size": 151936}')
    dataset = tmp_path / "gsm8k"
    dataset.mkdir()
    return [
        "--areal-dir",
        str(areal),
        "--model-path",
        str(model),
        "--dataset-path",
        str(dataset),
        "--output-dir",
        str(tmp_path / "output"),
    ]


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_smoke.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(gpu_smoke.torch.cuda, "get_device_capability", lambda _index: (12, 0))
    monkeypatch.setattr(gpu_smoke.importlib, "import_module", lambda _name: object())


@pytest.mark.parametrize(
    ("capability", "profile", "arms"),
    [
        ((9, 0), "hopper", ["off", "observe", "strict", "full-strict-forward"]),
        (
            (12, 0),
            "blackwell",
            [
                "off",
                "observe",
                "strict-no-attention",
                "full-strict-rollout",
                "full-strict-forward",
            ],
        ),
    ],
)
def test_auto_selects_hardware_plan(invocation, monkeypatch, capsys, capability, profile, arms):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_smoke, "_capability", lambda: capability)
    assert gpu_smoke.main([*invocation, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert list(plan["arms"]) == arms
    assert plan["profile"] == profile
    assert plan["compute_capability"] == list(capability)
    for name in arms[:3]:
        assert "RL_KERNEL_PRECOMPILE_FA4" not in plan["arms"][name]["environment"]
        command = plan["arms"][name]["command"]
        assert command[command.index("--injection") + 1] == "native"
        expected = "strict" if name.startswith("strict") else name
        assert command[command.index("--mode") + 1] == expected
    forward = plan["arms"]["full-strict-forward"]
    assert forward["variant"] == "default"
    assert forward["environment"]["RL_KERNEL_PRECOMPILE_FA4"] == "0"
    assert "gpu_smoke_probe.py" in " ".join(forward["command"])
    if profile == "blackwell":
        assert plan["arms"]["strict-no-attention"]["variant"] == "strict-no-attention"
    assert plan["stock_comparison"] == "not_run"
    assert plan["stock_reference"] is None
    assert "step 1 before any PPO update" in plan["scope_note"]
    assert not Path(invocation[-1]).exists()


def test_cpu_dry_run_can_plan_optional_rollout(invocation, monkeypatch, capsys):
    def unexpected(*_args, **_kwargs):
        pytest.fail("CPU planning must not run preflight or a subprocess")

    monkeypatch.setattr(gpu_smoke, "_preflight", unexpected)
    monkeypatch.setattr(gpu_smoke.subprocess, "run", unexpected)
    assert (
        gpu_smoke.main(
            [
                *invocation,
                "--dry-run",
                "--profile",
                "blackwell",
                "--include-qwen3-rollout-probe",
                "--qwen3-model-path",
                "/staged/Qwen3-8B",
            ]
        )
        == 0
    )
    arm = json.loads(capsys.readouterr().out)["arms"]["qwen3-strict-rollout"]
    assert arm["kind"] == "rollout"
    assert "/staged/Qwen3-8B" in arm["command"]


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("cuda", "CUDA is unavailable"),
        ("extension", "compiled rl_engine._C extension"),
        ("model", "model config is missing"),
        ("dataset", "dataset path is missing"),
        ("entrypoint", "AReaL entrypoint is missing"),
    ],
)
def test_preflight_fails_closed(invocation, cuda, monkeypatch, capsys, missing, message):
    def missing_extension(_name):
        raise ImportError("mock extension missing")

    if missing == "cuda":
        monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: False)
    elif missing == "extension":
        monkeypatch.setattr(gpu_smoke.importlib, "import_module", missing_extension)
    else:
        flags = {"model": "--model-path", "dataset": "--dataset-path", "entrypoint": "--entrypoint"}
        invocation += [flags[missing], "/missing"]
    assert gpu_smoke.main(invocation) == 1
    assert message in capsys.readouterr().err
    assert not Path(invocation[7]).exists()


_BAR = "\u2502"
_STEP_LOG = (
    "Epoch 1/1 Step {step}/20 Train step {step}/2 done.\n"
    f"{_BAR} ppo_actor/logp_abs_diff/avg {_BAR} 1.25e-03 {_BAR}"
    f" timeperf/train_step {_BAR} 2.00e+00 {_BAR}\n"
    f"{_BAR} timeperf/rollout {_BAR} 3.00e+00 {_BAR}"
    f" compute_logp/r3/rollout_train_logp_abs_diff/avg {_BAR} 0 {_BAR}\n"
)


def test_extract_step_metrics_checks_finite_values():
    text = _STEP_LOG.format(step=1) + _STEP_LOG.format(step=2)
    rows = gpu_smoke.extract_step_metrics(text)
    assert [row["step"] for row in rows] == [1, 2]
    assert rows[0]["metrics"] == {
        "ppo_actor/logp_abs_diff/avg": 0.00125,
        "compute_logp/r3/rollout_train_logp_abs_diff/avg": 0,
        "timeperf/train_step": 2.0,
        "timeperf/rollout": 3.0,
    }
    with pytest.raises(ValueError, match="step 1: non-finite"):
        gpu_smoke.extract_step_metrics(text.replace("1.25e-03", "nan"))


@pytest.mark.parametrize(
    ("failure", "failed_arm"),
    [
        pytest.param(None, None, id="all-pass"),
        pytest.param("nonzero", "off", id="nonzero-exit"),
        pytest.param("aux-readback", "observe", id="auxiliary-readback"),
        pytest.param("one-step", "off", id="one-training-step"),
        *[
            pytest.param("empty-readback", arm, id=f"empty-{arm}")
            for arm in (
                "observe",
                "strict-no-attention",
                "full-strict-rollout",
                "qwen3-strict-rollout",
                "full-strict-forward",
            )
        ],
    ],
)
def test_mocked_smoke_records_each_arm(invocation, cuda, monkeypatch, failure, failed_arm):
    output = Path(invocation[-1])
    model = invocation[invocation.index("--model-path") + 1]
    monkeypatch.setenv("RL_KERNEL_PRECOMPILE_FA4", "0")

    def run(command, *, cwd, env, stdout, **_kwargs):
        directory = Path(stdout.name).parent
        name = directory.name
        assert cwd == Path(invocation[1])
        assert str(cwd) in env["PYTHONPATH"]
        if name == "full-strict-forward":
            assert env["RL_KERNEL_PRECOMPILE_FA4"] == "0"
        else:
            assert "RL_KERNEL_PRECOMPILE_FA4" not in env
        if name == "off" and failure == "nonzero":
            return subprocess.CompletedProcess(command, 17)
        if name in ("off", "observe", "strict-no-attention"):
            stdout.write(_STEP_LOG.format(step=1))
            if name != "off" or failure != "one-step":
                stdout.write(_STEP_LOG.format(step=2))
        readbacks = directory / "readbacks"
        if name != "off":
            _write_readbacks(readbacks, name)
        if name == "observe" and failure == "aux-readback":
            (readbacks / "vllm-rollout-aux.json").write_text("{}")
        if name == failed_arm and failure == "empty-readback":
            (readbacks / "vllm-rollout-empty.json").write_text(
                '{"target": "auxiliary", "operators": {}}'
            )
        if "--verify-output" in command:
            routes = ("ffn", "logp") if name == "strict-no-attention" else gpu_smoke._ROUTES
            verdict = gpu_smoke.check_directory(
                readbacks,
                expected_routes=routes,
                expected_worker_counts={"training": 1, "rollout": 1},
                require_strict=name != "observe",
                require_observation=name == "observe",
            )
            (directory / "verify.json").write_text(json.dumps(verdict.to_dict()))
        if name.endswith("-rollout"):
            (directory / "probe.json").write_text(
                json.dumps({"token_ids": [20, 21, 22, 23], "logprobs": [-2.0, -1.1, -0.1, -3.0]})
            )
        if name.endswith("-forward"):
            (directory / "probe.json").write_text(json.dumps(_FORWARD_PROBE))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpu_smoke.subprocess, "run", run)
    assert gpu_smoke.main(
        [*invocation, "--include-qwen3-rollout-probe", "--qwen3-model-path", model]
    ) == int(failure is not None)
    assert gpu_smoke.os.environ["RL_KERNEL_PRECOMPILE_FA4"] == "0"
    result = json.loads((output / "gpu-smoke.json").read_text())
    arms = result["arms"]
    assert [name for name, arm in arms.items() if arm["exit_code"]] == (
        [failed_arm] if failed_arm else []
    )
    if failure == "empty-readback":
        assert any("empty or missing operators" in issue for issue in arms[failed_arm]["issues"])
    assert result["ok"] == (failure is None)
    assert result["schema_version"] == 1
    assert result["compute_capability"] == [12, 0]
    assert result["stock_comparison"] == "explicitly_out_of_scope_without_stock_ref"
    assert arms["off"]["stock_comparison"] == "explicitly_out_of_scope_without_stock_ref"
    assert "step 1 before any PPO update" in result["scope_note"]
    assert arms["off"]["process_exit_code"] == (17 if failure == "nonzero" else 0)
    for name in ("observe", "strict-no-attention", "full-strict-rollout"):
        if name == failed_arm:
            continue
        assert arms[name]["verify"]["ok"]
        worker = next(
            entry for entry in arms[name]["verify"]["files"] if entry["target"] == "rollout"
        )
        assert worker["call_counts"] == dict.fromkeys(gpu_smoke._ROUTES, 1)
    assert arms["full-strict-rollout"]["verify"]["expected_targets"] == ["rollout"]
    forward = arms["full-strict-forward"]
    if failed_arm != "full-strict-forward":
        assert [entry["target"] for entry in forward["verify"]["files"]] == ["training", "rollout"]
        assert all(
            entry["selected"] == ["attention", "ffn", "logp"]
            for entry in forward["verify"]["files"]
        )
        assert forward["probe"] == _FORWARD_PROBE
        assert forward["tolerance_passed"] is True
        assert forward["zero_mismatch_passed"] is True
        assert forward["zero_mismatch"]["passed"] is True


def _write_readbacks(directory, arm):
    directory.mkdir()
    targets = ("rollout",) if arm.endswith("-rollout") else ("training", "rollout")
    for target in targets:
        framework = "megatron" if target == "training" else "vllm"
        modules = ("attention", "ffn", "logp")
        strict_routes = set(modules) if arm != "observe" else set()
        if arm == "strict-no-attention":
            strict_routes.remove("attention")
        evidence = {
            "framework": framework,
            "target": target,
            "plan": {
                "cases": {
                    name: {
                        f"{target}_implementation": (
                            "rl_kernel" if name in strict_routes else "production"
                        ),
                    }
                    for name in modules
                }
            },
            "installed_hooks": dict.fromkeys(modules, "mock-has-hook"),
            "canonical_layout": {
                "RL_KERNEL_STRICT_CANONICAL_TP": "1",
                "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE": "151936",
            },
            "fallbacks": [],
            "operators": {
                module: {
                    "call_count": 1,
                    "backend_id": f"rlkernel.{module}",
                    "provenance": {"runtime_platform": "cuda"},
                }
                for module in modules
            },
        }
        (directory / f"{framework}-{target}-1.json").write_text(json.dumps(evidence))


_FORWARD_PROBE = {
    "step": 1,
    "training_policy_version": 0,
    "rollout_policy_version": 0,
    "prompt_token_ids": [[10, 11]],
    "response_token_ids": [[20, 21]],
    "generated_tokens": 2,
    "unequal_logp_tokens": 0,
    "logp_abs_diff_avg": 0.0,
    "logp_abs_diff_max": 0.0,
    "extreme_frac_tau2": 0.0,
    "tolerance": {
        "passed": True,
        "max_logp_abs_diff_avg": 0.1,
        "max_logp_abs_diff_max": 2.0,
        "max_extreme_frac_tau2": 0.05,
    },
    "tolerance_passed": True,
    "zero_mismatch": {
        "passed": True,
        "generated_tokens": 2,
        "same_version": True,
        "unequal_logp_tokens": 0,
        "logp_abs_diff_max": 0.0,
        "same_version_tokens": 2,
        "mismatch_rate": 0.0,
    },
    "zero_mismatch_passed": True,
}

_TOLERANCE_ONLY_PROBE = {
    "step": 1,
    "training_policy_version": 0,
    "rollout_policy_version": 0,
    "prompt_token_ids": [[10, 11]],
    "response_token_ids": [[20, 21]],
    "generated_tokens": 2,
    "unequal_logp_tokens": 1,
    "logp_abs_diff_avg": 0.0625,
    "logp_abs_diff_max": 0.125,
    "extreme_frac_tau2": 0.0,
    "tolerance": {
        "passed": True,
        "max_logp_abs_diff_avg": 0.1,
        "max_logp_abs_diff_max": 2.0,
        "max_extreme_frac_tau2": 0.05,
    },
    "tolerance_passed": True,
    "zero_mismatch": {
        "passed": False,
        "generated_tokens": 2,
        "same_version": True,
        "unequal_logp_tokens": 1,
        "logp_abs_diff_max": 0.125,
        "same_version_tokens": 2,
        "mismatch_rate": 0.5,
    },
    "zero_mismatch_passed": False,
}


@pytest.fixture
def forward_batch():
    return [
        {
            "input_ids": torch.tensor([[10, 11, 20, 21, 0]]),
            "logprobs": torch.tensor([[0.0, 0.0, -2.0, -3.0, 0.0]]),
            "loss_mask": torch.tensor([[0, 0, 1, 1, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
            "versions": torch.tensor([[-1, -1, 0, 0, -1]]),
        }
    ]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        (None, None),
        ("empty", "no trajectories"),
        ("shape", "token shapes differ"),
        ("no-response", "non-empty prompt and response"),
        ("stale", "different rollout policy"),
        ("nonfinite", "finite training and rollout logprobs"),
    ],
)
def test_forward_differences_aligns_sampled_tokens(forward_batch, problem, message):
    scores = [torch.tensor([[42.0, -2.0, -3.125, 42.0, 42.0]])]
    if problem == "empty":
        forward_batch.clear()
        scores.clear()
    elif problem == "shape":
        forward_batch[0]["loss_mask"] = torch.ones(1, 4)
    elif problem == "no-response":
        forward_batch[0]["loss_mask"].zero_()
    elif problem == "stale":
        forward_batch[0]["versions"][0, 3] = 1
    elif problem == "nonfinite":
        scores[0][0, 1] = float("inf")
    versions = {"training_policy_version": 0, "rollout_policy_version": 0}
    if problem:
        with pytest.raises(ValueError, match=message):
            _forward_differences(forward_batch, scores, **versions)
    else:
        result = _forward_differences(forward_batch, scores, **versions)
        assert result == _TOLERANCE_ONLY_PROBE
        validate_forward_probe(result)
        with pytest.raises(ValueError, match="zero-mismatch"):
            validate_forward_zero_mismatch(result)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("response_token_ids", [[]], "non-empty prompt and response"),
        ("step", 2, "step=1"),
        ("training_policy_version", 1, "training_policy_version=0"),
        ("rollout_policy_version", 1, "rollout_policy_version=0"),
        ("logp_abs_diff_max", None, "logp_abs_diff_max"),
        ("logp_abs_diff_avg", float("nan"), "logp_abs_diff_avg"),
        ("logp_abs_diff_max", float("inf"), "logp_abs_diff_max"),
        ("logp_abs_diff_avg", 0.11, "logp_abs_diff_avg"),
        ("logp_abs_diff_max", 3.0, "logp_abs_diff_max"),
        ("extreme_frac_tau2", 0.5, "extreme_frac_tau2"),
    ],
)
def test_smoke_rejects_invalid_forward_evidence(tmp_path, field, value, message):
    payload = {**_FORWARD_PROBE, field: value}
    if value is None:
        del payload[field]
    (tmp_path / "probe.json").write_text(json.dumps(payload))
    arm = gpu_smoke.Arm("full-strict-forward", "forward", [], mode="off")
    row = {"issues": [], "process_exit_code": 0}
    with pytest.raises(ValueError, match=message):
        gpu_smoke._collect_evidence(arm, tmp_path, tmp_path / "run.log", row)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (gpu_smoke._ROLLOUT_TRAIN_DIFF, "other_metric", "missing compute_logp/r3"),
        ("Train step 2/2", "Train step 2/17", "expected total 2, found 17"),
        (
            f"{gpu_smoke._ROLLOUT_TRAIN_DIFF} {_BAR} 0",
            f"{gpu_smoke._ROLLOUT_TRAIN_DIFF} {_BAR} 1e30",
            "outside [0, 0.1]",
        ),
    ],
)
def test_training_validation_checks_every_step(old, new, message):
    text = _STEP_LOG.format(step=1) + _STEP_LOG.format(step=2).replace(old, new)
    steps = gpu_smoke.extract_step_metrics(text)
    assert any(message in issue for issue in gpu_smoke._training_issues(steps, expected_steps=2))


def test_hopper_strict_does_not_inherit_fa4_setting(invocation, cuda, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_PRECOMPILE_FA4", "0")
    monkeypatch.setattr(gpu_smoke.torch.cuda, "get_device_capability", lambda _index: (9, 0))
    launched = []

    def run(command, *, env, stdout, **_kwargs):
        name = Path(stdout.name).parent.name
        launched.append(name)
        if name == "full-strict-forward":
            assert env["RL_KERNEL_PRECOMPILE_FA4"] == "0"
        else:
            assert "RL_KERNEL_PRECOMPILE_FA4" not in env
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(gpu_smoke.subprocess, "run", run)
    assert gpu_smoke.main(invocation) == 1
    assert launched == ["off", "observe", "strict", "full-strict-forward"]


def test_smoke_config_uses_local_separated_vllm():
    config = yaml.safe_load(gpu_smoke._CONFIG.read_text())
    assert config["scheduler"]["type"] == "local"
    assert config["total_train_steps"] == 2
    assert config["actor"]["weight_update_mode"] == "disk"
    assert "scheduling_strategy" not in config["rollout"]
    assert config["vllm"]["gpu_memory_utilization"] == 0.30


def test_smoke_entrypoint_reports_the_effective_training_limit(tmp_path, monkeypatch):
    @dataclass
    class FinetuneSpec:
        total_train_epochs: int
        dataset_size: int
        train_batch_size: int

        @property
        def total_train_steps(self):
            return self.total_train_epochs * self.dataset_size // self.train_batch_size

    reported = []

    class PPOTrainer:
        def __init__(self, config):
            self.config = config
            self.ft_spec = FinetuneSpec(1, 34, 2)
            self.stats_logger = SimpleNamespace(ft_spec=self.ft_spec)

        def train(self):
            reported.append(
                (self.ft_spec.total_train_steps, self.stats_logger.ft_spec.total_train_steps)
            )

    for name, attrs in {
        "areal": {"PPOTrainer": PPOTrainer},
        "areal.api.io_struct": {"FinetuneSpec": FinetuneSpec},
        "areal.infra.rpc.rtensor": {"RTensor": object},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "smoke_settings.py").write_text("CAP = 2\n")
    entrypoint = tmp_path / "train.py"
    entrypoint.write_text(
        "import sys\nfrom areal import PPOTrainer\nfrom types import SimpleNamespace\n"
        "from smoke_settings import CAP\n"
        "def main(argv):\n"
        "    assert sys.argv[1:] == argv\n"
        "    PPOTrainer(SimpleNamespace(total_train_steps=CAP)).train()\n"
    )
    monkeypatch.setenv("RLK_SMOKE_TRAIN_ENTRYPOINT", str(entrypoint))
    monkeypatch.delenv("RLK_SMOKE_PROBE_OUTPUT", raising=False)
    _run_areal_entrypoint(["--config", "smoke.yaml"])
    assert reported == [(17, 2)]


def test_one_ulp_diff_passes_tolerance_but_fails_zero_mismatch_and_smoke(
    invocation, cuda, monkeypatch, capsys
):
    one_ulp = float(np.nextafter(np.float32(-2.0), np.float32(-3.0)))
    batch = [
        {
            "input_ids": torch.tensor([[10, 11, 20, 21, 0]]),
            "logprobs": torch.tensor([[0.0, 0.0, -2.0, -3.0, 0.0]]),
            "loss_mask": torch.tensor([[0, 0, 1, 1, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
            "versions": torch.tensor([[-1, -1, 0, 0, -1]]),
        }
    ]
    scores = [torch.tensor([[9.0, one_ulp, -3.0, 9.0, 9.0]])]
    probe = _forward_differences(batch, scores, training_policy_version=0, rollout_policy_version=0)
    assert probe["unequal_logp_tokens"] == 1
    assert probe["tolerance_passed"] is True
    assert probe["zero_mismatch_passed"] is False
    validate_forward_probe(probe)
    with pytest.raises(ValueError, match="zero-mismatch"):
        validate_forward_zero_mismatch(probe)

    output = Path(invocation[-1])

    def run(command, *, stdout, **_kwargs):
        directory = Path(stdout.name).parent
        name = directory.name
        if name in ("off", "observe", "strict-no-attention"):
            stdout.write(_STEP_LOG.format(step=1) + _STEP_LOG.format(step=2))
        if name != "off":
            _write_readbacks(directory / "readbacks", name)
        if "--verify-output" in command:
            routes = ("ffn", "logp") if name == "strict-no-attention" else gpu_smoke._ROUTES
            verdict = gpu_smoke.check_directory(
                directory / "readbacks",
                expected_routes=routes,
                expected_worker_counts={"training": 1, "rollout": 1},
                require_strict=name != "observe",
                require_observation=name == "observe",
            )
            (directory / "verify.json").write_text(json.dumps(verdict.to_dict()))
        if name.endswith("-rollout"):
            (directory / "probe.json").write_text(
                json.dumps({"token_ids": [20, 21, 22, 23], "logprobs": [-2.0, -1.1, -0.1, -3.0]})
            )
        if name == "full-strict-forward":
            (directory / "probe.json").write_text(json.dumps(probe))
            return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpu_smoke.subprocess, "run", run)
    assert gpu_smoke.main(invocation) == 1
    stdout_text = capsys.readouterr().out
    assert "full-strict-forward: exit=1 (tolerance=PASS, zero_mismatch=FAIL)" in stdout_text
    result = json.loads((output / "gpu-smoke.json").read_text())
    assert result["ok"] is False
    assert result["checks"] == {"tolerance_passed": True, "zero_mismatch_passed": False}
    assert result["arms"]["full-strict-forward"]["tolerance_passed"] is True
    assert result["arms"]["full-strict-forward"]["zero_mismatch_passed"] is False


def test_ignored_prompt_padding_does_not_affect_probe():
    batch = [
        {
            "input_ids": torch.tensor([[10, 11, 20, 21, 99]]),
            "logprobs": torch.tensor([[1.0, -5.0, 0.0, -3.5, -9.0]]),
            "loss_mask": torch.tensor([[0, 0, 1, 1, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
            "versions": torch.tensor([[-1, -1, 0, 0, -1]]),
        }
    ]
    scores = [torch.tensor([[77.0, 0.0, -3.5, 88.0, 99.0]])]
    probe = _forward_differences(batch, scores, training_policy_version=0, rollout_policy_version=0)
    assert probe["unequal_logp_tokens"] == 0
    assert probe["logp_abs_diff_avg"] == 0.0
    assert probe["logp_abs_diff_max"] == 0.0
    assert probe["tolerance_passed"] is True
    assert probe["zero_mismatch_passed"] is True
    validate_forward_probe(probe)
    validate_forward_zero_mismatch(probe)


def test_signed_zero_is_reported_as_zero_mismatch():
    batch = [
        {
            "input_ids": torch.tensor([[10, 11, 20, 21, 99]]),
            "logprobs": torch.tensor([[1.0, -5.0, -0.0, -3.5, -9.0]]),
            "loss_mask": torch.tensor([[0, 0, 1, 1, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
            "versions": torch.tensor([[-1, -1, 0, 0, -1]]),
        }
    ]
    scores = [torch.tensor([[77.0, 0.0, -3.5, 88.0, 99.0]])]
    probe = _forward_differences(batch, scores, training_policy_version=0, rollout_policy_version=0)
    assert probe["unequal_logp_tokens"] == 1
    assert probe["logp_abs_diff_avg"] == 0.0
    assert probe["logp_abs_diff_max"] == 0.0
    assert probe["tolerance_passed"] is True
    assert probe["zero_mismatch_passed"] is False
    assert probe["zero_mismatch"]["unequal_logp_tokens"] == 1
    assert probe["zero_mismatch"]["same_version_tokens"] == 2
    assert probe["zero_mismatch"]["mismatch_rate"] == 0.5
    validate_forward_probe(probe)
    with pytest.raises(ValueError, match="zero-mismatch"):
        validate_forward_zero_mismatch(probe)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"generated_tokens": 0}, "generated_tokens > 0"),
        ({"training_policy_version": 1, "rollout_policy_version": 0}, "policy versions"),
        ({"logp_abs_diff_max": float("nan")}, "finite"),
        ({"unequal_logp_tokens": 1, "logp_abs_diff_max": 0.0}, "zero-mismatch"),
        (
            {
                "logp_abs_diff_avg": 0.05,
                "logp_abs_diff_max": 0.0,
                "unequal_logp_tokens": 0,
            },
            "zero-mismatch",
        ),
    ],
)
def test_zero_mismatch_validator_fails_closed(overrides, message):
    payload = {**_FORWARD_PROBE, **overrides}
    assert forward_zero_mismatch_verdict(payload)["passed"] is False
    with pytest.raises(ValueError, match=message):
        validate_forward_zero_mismatch(payload)


@pytest.mark.parametrize("probe_text", [None, "{corrupt-json"])
def test_forward_crash_without_or_corrupt_probe_fails_tolerance_and_zero_mismatch_checks(
    invocation, cuda, monkeypatch, probe_text
):
    output = Path(invocation[-1])

    def run(command, *, stdout, **_kwargs):
        directory = Path(stdout.name).parent
        name = directory.name
        if name in ("off", "observe", "strict-no-attention"):
            stdout.write(_STEP_LOG.format(step=1) + _STEP_LOG.format(step=2))
        if name != "off":
            _write_readbacks(directory / "readbacks", name)
        if "--verify-output" in command:
            routes = ("ffn", "logp") if name == "strict-no-attention" else gpu_smoke._ROUTES
            verdict = gpu_smoke.check_directory(
                directory / "readbacks",
                expected_routes=routes,
                expected_worker_counts={"training": 1, "rollout": 1},
                require_strict=name != "observe",
                require_observation=name == "observe",
            )
            (directory / "verify.json").write_text(json.dumps(verdict.to_dict()))
        if name.endswith("-rollout"):
            (directory / "probe.json").write_text(
                json.dumps({"token_ids": [20, 21, 22, 23], "logprobs": [-2.0, -1.1, -0.1, -3.0]})
            )
        if name == "full-strict-forward":
            if probe_text is not None:
                (directory / "probe.json").write_text(probe_text)
            return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(gpu_smoke.subprocess, "run", run)
    assert gpu_smoke.main(invocation) == 1
    result = json.loads((output / "gpu-smoke.json").read_text())
    assert result["ok"] is False
    assert result["checks"] == {"tolerance_passed": False, "zero_mismatch_passed": False}
    assert result["arms"]["full-strict-forward"]["tolerance_passed"] is False
    assert result["arms"]["full-strict-forward"]["zero_mismatch_passed"] is False


def _stock_steps():
    return [
        {
            "step": step,
            "total_steps": 2,
            "metrics": {
                "ppo_actor/logp_abs_diff/avg": 0.00125,
                "compute_logp/r3/rollout_train_logp_abs_diff/avg": 0.0,
            },
        }
        for step in (1, 2)
    ]


def _mocked_run_ok(command, *, stdout, **_kwargs):
    directory = Path(stdout.name).parent
    name = directory.name
    if name in ("off", "observe", "strict-no-attention"):
        stdout.write(_STEP_LOG.format(step=1) + _STEP_LOG.format(step=2))
    if name != "off":
        _write_readbacks(directory / "readbacks", name)
    if "--verify-output" in command:
        routes = ("ffn", "logp") if name == "strict-no-attention" else gpu_smoke._ROUTES
        verdict = gpu_smoke.check_directory(
            directory / "readbacks",
            expected_routes=routes,
            expected_worker_counts={"training": 1, "rollout": 1},
            require_strict=name != "observe",
            require_observation=name == "observe",
        )
        (directory / "verify.json").write_text(json.dumps(verdict.to_dict()))
    if name.endswith("-rollout"):
        (directory / "probe.json").write_text(
            json.dumps({"token_ids": [20, 21, 22, 23], "logprobs": [-2.0, -1.1, -0.1, -3.0]})
        )
    if name == "full-strict-forward":
        (directory / "probe.json").write_text(json.dumps(_FORWARD_PROBE))
    return subprocess.CompletedProcess(command, 0)


@pytest.mark.parametrize("layout", ["baseline", "gpu-smoke"])
def test_stock_reference_matches_off_arm(invocation, cuda, monkeypatch, tmp_path, layout):
    payload = {"profile": "blackwell", "steps": _stock_steps()}
    if layout == "gpu-smoke":
        payload = {
            "schema_version": 1,
            "profile": "blackwell",
            "arms": {"off": {"mode": "off", "exit_code": 0, "steps": _stock_steps()}},
        }
    reference = tmp_path / "stock.json"
    reference.write_text(json.dumps(payload))
    monkeypatch.setattr(gpu_smoke.subprocess, "run", _mocked_run_ok)
    assert gpu_smoke.main([*invocation, "--stock-reference", str(reference)]) == 0
    result = json.loads((Path(invocation[-1]) / "gpu-smoke.json").read_text())
    assert result["ok"] is True
    assert result["stock_reference"] == str(reference)
    assert result["stock_comparison"] == "matched"
    assert result["stock_comparison_issues"] == []
    assert result["arms"]["off"]["stock_comparison"] == "matched"
    assert result["arms"]["off"]["exit_code"] == 0


def test_stock_reference_mismatch_fails_closed(invocation, cuda, monkeypatch, tmp_path):
    steps = _stock_steps()
    steps[1]["metrics"]["compute_logp/r3/rollout_train_logp_abs_diff/avg"] = 0.01
    reference = tmp_path / "stock.json"
    reference.write_text(json.dumps({"profile": "blackwell", "steps": steps}))
    monkeypatch.setattr(gpu_smoke.subprocess, "run", _mocked_run_ok)
    assert gpu_smoke.main([*invocation, "--stock-reference", str(reference)]) == 1
    result = json.loads((Path(invocation[-1]) / "gpu-smoke.json").read_text())
    assert result["ok"] is False
    assert result["stock_comparison"] == "mismatched"
    assert result["arms"]["off"]["stock_comparison"] == "mismatched"
    assert result["arms"]["off"]["exit_code"] == 1
    assert result["arms"]["off"]["tolerance_passed"] is True
    assert any(
        "step 2" in issue and "compute_logp/r3" in issue
        for issue in result["arms"]["off"]["issues"]
    )


def test_stock_reference_missing_file_fails_closed(invocation, cuda, monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_smoke.subprocess, "run", _mocked_run_ok)
    assert gpu_smoke.main([*invocation, "--stock-reference", str(tmp_path / "missing.json")]) == 1
    assert not Path(invocation[-1]).exists()
