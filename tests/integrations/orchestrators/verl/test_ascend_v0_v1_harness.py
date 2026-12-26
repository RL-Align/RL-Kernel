# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.verl.ascend_v0_v1 import (
    V0V1ValidationError,
    run_fault_injection_validation,
    run_v0_v1_validation,
)

REPO_ROOT = Path(__file__).parents[4]
SCRIPT = REPO_ROOT / "scripts/check_ascend_qwen3_8b_weight_update.py"
CONFIG_DIR = REPO_ROOT / "configs/integrations/orchestrators/verl/ascend"


def test_v0_v1_mock_harness_end_to_end():
    record = run_v0_v1_validation(
        device="cpu",
        num_rollout_workers=2,
        config_dir=CONFIG_DIR,
    )

    assert record["schema_version"] == "rlkernel.verl.ascend.v0_v1_validation.v1"
    assert record["status"] == "pass"
    assert record["mode"] == "cpu-mock"
    assert record["hardware_executed"] is False
    assert record["device"] == "cpu"
    assert record["runtime"]["real_vllm_ascend_executed"] is False
    assert record["runtime"]["workers"] == 2
    assert record["paired_profiles"]["pair_id"] == "qwen3-8b-dense-ascend-910b-tp1-cp1"
    assert record["paired_profiles"]["weight_update"]["transport"] == "shared-memory"
    assert record["paired_profiles"]["weight_update"]["lora_supported"] is False
    provenance = record["paired_profiles"]["provenance"]
    software = record["paired_profiles"]["software"]
    assert software["rl_kernel_target_commit"] == provenance["base_target_commit"]
    pinned_prs = {item["number"]: item["state"] for item in provenance["prs"]}
    assert pinned_prs == {
        752: "merged",
        1372: "merged",
        1375: "merged",
        1507: "merged",
        1509: "merged",
        1510: "merged",
    }

    assert record["versions"] == [0, 1]
    training = record["training"]
    assert training["consumed_weight_version"] == 0
    assert training["published_weight_version"] == 1
    assert training["loss_after_update"] == pytest.approx(training["loss_after_update"])
    assert training["step_seconds"] >= 0.0

    update = record["weight_update"]
    assert update["weight_version"] == 1
    assert update["previous_version"] == 0
    assert update["parameter_bytes_changed"] is True
    assert update["changed_tensor_count"] > 0
    assert update["manifest_digest_v0"] != update["manifest_digest_v1"]
    assert update["imported_digest_v0"] != update["imported_digest_v1"]
    assert set(update["acknowledgements"]) == {"rollout-0", "rollout-1"}
    assert update["committed_worker_ids"] == ["rollout-0", "rollout-1"]
    assert update["unfenced_worker_ids"] == ["rollout-0", "rollout-1"]
    for ack in update["acknowledgements"].values():
        assert ack["acknowledged"] is True
        assert ack["weight_version"] == 1
        assert ack["status"] == "acknowledged"
        assert not isinstance(ack["cache_epoch"], bool) and ack["cache_epoch"] >= 2
        assert not isinstance(ack["barrier_epoch"], bool) and ack["barrier_epoch"] >= 2

    cache = record["cache_fence"]
    assert cache["stale_cache_rejected"] is True
    assert cache["stale_version_request_rejected"] is True
    assert cache["cache_epoch_v1"] > cache["cache_epoch_v0"]
    for worker in cache["workers"]:
        assert worker["prefix_cache_reset_count"] >= 2
        assert worker["kv_cache_reset_count"] >= 2
        assert worker["weight_cache_refresh_count"] >= 2
        assert worker["refresh_after_last_reload"] is True
        assert worker["kv_cache_generation"] >= 2

    logprob = record["logprob_comparison"]
    assert logprob["v0"]["all_bitwise_equal"] is True
    assert logprob["v0"]["max_abs_diff"] == 0.0
    assert logprob["v0"]["finite"] is True
    assert logprob["v1"]["all_bitwise_equal"] is True
    assert logprob["v1"]["max_abs_diff"] == 0.0
    assert logprob["v1"]["finite"] is True
    assert logprob["v0_vs_v1"]["changed"] is True
    assert logprob["v0_vs_v1"]["max_abs_dlogp"] > 0.0
    assert logprob["inputs"]["input_ids_sha256"] != logprob["inputs"]["target_ids_sha256"]

    generation = record["generation"]
    assert generation["continued_after_update"] is True
    for version in ("v0", "v1"):
        for worker_id in ("rollout-0", "rollout-1"):
            item = generation[version][worker_id]
            assert len(item["token_ids"]) == 7
            assert item["weight_version"] == int(version[1:])
            assert (
                item["cache_epoch"]
                == record["cache_fence"]["cache_epoch_v0" if version == "v0" else "cache_epoch_v1"]
            )
    assert generation["v0"]["rollout-0"]["token_ids"] != generation["v1"]["rollout-0"]["token_ids"]

    stages = record["rollout_stage_results"]
    assert [stage["weight_version"] for stage in stages] == [0, 1]
    assert all(stage["duration_seconds"] >= 0.0 for stage in stages)
    assert record["peak_memory"]["npu_device_memory_gb"] is None
    assert "real_ascend_910b_hardware_execution" in record["untested"]
    assert "ascend_task36_rollout_and_training_hooks_on_npu" in record["untested"]
    assert "npu_device_execution" in record["untested"]
    assert all("892" not in item for item in record["untested"])
    assert all("892" not in item for item in record["limitations"])


def test_v0_v1_harness_supports_one_rollout_worker():
    record = run_v0_v1_validation(
        device="cpu",
        num_rollout_workers=1,
        config_dir=CONFIG_DIR,
    )
    assert record["status"] == "pass"
    assert record["runtime"]["workers"] == 1
    assert list(record["weight_update"]["acknowledgements"]) == ["rollout-0"]
    assert record["logprob_comparison"]["v0"]["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    ("fault", "match"),
    [
        ("retain-old-weights", "parameter bytes differ"),
        ("stale-kv", "retained V0 KV cache"),
    ],
)
def test_negative_fault_injections_fail_closed(fault, match):
    report = run_fault_injection_validation(
        fault,
        device="cpu",
        num_rollout_workers=2,
        config_dir=CONFIG_DIR,
    )
    assert report["status"] == "fail_closed"
    assert report["fault_detected"] is True
    assert report["fault_injection"] == fault
    assert report["hardware_executed"] is False
    assert match in report["error"]

    with pytest.raises(V0V1ValidationError, match=match):
        run_v0_v1_validation(
            device="cpu",
            num_rollout_workers=2,
            fault_injection=fault,
            config_dir=CONFIG_DIR,
        )


def test_device_gated_npu_path_fails_closed_without_npu(monkeypatch):
    from rl_engine.integrations.orchestrators.verl import ascend_v0_v1 as harness

    monkeypatch.setattr(harness, "_npu_available", lambda: False)
    with pytest.raises(V0V1ValidationError, match="NPU is not available"):
        run_v0_v1_validation(device="npu", num_rollout_workers=1, config_dir=CONFIG_DIR)


def test_harness_script_cli_matches_config_and_reports_fail_closed(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    output = tmp_path / "v0-v1.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--device",
            "cpu",
            "--num-rollout-workers",
            "2",
            "--config-dir",
            str(CONFIG_DIR),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert json.loads(output.read_text(encoding="utf-8")) == record
    assert record["status"] == "pass"
    assert record["hardware_executed"] is False
    assert record["paired_profiles"]["pair_id"] == "qwen3-8b-dense-ascend-910b-tp1-cp1"

    negative = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fault-injection",
            "retain-old-weights",
            "--config-dir",
            str(CONFIG_DIR),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert negative.returncode == 0, negative.stderr
    report = json.loads(negative.stdout)
    assert report["status"] == "fail_closed"
    assert report["fault_detected"] is True

    gated = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--device",
            "npu",
            "--config-dir",
            str(CONFIG_DIR),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert gated.returncode == 2
    from rl_engine.integrations.orchestrators.verl import ascend_v0_v1 as harness

    if harness._npu_available():
        assert "real Qwen3-8B" in gated.stderr
    else:
        assert "NPU is not available" in gated.stderr


def test_unknown_device_and_zero_workers_are_configuration_errors():
    from rl_engine.integrations.orchestrators.verl import ascend_v0_v1 as harness

    with pytest.raises(
        V0V1ValidationError,
        match="num_rollout_workers must be a strict integer >= 1",
    ):
        run_v0_v1_validation(
            device="cpu",
            num_rollout_workers=0,
            config_dir=CONFIG_DIR,
        )
    with pytest.raises(
        V0V1ValidationError,
        match="num_rollout_workers must be a strict integer >= 1",
    ):
        run_v0_v1_validation(
            device="cpu",
            num_rollout_workers=True,
            config_dir=CONFIG_DIR,
        )
    with pytest.raises(V0V1ValidationError, match="seed must be a strict integer"):
        run_v0_v1_validation(
            device="cpu",
            seed=True,
            num_rollout_workers=1,
            config_dir=CONFIG_DIR,
        )
    with pytest.raises(
        V0V1ValidationError,
        match="num_rollout_workers must be a strict integer >= 1",
    ):
        run_fault_injection_validation(
            "retain-old-weights",
            device="cpu",
            num_rollout_workers=0,
            config_dir=CONFIG_DIR,
        )
    with pytest.raises(V0V1ValidationError, match="unsupported harness device"):
        run_v0_v1_validation(device="tpu", num_rollout_workers=1, config_dir=CONFIG_DIR)
    with pytest.raises(V0V1ValidationError, match="refusing to construct the deterministic"):
        harness._select_harness_model("npu", seed=1, dtype=object)  # noqa: SLF001

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    zero_workers = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fault-injection",
            "retain-old-weights",
            "--num-rollout-workers",
            "0",
            "--config-dir",
            str(CONFIG_DIR),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert zero_workers.returncode == 2
    assert "num_rollout_workers" in zero_workers.stderr
    assert "fault_detected" not in zero_workers.stdout


def test_npu_request_does_not_silently_use_toy_model(monkeypatch):
    from rl_engine.integrations.orchestrators.verl import ascend_v0_v1 as harness

    cpu_record = run_v0_v1_validation(
        device="cpu",
        num_rollout_workers=1,
        config_dir=CONFIG_DIR,
    )
    assert cpu_record["mode"] == "cpu-mock"
    assert cpu_record["runtime"]["model"] == "DeterministicToyLM"

    monkeypatch.setattr(harness, "_npu_available", lambda: True)

    def reject_toy(*args, **kwargs):
        raise AssertionError("deterministic toy model must not be constructed for device='npu'")

    monkeypatch.setattr(harness, "DeterministicToyLM", reject_toy)
    with pytest.raises(V0V1ValidationError, match="real Qwen3-8B"):
        run_v0_v1_validation(
            device="npu",
            num_rollout_workers=1,
            config_dir=CONFIG_DIR,
        )
    with pytest.raises(V0V1ValidationError, match="real Qwen3-8B"):
        run_fault_injection_validation(
            "retain-old-weights",
            device="npu",
            num_rollout_workers=1,
            config_dir=CONFIG_DIR,
        )
