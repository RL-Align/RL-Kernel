# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

import rl_engine.integrations.orchestrators.vime.experiments.dense.run as run
import rl_engine.integrations.orchestrators.vime.experiments.dense.run_arm as run_arm
from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    LogprobDType,
    LogprobRole,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.integrations.orchestrators.vime.experiments.dense.run_arm import (
    ARMS,
    MEGATRON_ATTENTION_BACKEND,
    RL_KERNEL_LINEAR_LOGP_PROVIDER,
    _linear_logp_provider_args,
    _max_engine_decode_batch,
    _mismatch_metrics_args,
    _rollout_topology,
    _submit_ray_job,
)
from rl_engine.integrations.orchestrators.vime.experiments.dense.run_supplement_suite import specs
from rl_engine.integrations.orchestrators.vime.experiments.dense.validate_run import (
    RL_KERNEL_MISMATCH_SIDECAR_MARKER,
    VIME_NATIVE_LINEAR_LOGP_MARKER,
    _configures_linear_logp_provider,
    _validate_pd_disaggregation,
    _validate_readbacks,
    _validate_topology,
    validate_run,
)


def test_waiting_ray_submission_streams_and_saves_log(tmp_path: Path, capsys):
    result = _submit_ray_job(
        [sys.executable, "-c", "print('ray job output')"],
        wait=True,
        run_dir=tmp_path,
    )

    assert result.returncode == 0
    assert "ray job output" in capsys.readouterr().out
    assert (tmp_path / "run.log").read_text(encoding="utf-8") == "ray job output\n"


def test_ray_cli_address_overrides_stale_profile_environment(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAY_API_SERVER_ADDRESS", "http://127.0.0.1:8266")
    result = _submit_ray_job(
        [sys.executable, "-c", "import os; print(os.environ['RAY_API_SERVER_ADDRESS'])"],
        wait=True,
        run_dir=tmp_path,
        ray_address="http://127.0.0.1:8272",
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "http://127.0.0.1:8272"


def _production_operator(framework: str, target: str, module: str) -> dict:
    return {
        "framework": framework,
        "target": target,
        "module": module,
        "case_id": "P/P",
        "implementation": "production",
        "backend_id": f"{framework}.production.{module}",
        "call_count": 1,
        "provenance": {"runtime_platform": "cuda"},
    }


def _production_readbacks() -> list[dict]:
    megatron_modules = ("attention", "ffn")
    vllm_modules = ("attention", "ffn", "logp")
    return [
        {
            "framework": "megatron",
            "target": "training",
            "installed_hooks": {module: module for module in megatron_modules},
            "operators": {
                module: _production_operator("megatron", "training", module)
                for module in megatron_modules
            },
            "fallbacks": [],
        },
        {
            "framework": "vllm",
            "target": "rollout",
            "installed_hooks": {module: module for module in vllm_modules},
            "operators": {
                module: _production_operator("vllm", "rollout", module) for module in vllm_modules
            },
            "fallbacks": [],
        },
    ]


def test_tp4_formal_matrix_pins_the_vime_qwen3_attention_backend():
    assert MEGATRON_ATTENTION_BACKEND == "fused"


def test_rollout_tp_cp_derive_router_engines_and_graph_batch():
    expected = {
        (2, 1): (2, 4, 2),
        (2, 2): (4, 2, 4),
        (4, 1): (4, 2, 4),
        (4, 2): (8, 1, 8),
        (8, 1): (8, 1, 8),
    }
    for (rollout_tp, rollout_cp), (
        gpus_per_engine,
        engines,
        graph_batch,
    ) in expected.items():
        topology = _rollout_topology(rollout_tp, rollout_cp)
        assert topology["rollout_tp"] == rollout_tp
        assert topology["rollout_cp"] == rollout_cp
        assert topology["rollout_gpus_per_engine"] == gpus_per_engine
        assert topology["rollout_engines"] == engines
        assert topology["evidence_level"] == (
            "reference" if (rollout_tp, rollout_cp) == (4, 1) else "experimental"
        )
        assert (
            _max_engine_decode_batch(
                1,
                8,
                "round_robin",
                int(topology["rollout_engines"]),
            )
            == graph_batch
        )
        assert _validate_topology(topology) == []

    legacy_topology = _rollout_topology(4, 1)
    legacy_topology.pop("rollout_tp")
    legacy_topology.pop("rollout_cp")
    assert _validate_topology(legacy_topology) == []


def test_experimental_actor_topologies_are_self_consistent():
    topology = _rollout_topology(
        8,
        1,
        tensor_parallel_size=8,
        context_parallel_size=1,
    )
    assert topology["tp"] == 8
    assert topology["cp"] == 1
    assert topology["rollout_engines"] == 1
    assert topology["evidence_level"] == "experimental"
    assert _validate_topology(topology) == []


def test_1p1d_layout_uses_full_decode_batch_and_distinct_roles():
    topology = _rollout_topology(4, 1, rollout_layout="1p1d")
    assert topology["rollout_engines"] == 2
    assert topology["evidence_level"] == "experimental"
    assert _validate_topology(topology) == []
    assert _max_engine_decode_batch(1, 8, "round_robin", 2, "1p1d") == 8
    assert _max_engine_decode_batch(1, 8, "round_robin", 2) == 4


def test_1p1d_validation_requires_config_and_both_runtime_groups(tmp_path: Path):
    source = Path(__file__).parents[4] / "examples/vime_qwen3_8b_tp4_cp2_200/vllm_1p1d.yaml"
    config = tmp_path / "vllm_1p1d.yaml"
    config.write_bytes(source.read_bytes())
    groups = json.loads(config.read_text())["vllm"][0]["server_groups"]
    manifest = {
        "topology": _rollout_topology(4, 1, rollout_layout="1p1d"),
        "rollout_routing": {
            "layout": "1p1d",
            "server_groups": groups,
            "vllm_config": str(config),
            "vllm_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        },
        "train_command": ["train.py", "--vllm-config", str(config)],
        "batching": {"rollout_batch_size": 1, "n_samples_per_prompt": 8},
        "vllm_execution": {"capture_sizes": list(range(1, 9))},
    }
    log = "Engine group 'prefill' ready\nEngine group 'decode' ready"
    assert _validate_pd_disaggregation(manifest, log)["passed"]
    assert not _validate_pd_disaggregation(manifest, "Engine group 'decode' ready")["passed"]
    manifest["vllm_execution"]["capture_sizes"] = list(range(1, 5))
    assert not _validate_pd_disaggregation(manifest, log)["passed"]
    manifest["vllm_execution"]["capture_sizes"] = list(range(1, 9))
    config.write_text(
        config.read_text().replace('"update_weights": true', '"update_weights": false')
    )
    assert not _validate_pd_disaggregation(manifest, log)["passed"]


def test_1p1d_dry_run_records_vime_command_and_config(tmp_path: Path, monkeypatch):
    root = Path(__file__).parents[4]
    for name in ("vime", "megatron", "model", "reference"):
        (tmp_path / name).mkdir()
    prompt = tmp_path / "prompts.jsonl"
    prompt.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        run_arm,
        "_repository_state",
        lambda path: {"revision": "test", "dirty": False, "status": [], "tracked_diff_sha256": ""},
    )
    monkeypatch.setattr(run_arm, "_gpu_inventory", lambda: [])
    assert (
        run_arm.main(
            [
                "--group",
                "consistency",
                "--num-rollout",
                "2",
                "--run-id",
                "pd-test",
                "--output-root",
                str(tmp_path),
                "--rl-kernel-root",
                str(root),
                "--vime-root",
                str(tmp_path / "vime"),
                "--megatron-root",
                str(tmp_path / "megatron"),
                "--model-root",
                str(tmp_path / "model"),
                "--ref-load",
                str(tmp_path / "reference"),
                "--prompt-data",
                str(prompt),
                "--python",
                sys.executable,
                "--ray-bin",
                sys.executable,
                "--pd",
                "--dry-run",
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "pd-test/manifest.json").read_text())
    config_path = str(root / "examples/vime_qwen3_8b_tp4_cp2_200/vllm_1p1d.yaml")
    command = manifest["train_command"]
    assert command[command.index("--vllm-config") + 1] == config_path
    assert manifest["vllm_execution"]["capture_sizes"] == list(range(1, 9))
    assert manifest["topology"]["evidence_level"] == "experimental"
    log = "Engine group 'prefill' ready\nEngine group 'decode' ready"
    assert _validate_pd_disaggregation(manifest, log)["passed"]


def test_launcher_forces_cuda_graph_without_a_logp_provider():
    root = Path(__file__).parents[4]
    launcher = (
        root
        / "rl_engine/integrations/orchestrators/vime/experiments/dense/aligned_python_entrypoint.sh"
    )
    env = os.environ.copy()
    env.update(
        RL_KERNEL_REAL_PYTHON="/bin/echo",
        RL_KERNEL_ROOT=str(root),
        RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE="8",
    )

    result = subprocess.run(
        [
            str(launcher),
            "train.py",
            "--rollout-batch-size",
            "1",
            "--n-samples-per-prompt",
            "8",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    assert "--linear-logp-provider" not in result.stdout
    assert "--vllm-optimization-level 0" in result.stdout
    assert '"cudagraph_mode":"FULL_DECODE_ONLY"' in result.stdout
    assert '"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]' in result.stdout
    assert "required vLLM full-decode CUDA Graph capture sizes" in result.stderr


def test_production_arms_do_not_install_the_rlkernel_logp_provider():
    assert _linear_logp_provider_args(ARMS["native"]) == ()
    assert _linear_logp_provider_args(ARMS["G10"]) == ()


def test_rlkernel_arms_install_the_strict_logp_provider():
    expected = (
        "--linear-logp-provider",
        RL_KERNEL_LINEAR_LOGP_PROVIDER,
        "--linear-logp-provider-mode",
        "strict",
    )

    assert _linear_logp_provider_args(ARMS["consistency"]) == expected
    assert _linear_logp_provider_args(ARMS["G11"]) == expected


def test_module_ablation_matrix_changes_only_operator_routes():
    expected = {
        "M000": ("P/P", "P/P", "P/P"),
        "M100": ("R/R", "P/P", "P/P"),
        "M010": ("P/P", "R/R", "P/P"),
        "M001": ("P/P", "P/P", "R/R"),
        "M110": ("R/R", "R/R", "P/P"),
        "M101": ("R/R", "P/P", "R/R"),
        "M011": ("P/P", "R/R", "R/R"),
        "M111": ("R/R", "R/R", "R/R"),
    }

    for group, cases in expected.items():
        arm = ARMS[group]
        assert not arm.framework_use_rollout_logprobs
        assert (arm.attention_case, arm.ffn_case, arm.logp_case) == cases


def test_module_ablation_logp_provider_follows_training_route():
    provider_groups = {"M001", "M101", "M011", "M111"}
    expected_module_groups = {
        "M000",
        "M100",
        "M010",
        "M001",
        "M110",
        "M101",
        "M011",
        "M111",
    }
    for group in expected_module_groups:
        has_provider = bool(_linear_logp_provider_args(ARMS[group]))
        assert has_provider == (group in provider_groups)
    assert expected_module_groups == {key for key in ARMS if key.startswith("M")}


def test_module_ablation_enables_rlkernel_mismatch_sidecars():
    assert _mismatch_metrics_args() == (
        "--get-mismatch-metrics",
        "--custom-tis-function-path",
        (
            "rl_engine.integrations.orchestrators.vime.experiments.rocm_attention.tis_me"
            "trics.metrics_only_tis"
        ),
    )


def test_supplement_suite_uses_short_module_and_three_seed_precision_designs():
    module = specs("module")
    assert len(module) == 8
    assert all(rounds == 8 and seed == 1234 for _, rounds, seed in module)

    precision = specs("precision")
    assert len(precision) == 12
    assert {group for group, _, _ in precision} == {"native", "G10", "consistency", "G11"}
    assert {seed for _, _, seed in precision} == {1234, 2345, 3456}
    assert all(rounds == 8 for _, rounds, _ in precision)


def test_validator_accepts_native_vime_logp_evidence_for_production_arm():
    report = _validate_readbacks(
        _production_readbacks(),
        asdict(ARMS["G10"]),
        VIME_NATIVE_LINEAR_LOGP_MARKER,
    )

    assert report["passed"]
    training_logp = report["frameworks"]["megatron/training"]["modules"]["logp"]
    assert training_logp["native_marker_present"]
    assert training_logp["call_count"] == 0


def test_validator_accepts_rlkernel_sidecar_evidence_for_production_logp():
    report = _validate_readbacks(
        _production_readbacks(),
        asdict(ARMS["G10"]),
        f"{RL_KERNEL_MISMATCH_SIDECAR_MARKER}P/P",
    )

    assert report["passed"]
    training_logp = report["frameworks"]["megatron/training"]["modules"]["logp"]
    assert training_logp["native_marker_present"]


def test_validator_rejects_provider_readback_on_production_megatron_logp():
    readbacks = _production_readbacks()
    contaminated = _production_operator("megatron", "training", "logp")
    contaminated["backend_id"] = "pytorch-vocab-parallel-logp-ws2"
    contaminated["provenance"] = {
        "runtime_platform": "cuda",
        "actual_backend": "rlkernel.linear_logp.bitwise.v1",
        "deterministic_linear_logp": True,
        "execution": {"strict_backend": True},
    }
    readbacks[0]["installed_hooks"]["logp"] = "rlkernel-provider"
    readbacks[0]["operators"]["logp"] = contaminated

    report = _validate_readbacks(
        readbacks,
        asdict(ARMS["G10"]),
        VIME_NATIVE_LINEAR_LOGP_MARKER,
    )

    assert not report["passed"]
    assert any("unexpectedly entered provider readback" in error for error in report["errors"])


def test_validator_rejects_production_label_over_rlkernel_actual_backend():
    readbacks = _production_readbacks()
    readbacks[1]["operators"]["logp"]["provenance"] = {
        "runtime_platform": "cuda",
        "actual_backend": "rlkernel.linear_logp.bitwise.v1",
    }

    report = _validate_readbacks(
        readbacks,
        asdict(ARMS["G10"]),
        VIME_NATIVE_LINEAR_LOGP_MARKER,
    )

    assert not report["passed"]
    assert any(
        "production route executed an RL-Kernel backend" in error for error in report["errors"]
    )


def test_example_config_and_validator_accept_every_provider_import_alias():
    config = json.loads(run.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for path in run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS:
        config["linear_logp_provider"]["path"] = path

        run.validate_config(config)
        assert _configures_linear_logp_provider(
            ["train.py", "--linear-logp-provider", path, "--linear-logp-provider-mode", "strict"]
        )


def test_unknown_provider_path_is_rejected_by_the_example_and_the_validator():
    config = json.loads(run.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["linear_logp_provider"]["path"] = "other.linear_logp.provider"

    with pytest.raises(ValueError, match="example must use the RL-Kernel Vime provider"):
        run.validate_config(config)
    assert not _configures_linear_logp_provider(
        ["--linear-logp-provider", "other.linear_logp.provider"]
    )


@pytest.mark.parametrize(
    "override",
    [
        ["--linear-logp-provider", "other.linear_logp.provider"],
        ["--linear-logp-provider=other.linear_logp.provider"],
        ["--linear-logp-provider-mode", "auto"],
        ["--linear-logp-provider-mode=auto"],
    ],
    ids=["provider", "provider-equals", "mode", "mode-equals"],
)
def test_validate_run_rejects_overridden_provider_options(tmp_path, override):
    command = [
        "train.py",
        "--linear-logp-provider",
        RL_KERNEL_LINEAR_LOGP_PROVIDER,
        "--linear-logp-provider-mode",
        "strict",
    ]
    manifest = {
        "arm": asdict(ARMS["M001"]),
        "topology": {"tp": 4, "cp": 2},
        "num_rollout": 1,
        "batching": {"global_batch_size": 1},
        "train_command": command,
    }
    (tmp_path / "run.log").write_text("", encoding="utf-8")
    directory = tmp_path / "readbacks"
    directory.mkdir()
    for index, payload in enumerate(_production_readbacks()):
        (directory / f"{index}.json").write_text(json.dumps(payload), encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    message = "RL-Kernel Megatron logp must configure the strict RL-Kernel provider"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert message not in validate_run(tmp_path)["errors"]

    manifest["train_command"] = command + override
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = validate_run(tmp_path)
    assert message in report["errors"]
    assert not report["passed"]


@pytest.mark.parametrize("tp", [0, -1, True, 4.0, "4", None])
def test_example_rejects_invalid_training_tp(tp):
    config = json.loads(run.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["training"]["tensor_model_parallel_size"] = tp

    with pytest.raises(ValueError, match="training.tensor_model_parallel_size"):
        run.validate_config(config)


@pytest.mark.parametrize(("field", "tp"), [("tp", "4"), ("tp", 0), ("rollout_tp", 4.0)])
def test_validator_rejects_invalid_tp_before_reading_runtime_artifacts(tmp_path, field, tp):
    topology = {"tp": 4, "rollout_tp": 4}
    topology[field] = tp
    (tmp_path / "manifest.json").write_text(
        json.dumps({"arm": {}, "topology": topology}), encoding="utf-8"
    )

    with pytest.raises(
        ValueError, match=rf"manifest\.topology\.{field} must be a positive integer"
    ):
        validate_run(tmp_path)


def _worker_contract(tp, cp, vocab, tp_rank, cp_rank, real_vocab_size, dtype, rows):
    width = vocab // tp
    return LogprobContract(
        role=LogprobRole.TRAIN,
        dtype=dtype,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(
            tp_rank=tp_rank,
            tp_world_size=tp,
            cp_rank=cp_rank,
            cp_world_size=cp,
            vocab_shard_bounds=tuple((rank * width, (rank + 1) * width) for rank in range(tp)),
            real_vocab_size=real_vocab_size,
            padded_vocab_size=vocab,
        ),
        reduction=ReductionSpec(),
    )


def _provider_worker_log(
    path,
    mode="strict",
    backend_id="rlkernel.linear_logp.bitwise.v1",
    payload=None,
    *,
    tp=4,
    cp=2,
    vocab=152064,
    tp_rank=0,
    cp_rank=0,
    real_vocab_size=151936,
    dtype=LogprobDType.BF16,
    request_vocab=None,
    rows=2,
    invocation_id="call-0",
    local_sequence=None,
    data_parallel_rank=0,
    amend=None,
):
    contract = _worker_contract(tp, cp, vocab, tp_rank, cp_rank, real_vocab_size, dtype, rows)
    payload_contract = contract.to_dict()
    request = {
        "tp_world_size": tp,
        "cp_world_size": cp,
        "tp_rank": tp_rank,
        "cp_rank": cp_rank,
        "real_vocab_size": real_vocab_size,
        "padded_vocab_size": vocab if request_vocab is None else request_vocab,
        "target_shape": [rows],
        "hidden_shape": [rows, 4096],
        "hidden_dtype": "bfloat16",
    }
    if amend is not None:
        amend(payload_contract, request)
    digest = LogprobContract.cross_rank_fingerprint_from_dict(payload_contract)
    contract_id = f"linear_logp:tp={tp}:cp={cp}:vocab={vocab}:sha256={digest}"
    if payload is None:
        payload = json.dumps(
            {
                "provider": path,
                "mode": mode,
                "contract_id": contract_id,
                "contract": payload_contract,
                "actual_backend": backend_id,
                "invocation": {
                    "data_parallel_rank": data_parallel_rank,
                    "invocation_id": invocation_id,
                    **({"sequence": local_sequence} if local_sequence is not None else {}),
                },
                "request": request,
            }
        )
    return (
        f"linear_logp provider active: path={path} mode={mode} backend_id={backend_id} "
        f"contract_id={contract_id} provenance={payload}\n"
    )


@pytest.mark.parametrize("provider_path", run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS)
def test_tp4_dry_run_and_launch_propagate_provider_and_strict_mode(
    tmp_path, monkeypatch, provider_path
):
    config = run.load_config(run.DEFAULT_CONFIG)
    config["linear_logp_provider"]["path"] = provider_path
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    launcher = tmp_path / config["vime_script"]
    launcher.parent.mkdir()
    launcher.write_text(
        "set -eu\n"
        f'test "$RL_KERNEL_LINEAR_LOGP_PROVIDER" = "{provider_path}"\n'
        'test "$RL_KERNEL_MODE" = "strict"\n'
        f"cat <<'EOF'\n{''.join(_provider_batch(provider_path))}EOF\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    args = ["--config", str(config_path), "--vime-root", str(tmp_path), "--output", str(output)]
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_PROVIDER", "invalid.provider")
    monkeypatch.setenv("RL_KERNEL_MODE", "off")

    assert run.main(args) == 0
    dry_run = json.loads(output.read_text(encoding="utf-8"))
    assert dry_run["status"] == "not_run"
    assert dry_run["command"] == ["bash", str(launcher)]
    assert dry_run["provider"]["launch_environment"] == {
        "RL_KERNEL_LINEAR_LOGP_PROVIDER": provider_path,
        "RL_KERNEL_MODE": "strict",
    }
    assert dry_run["provider"]["worker_execution"] == []
    assert not output.with_suffix(".log").exists()

    assert run.main([*args, "--run"]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["provider"]["worker_execution"] == run.provider_execution_records(
        "".join(_provider_batch(provider_path))
    )


def _write_provider_run(tmp_path, requested):
    manifest = {
        "arm": asdict(ARMS["M001"]),
        "topology": dict(run_arm.TOPOLOGY),
        "runtime_env": {"env_vars": {"RL_KERNEL_VLLM_PADDED_VOCAB_SIZE": "152064"}},
        "num_rollout": 1,
        "batching": {"global_batch_size": 1},
        "train_command": [
            "train.py",
            "--linear-logp-provider",
            requested,
            "--linear-logp-provider-mode",
            "strict",
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    directory = tmp_path / "readbacks"
    directory.mkdir()
    for index, payload in enumerate(_production_readbacks()):
        (directory / f"{index}.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("requested", run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[:2])
def test_validate_run_requires_matching_worker_provider(tmp_path, requested):
    _write_provider_run(tmp_path, requested)
    other = next(path for path in run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS if path != requested)
    expected_error = (
        f"worker linear_logp execution or provenance did not match strict provider {requested}"
    )
    log = tmp_path / "run.log"
    for content in (
        "linear_logp provider active: backend_id=legacy-tag",
        _provider_worker_log(other),
        _provider_worker_log(requested, mode="auto"),
        _provider_worker_log(requested) + _provider_worker_log(other),
    ):
        log.write_text(content, encoding="utf-8")
        assert expected_error in validate_run(tmp_path)["errors"]

    valid_log = _provider_worker_log(requested)
    provenance = json.loads(valid_log.partition("provenance=")[2])
    invalid_payloads = (
        "",
        "{}",
        "{invalid}",
        "[]",
        json.dumps({**provenance, "provider": other}),
        json.dumps({**provenance, "mode": "auto"}),
        json.dumps({**provenance, "contract_id": "other-contract"}),
    )
    for payload in invalid_payloads:
        log.write_text(
            valid_log + _provider_worker_log(requested, payload=payload), encoding="utf-8"
        )
        report = validate_run(tmp_path)
        assert expected_error in report["errors"], payload
        assert not report["passed"]

    log.write_text("".join(_provider_batch(requested)), encoding="utf-8")
    report = validate_run(tmp_path)
    assert expected_error not in report["errors"]
    assert report["linear_logp_provider_execution"][0]["provenance"] == provenance


@pytest.mark.parametrize(
    "case",
    [
        "nan",
        "infinity",
        "negative-infinity",
        "float-overflow",
        "duplicate-provider",
        "duplicate-nested-key",
        "mixed-topology",
        "wrong-topology",
        "wrong-request-topology",
        "noninteger-request-topology",
        "mixed-contract",
        "contract-digest-mismatch",
        "wrong-backend",
        "wrong-payload-backend",
    ],
)
def test_provenance_rejects_invalid_worker_records(tmp_path, case):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    _write_provider_run(tmp_path, path)
    valid = _provider_worker_log(path)
    payload = valid.split("provenance=", 1)[1].strip()
    provenance = json.loads(payload)

    if case in {"nan", "infinity", "negative-infinity", "float-overflow"}:
        value = {
            "nan": "NaN",
            "infinity": "Infinity",
            "negative-infinity": "-Infinity",
            "float-overflow": "1e400",
        }[case]
        invalid = _provider_worker_log(path, payload=f'{payload[:-1]}, "extra": {value}}}')
    elif case == "duplicate-provider":
        invalid = _provider_worker_log(path, payload='{"provider":"wrong",' + payload[1:])
    elif case == "duplicate-nested-key":
        invalid = _provider_worker_log(
            path,
            payload=payload.replace('"tp_world_size": 4', '"tp_world_size": 1, "tp_world_size": 4'),
        )
    elif case in {"mixed-topology", "wrong-topology"}:
        invalid = _provider_worker_log(path, tp=1, cp=1)
    elif case in {"wrong-request-topology", "noninteger-request-topology"}:
        provenance["request"]["cp_world_size"] = 1 if case == "wrong-request-topology" else 2.0
        invalid = _provider_worker_log(path, payload=json.dumps(provenance))
    elif case == "mixed-contract":
        invalid = _provider_worker_log(path, vocab=152576)
    elif case == "contract-digest-mismatch":
        provenance["contract"]["reduction"]["determinism_scope"] = "rank_local_bitwise"
        invalid = _provider_worker_log(path, payload=json.dumps(provenance))
    elif case == "wrong-backend":
        invalid = _provider_worker_log(path, backend_id="other.backend")
    else:
        provenance["actual_backend"] = "other.backend"
        invalid = _provider_worker_log(path, payload=json.dumps(provenance))

    log_text = invalid if case == "wrong-topology" else valid + invalid
    (tmp_path / "run.log").write_text(log_text, encoding="utf-8")
    report = validate_run(tmp_path)
    assert f"worker linear_logp execution or provenance did not match strict provider {path}" in (
        report["errors"]
    )
    assert not report["passed"]
    json.dumps(report, allow_nan=False)

    report = run.build_report(
        config,
        vime_root=tmp_path,
        rl_kernel_root=tmp_path,
        command=["bash", "vime.sh"],
        status="passed",
        returncode=0,
        log_text=log_text,
        log_path=None,
    )
    assert report["status"] == "failed"
    assert not report["claim_boundary"]["qwen3_8b_tp4_cp2_vime_training"]
    json.dumps(report, allow_nan=False)


_PROVENANCE_ERROR = "worker linear_logp execution or provenance did not match"


def _provider_case_report(tmp_path, config, log_text):
    return run.build_report(
        config,
        vime_root=tmp_path,
        rl_kernel_root=tmp_path,
        command=["bash", "vime.sh"],
        status="passed",
        returncode=0,
        log_text=log_text,
        log_path=None,
    )


def test_validate_run_rejects_configured_vocab_mismatch(tmp_path):
    config = run.load_config(run.DEFAULT_CONFIG)
    provider = config["linear_logp_provider"]
    assert provider["padded_vocab_size"] == 152064
    path = provider["path"]
    _write_provider_run(tmp_path, path)
    log = "".join(_provider_batch(path, vocab=152576))
    (tmp_path / "run.log").write_text(log, encoding="utf-8")

    assert any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])


def test_validate_run_uses_recorded_matrix_vocab_size(tmp_path):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    _write_provider_run(tmp_path, path)
    manifest = tmp_path / "manifest.json"
    contents = json.loads(manifest.read_text(encoding="utf-8"))
    contents["runtime_env"] = {"env_vars": {"RL_KERNEL_VLLM_PADDED_VOCAB_SIZE": "152576"}}
    manifest.write_text(json.dumps(contents), encoding="utf-8")
    log = tmp_path / "run.log"

    log.write_text("".join(_provider_batch(path, vocab=152576)), encoding="utf-8")
    assert not any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])
    log.write_text("".join(_provider_batch(path, vocab=152064)), encoding="utf-8")
    assert any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])


@pytest.mark.parametrize("expected_vocab", [None, 152064])
@pytest.mark.parametrize("request_vocab", [152576, "152064", 152064.0])
def test_shared_validator_rejects_request_vocab_mismatch(expected_vocab, request_vocab):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    records = run.provider_execution_records(
        "".join(_provider_batch(path, request_vocab=request_vocab))
    )

    assert not run.provider_execution_matches(
        records,
        path,
        "strict",
        run.STRICT_LINEAR_LOGP_BACKEND_ID,
        tp=4,
        cp=2,
        dp_size=1,
        padded_vocab_size=expected_vocab,
    )


@pytest.mark.parametrize("consumer", ["validate_run", "run"])
@pytest.mark.parametrize("change", [{}, {"real_vocab_size": 151808}, {"dtype": LogprobDType.FP32}])
def test_multi_worker_validation_compares_rank_independent_contract(tmp_path, consumer, change):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    batch = _provider_batch(path)
    batch[-1] = _provider_worker_log(path, tp_rank=3, cp_rank=1, **change)
    log = "".join(batch)

    if consumer == "validate_run":
        _write_provider_run(tmp_path, path)
        (tmp_path / "run.log").write_text(log, encoding="utf-8")
        matches = not any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])
    else:
        matches = _provider_case_report(tmp_path, config, log)["status"] == "passed"

    assert matches == (not change)


def test_tp4_report_rejects_generic_provider_tag_and_wrong_backend(tmp_path):
    config = run.load_config(run.DEFAULT_CONFIG)
    provider_path = config["linear_logp_provider"]["path"]
    for log_text in (
        "linear_logp provider active: backend_id=generic",
        _provider_worker_log(provider_path, backend_id="other.backend"),
    ):
        report = run.build_report(
            config,
            vime_root=tmp_path,
            rl_kernel_root=tmp_path,
            command=["bash", "vime.sh"],
            status="passed",
            returncode=0,
            log_text=log_text,
            log_path=None,
        )
        assert report["status"] == "failed"
        assert not report["claim_boundary"]["qwen3_8b_tp4_cp2_vime_training"]


def _provider_batch(path, *, tp=4, cp=2, **kwargs):
    return [
        _provider_worker_log(path, tp=tp, cp=cp, tp_rank=t, cp_rank=c, **kwargs)
        for t in range(tp)
        for c in range(cp)
    ]


def _both_provider_consumers(tmp_path, config, records):
    path = config["linear_logp_provider"]["path"]
    _write_provider_run(tmp_path, path)
    text = "".join(records)
    (tmp_path / "run.log").write_text(text, encoding="utf-8")
    errors = validate_run(tmp_path)["errors"]
    return (
        _provider_case_report(tmp_path, config, text)["status"] == "passed",
        not any(_PROVENANCE_ERROR in error for error in errors),
    )


@pytest.mark.parametrize(
    "case",
    [
        "missing-request-vocab",
        "boolean-vocab",
        "missing-mask",
        "bad-tp-rank",
        "bad-cp-rank",
        "bad-local-start",
        "bad-local-end",
        "bad-request-shape",
        "bad-mask-digest",
        "bad-shard-table",
    ],
)
def test_invocation_rejects_invalid_contract_and_request(tmp_path, case):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]

    def amend(contract, request):
        sharding = contract["sharding"]
        if case == "missing-request-vocab":
            del request["padded_vocab_size"]
        elif case == "boolean-vocab":
            request["padded_vocab_size"] = True
        elif case == "missing-mask":
            del contract["mask"]
        elif case == "bad-tp-rank":
            sharding["tp_rank"] = request["tp_rank"] = 4
        elif case == "bad-cp-rank":
            sharding["cp_rank"] = request["cp_rank"] = -1
        elif case == "bad-local-start":
            sharding["local_vocab_start"] += 1
        elif case == "bad-local-end":
            sharding["local_vocab_end"] -= 1
        elif case == "bad-mask-digest":
            contract["mask"]["active_mask_sha256"] = "a" * 64
        elif case == "bad-shard-table":
            sharding["vocab_shard_bounds"][0][1] -= 1
        else:
            request["hidden_shape"][0] = 3

    assert _both_provider_consumers(tmp_path, config, _provider_batch(path, amend=amend)) == (
        False,
        False,
    )


@pytest.mark.parametrize(
    "case",
    [
        "one-rank",
        "duplicate",
        "seven-plus-nine",
        "complementary-halves",
        "different-shape-halves",
        "no-invocation",
    ],
)
def test_invocation_rejects_incomplete_rank_grids(tmp_path, case):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    first = _provider_batch(path)
    second = _provider_batch(path, invocation_id="call-1")
    cases = {
        "one-rank": first[:1],
        "duplicate": first[:1] * 8,
        "seven-plus-nine": first[:7] + second + second[-1:],
        "complementary-halves": first[:7] + second[-1:],
        "different-shape-halves": first[:7]
        + _provider_batch(path, invocation_id="call-1", rows=3)[-1:],
        "no-invocation": [
            line.replace('"invocation": {"data_parallel_rank": 0, "invocation_id": "call-0"}, ', "")
            for line in first
        ],
    }
    assert _both_provider_consumers(tmp_path, config, cases[case]) == (False, False)


@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("interleaved", [False, True])
def test_invocation_accepts_complete_dynamic_batches(tmp_path, rows, interleaved):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    first = _provider_batch(path)
    second = _provider_batch(path, invocation_id="call-1", rows=rows)
    third = _provider_batch(path, invocation_id="call-2")
    combined = (
        [line for group in zip(first, reversed(second), third, strict=True) for line in group]
        if interleaved
        else first + second + third
    )
    assert _both_provider_consumers(tmp_path, config, combined) == (True, True)


def test_invocation_accepts_single_worker_grid():
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    records = run.provider_execution_records("".join(_provider_batch(path, tp=1, cp=1)))
    assert run.provider_execution_matches(
        records,
        path,
        "strict",
        run.STRICT_LINEAR_LOGP_BACKEND_ID,
        tp=1,
        cp=1,
        dp_size=1,
        padded_vocab_size=152064,
    )


@pytest.mark.parametrize("change", [{"real_vocab_size": 151808}, {"dtype": LogprobDType.FP32}])
def test_invocation_rejects_changes_between_complete_batches(tmp_path, change):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    batches = _provider_batch(path) + _provider_batch(
        path, invocation_id="call-1", rows=3, **change
    )
    assert _both_provider_consumers(tmp_path, config, batches) == (False, False)


def test_invocation_requires_expected_vocab_in_fixed_config(tmp_path):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    del config["linear_logp_provider"]["padded_vocab_size"]
    log = "".join(_provider_batch(path))
    assert _provider_case_report(tmp_path, config, log)["status"] == "failed"
    with pytest.raises(ValueError, match="padded_vocab_size"):
        run.validate_config(config)


def test_invocation_requires_expected_vocab_in_matrix_manifest(tmp_path):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    _write_provider_run(tmp_path, path)
    manifest = tmp_path / "manifest.json"
    contents = json.loads(manifest.read_text(encoding="utf-8"))
    contents["runtime_env"] = {"env_vars": {}}
    manifest.write_text(json.dumps(contents), encoding="utf-8")
    (tmp_path / "run.log").write_text("".join(_provider_batch(path)), encoding="utf-8")
    assert any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])


def test_invocation_distinguishes_configured_data_parallel_replicas():
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    batches = _provider_batch(path) + _provider_batch(path, data_parallel_rank=1)
    assert run.provider_execution_matches(
        run.provider_execution_records("".join(batches)),
        path,
        "strict",
        run.STRICT_LINEAR_LOGP_BACKEND_ID,
        tp=4,
        cp=2,
        dp_size=2,
        padded_vocab_size=152064,
    )


def test_invocation_rejects_same_shape_half_calls_with_equal_local_sequences(tmp_path):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    first = _provider_batch(path, invocation_id="call-a", local_sequence=0)
    second = _provider_batch(path, invocation_id="call-b", local_sequence=0)

    assert _both_provider_consumers(tmp_path, config, first[:4] + second[4:]) == (False, False)


def test_invocation_rejects_out_of_range_data_parallel_rank_in_fixed_example(tmp_path):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    records = _provider_batch(path) + _provider_batch(path, data_parallel_rank=1)

    assert _provider_case_report(tmp_path, config, "".join(records))["status"] == "failed"


def test_invocation_rejects_out_of_range_data_parallel_rank_in_matrix(tmp_path):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    _write_provider_run(tmp_path, path)
    records = _provider_batch(path) + _provider_batch(path, data_parallel_rank=1)
    (tmp_path / "run.log").write_text("".join(records), encoding="utf-8")

    assert any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])


def test_invocation_rejects_matrix_without_schema_and_runtime_env(tmp_path):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    _write_provider_run(tmp_path, path)
    manifest = tmp_path / "manifest.json"
    contents = json.loads(manifest.read_text(encoding="utf-8"))
    del contents["runtime_env"]
    assert "schema_version" not in contents
    manifest.write_text(json.dumps(contents), encoding="utf-8")
    (tmp_path / "run.log").write_text("".join(_provider_batch(path)), encoding="utf-8")

    assert any(_PROVENANCE_ERROR in error for error in validate_run(tmp_path)["errors"])


@pytest.mark.parametrize(
    "invocation",
    [
        {"invocation_id": "call-0"},
        {"data_parallel_rank": 0},
        {"data_parallel_rank": 0, "invocation_id": "   "},
        {"data_parallel_rank": True, "invocation_id": "call-0"},
        {"data_parallel_rank": 0, "sequence": 0},
    ],
)
def test_invocation_rejects_invalid_worker_identity(tmp_path, invocation):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]
    records = [
        line.replace(
            '{"data_parallel_rank": 0, "invocation_id": "call-0"}',
            json.dumps(invocation),
        )
        for line in _provider_batch(path)
    ]
    assert _both_provider_consumers(tmp_path, config, records) == (False, False)


@pytest.mark.parametrize("present_replica", [0, 1])
def test_invocation_rejects_missing_data_parallel_replica(present_replica):
    path = run.RL_KERNEL_LINEAR_LOGP_PROVIDER_PATHS[0]
    batches = _provider_batch(path, data_parallel_rank=present_replica)
    assert not run.provider_execution_matches(
        run.provider_execution_records("".join(batches)),
        path,
        "strict",
        run.STRICT_LINEAR_LOGP_BACKEND_ID,
        tp=4,
        cp=2,
        dp_size=2,
        padded_vocab_size=152064,
    )


@pytest.mark.parametrize("cp_is_merge_axis", [False, True, None])
def test_provider_evidence_enforces_cp_is_merge_axis_false_for_cp_gt_1(tmp_path, cp_is_merge_axis):
    config = run.load_config(run.DEFAULT_CONFIG)
    path = config["linear_logp_provider"]["path"]

    def amend(contract, _request):
        if cp_is_merge_axis is None:
            del contract["reduction"]["cp_is_merge_axis"]
        else:
            contract["reduction"]["cp_is_merge_axis"] = cp_is_merge_axis

    assert _both_provider_consumers(tmp_path, config, _provider_batch(path, amend=amend)) == (
        cp_is_merge_axis is False,
        cp_is_merge_axis is False,
    )
