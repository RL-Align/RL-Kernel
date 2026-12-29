# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Analytic capacity budget and H20 ValidationReport tests (CPU)."""

from __future__ import annotations

import copy
import json
import math

import pytest

from rl_engine.models.glm_loop import capacity, fixture

GIB = 2**30
GB = 10**9


def _sum_components(report):
    return sum(report["dimensions"]["hbm"]["components_gib"].values())


def test_fixture_weight_and_budget_constants():
    assert capacity.weight_payload_bytes("bf16") == 25_632_663_940
    assert capacity.weight_payload_bytes("mxfp8") == 15_063_054_724
    assert capacity.kv_cache_bytes_per_token() == 21_888
    assert capacity.kv_cache_bytes_per_token() == 19 * (512 + 64) * 2
    assert capacity.topk_bytes_per_token() == 155_648
    assert capacity.topk_bytes_per_token(topk_slots=6) == 49_152
    assert capacity.routing_replay_bytes_per_token() == 512
    assert capacity.indexer_topk_producer_slots() == 6
    replay_tokens = 16 * 4096
    assert replay_tokens * capacity.topk_bytes_per_token() == 10_200_547_328
    assert replay_tokens * capacity.routing_replay_bytes_per_token() == 33_554_432


def test_lora_targets_derivation():
    lora = capacity.lora_targets()
    assert lora["rank"] == 16
    assert lora["alpha"] == 32
    assert lora["modules"] == 105
    assert lora["tensors"] == 210
    assert lora["params"] == 20_782_080
    assert lora["bytes"] == 41_564_160
    assert lora["fp32_staging_bytes"] == 83_128_320
    assert lora["targets"] == [
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
        "dense/shared gate_proj/up_proj/down_proj",
    ]
    assert lora["breakdown"] == {
        "attention": {"modules": 60, "params": 13_409_280},
        "dense_mlp": {"modules": 9, "params": 2_654_208},
        "shared_experts": {"modules": 36, "params": 4_718_592},
    }
    assert sum(item["params"] for item in lora["entries"]) == lora["params"]
    modules = {item["module"]: item for item in lora["entries"]}
    assert len(modules) == 105
    assert modules["layers.0.self_attn.q_a_proj"]["params"] == 131_072
    assert modules["layers.0.self_attn.q_b_proj"]["params"] == 294_912
    assert modules["layers.0.self_attn.kv_a_proj_with_mqa"]["params"] == 107_520
    assert modules["layers.0.self_attn.o_proj"]["params"] == 360_448
    assert modules["layers.0.mlp.gate_proj"]["params"] == 294_912
    assert modules["layers.3.mlp.shared_experts.gate_proj"]["params"] == 131_072
    assert not any("kv_b_proj" in name for name in modules)
    assert not any("experts." in name and "shared" not in name for name in modules)
    assert not any("indexer" in name for name in modules)
    # Attention per layer totals 893,952 params.
    layer0_attention = sum(
        item["params"]
        for item in lora["entries"]
        if item["module"].startswith("layers.0.self_attn.")
    )
    assert layer0_attention == 893_952
    # Tiny config derives its own consistent LoRA budget.
    tiny = capacity.lora_targets(fixture.fixture_config(tiny=True, format="bf16"))
    assert tiny["modules"] == 105
    assert tiny["tensors"] == 210
    assert tiny["params"] < lora["params"]
    # mxp8 config is accepted as well (dims are format-independent).
    mxfp8_cfg = fixture.fixture_config(format="mxfp8")
    assert capacity.lora_targets(mxfp8_cfg)["params"] == 20_782_080


@pytest.mark.parametrize(
    "tokens,kv_gib,topk_gib,total_gib",
    [
        (4096, 0.083496, 0.59375, 0.677246),
        (8192, 0.166992, 1.1875, 1.354492),
        (32768, 0.667969, 4.75, 5.417969),
        (65536, 1.335938, 9.5, 10.835938),
    ],
)
def test_kv_and_topk_table(tokens, kv_gib, topk_gib, total_gib):
    kv_bytes = tokens * capacity.kv_cache_bytes_per_token()
    topk_bytes = tokens * capacity.topk_bytes_per_token()
    assert round(kv_bytes / GIB, 6) == kv_gib
    assert round(topk_bytes / GIB, 6) == topk_gib
    assert round((kv_bytes + topk_bytes) / GIB, 6) == total_gib
    # KV and top-k are distinct components (no double counting).
    report = capacity.analyze_capacity(
        {
            "base_copies": 1,
            "trainer_present": True,
            "rollout_present": True,
            "kv_tokens": tokens,
            "replay_responses": 0,
            "replay_tokens": 0,
            "replay_placement": "host_or_disk",
            "activation_reserve_gib": 8.0,
            "cuda_nccl_margin_gib": 4.0,
        }
    )
    comps = report["dimensions"]["hbm"]["components_gib"]
    assert comps["kv_cache"] == kv_gib
    assert comps["indexer_topk"] == topk_gib


def test_scenario_s2_s3_s4_s5_values_and_verdicts():
    expected = {
        "S2": (36.172279, "fits"),
        "S3": (37.596731, "fits"),
        "S4": (61.469009, "fits"),
        "S5": (80.450455, "tight"),
    }
    reports = {}
    for name, (total, verdict) in expected.items():
        report = capacity.analyze_capacity(name)
        reports[name] = report
        hbm = report["dimensions"]["hbm"]
        assert report["schema"] == "rlkernel.glm54_fixture_capacity.v1"
        assert report["verdict"] == verdict
        assert hbm["verdict"] == verdict
        assert hbm["total_gib"] == pytest.approx(total, abs=1e-6)
        assert list(hbm["components_gib"]) == list(capacity.HBM_COMPONENT_KEYS)
        assert _sum_components(report) == pytest.approx(hbm["total_gib"], abs=1e-6)
        assert report["requires_measurement"] is True
        assert report["missing_inputs"] == [
            "h20_measured_hbm",
            "h20_measured_host_ram",
            "sync_timing",
        ]
        assert report["blocking_issues"] == []
        assert json.dumps(report)
        assert report["fixture"] == {
            "id": "glm54-15layer-e16",
            "format": "bf16",
            "provenance": "synthetic",
            "seed": fixture.BASE_SEED,
        }
        device = report["scenario"]["device"]
        assert device["name"] == "H20-96GB"
        assert device["nominal_gb"] == 96.0
        assert device["nominal_gib"] == 89.407
        assert device["safety_fraction"] == 0.9
        assert device["safety_limit_gib"] == 80.466
        assert device["fits_limit_gib"] == 79.466
        assert device["tight_limit_gib"] == 84.937
        assert report["scenario"]["lora"]["modules"] == 105
        assert report["scenario"]["lora"]["tensors"] == 210
        assert report["scenario"]["lora"]["params"] == 20_782_080

    s2 = reports["S2"]["dimensions"]["hbm"]["components_gib"]
    assert s2 == {
        "base_weights": 23.872279,
        "trainer_opt_grad": 0.3,
        "rollout_adapter": 0.0,
        "kv_cache": 0.0,
        "indexer_topk": 0.0,
        "indexer_replay": 0.0,
        "routing_replay": 0.0,
        "activation_workspace_reserve": 8.0,
        "cuda_nccl_margin": 4.0,
    }
    s3 = reports["S3"]["dimensions"]["hbm"]["components_gib"]
    assert s3 == {
        "base_weights": 23.872279,
        "trainer_opt_grad": 0.3,
        "rollout_adapter": 0.03871,
        "kv_cache": 0.166992,
        "indexer_topk": 1.1875,
        "indexer_replay": 0.0,
        "routing_replay": 0.03125,
        "activation_workspace_reserve": 8.0,
        "cuda_nccl_margin": 4.0,
    }
    assert reports["S3"]["dimensions"]["hbm"]["topk_producer_sensitivity_gib"] == {
        "topk_slots_6": {"indexer_topk": 0.375, "indexer_replay": 0.0}
    }
    s4 = reports["S4"]["dimensions"]["hbm"]["components_gib"]
    assert s4["base_weights"] == 47.744557
    s5 = reports["S5"]["dimensions"]["hbm"]["components_gib"]
    assert s5["base_weights"] == 47.744557
    assert s5["kv_cache"] == 1.335938
    assert s5["indexer_topk"] == 9.5
    assert s5["indexer_replay"] == 9.5
    assert reports["S5"]["dimensions"]["hbm"]["topk_producer_sensitivity_gib"] == {
        "topk_slots_6": {"indexer_topk": 3.0, "indexer_replay": 3.0}
    }
    # S5 is only ~0.016 GiB below the 80.466 GiB safety limit and is tight.
    s5_total = reports["S5"]["dimensions"]["hbm"]["total_gib"]
    assert round(80.466 - s5_total, 3) == 0.016
    assert s5_total < 80.466


def test_dimensions_host_ram_storage_sync_and_notes():
    report = capacity.analyze_capacity("S3")
    dims = report["dimensions"]
    assert set(dims) == {"hbm", "host_ram", "storage", "sync"}
    host = dims["host_ram"]
    assert host == {
        "generator_peak_gib": 8.0,
        "cpu_base_backup_gib": 23.872,
        "replay_buffer_gib": None,
        "process_overhead_gib": None,
        "recommended_min_gib": 64.0,
        "requires_measurement": True,
        "basis": "shard<=2GiB streaming; native smoke may use --lora-base-cpu-backup",
    }
    storage = dims["storage"]
    assert storage == {
        "bf16_payload_gb": 25.633,
        "mxfp8_payload_gb": 15.063,
        "metadata_gb": 0.05,
        "total_payload_gb": 40.746,
        "recommended_free_gb": 100.0,
    }
    assert (
        round(storage["bf16_payload_gb"] + storage["mxfp8_payload_gb"] + storage["metadata_gb"], 3)
        == storage["total_payload_gb"]
    )
    sync = dims["sync"]
    assert sync == {
        "lora_tensors": 210,
        "lora_modules": 105,
        "lora_params": 20_782_080,
        "lora_payload_bytes": 41_564_160,
        "fp32_staging_bytes": 83_128_320,
        "measured_ms": None,
        "measured_bandwidth_gbs": None,
        "requires_measurement": True,
    }
    assert report["notes"]
    assert any("not H20 measurements" in note for note in report["notes"])
    assert any("indexer_replay=0" in note for note in report["notes"])
    assert any("int32 expert IDs" in note for note in report["notes"])
    # Scenario replay/activation blocks.
    scenario = report["scenario"]
    assert scenario["replay"] == {
        "responses": 16,
        "replay_tokens": 4096,
        "topk_slots": 19,
        "placement": "host_or_disk",
    }
    assert scenario["activation"]["reserve_gib"] == 8.0
    assert scenario["activation"]["measured"] is False
    assert "PENDING H20 measurement" in scenario["activation"]["assumption"]
    # mxfp8 fixture format changes base weights but keeps storage/sync dimensions.
    mxfp8 = capacity.analyze_capacity("S3", format="mxfp8")
    assert mxfp8["fixture"]["format"] == "mxfp8"
    assert mxfp8["dimensions"]["hbm"]["components_gib"]["base_weights"] == pytest.approx(
        15_063_054_724 / GIB, abs=1e-6
    )
    assert mxfp8["verdict"] == "fits"
    assert mxfp8["dimensions"]["storage"] == storage


def test_measured_override_and_requires_measurement():
    base = capacity.analyze_capacity("S3")
    assert base["measured"]["hbm_peak_gib"] is None
    measured_all = {
        "hbm_peak_gib": 50.0,
        "host_ram_peak_gib": 30.0,
        "sync_ms": 1.2,
        "sync_bandwidth_gbs": 40.0,
        "activation_workspace_gib": 6.0,
    }
    report = capacity.analyze_capacity("S3", measured=measured_all)
    assert report["requires_measurement"] is False
    assert report["missing_inputs"] == []
    assert report["verdict"] == "fits"
    assert report["dimensions"]["hbm"]["measured_peak_hbm_gib"] == 50.0
    assert report["dimensions"]["hbm"]["verdict_basis_gib"] == 50.0
    assert report["dimensions"]["hbm"]["requires_measurement"] is False
    assert report["dimensions"]["host_ram"]["measured_peak_gib"] == 30.0
    assert report["dimensions"]["host_ram"]["requires_measurement"] is False
    sync = report["dimensions"]["sync"]
    assert sync["measured_ms"] == 1.2
    assert sync["measured_bandwidth_gbs"] == 40.0
    assert sync["requires_measurement"] is False
    # Activation override replaces the assumed 8 GiB component.
    comps = report["dimensions"]["hbm"]["components_gib"]
    assert comps["activation_workspace_reserve"] == 6.0
    assert report["scenario"]["activation"]["measured"] is True
    assert report["dimensions"]["hbm"]["total_gib"] == pytest.approx(
        base["dimensions"]["hbm"]["total_gib"] - 2.0, abs=1e-6
    )
    # Measured HBM peak drives fits/tight/blocked regardless of analytic total.
    for peak, verdict in ((79.0, "fits"), (80.0, "tight"), (86.0, "blocked")):
        result = capacity.analyze_capacity("S3", measured={"hbm_peak_gib": peak})
        assert result["verdict"] == verdict
        assert result["missing_inputs"] == [
            "h20_measured_activation",
            "h20_measured_host_ram",
            "sync_timing",
        ]
        assert result["requires_measurement"] is True
        assert result["dimensions"]["hbm"]["verdict_basis_gib"] == peak
    # Measured HBM without the activation/workspace override is still pending.
    no_activation = capacity.analyze_capacity(
        "S3",
        measured={
            "hbm_peak_gib": 50.0,
            "host_ram_peak_gib": 30.0,
            "sync_ms": 1.2,
            "sync_bandwidth_gbs": 40.0,
        },
    )
    assert no_activation["requires_measurement"] is True
    assert no_activation["missing_inputs"] == ["h20_measured_activation"]
    assert no_activation["dimensions"]["hbm"]["requires_measurement"] is True
    assert no_activation["dimensions"]["host_ram"]["requires_measurement"] is False
    assert no_activation["dimensions"]["sync"]["requires_measurement"] is False
    assert no_activation["scenario"]["activation"]["measured"] is False
    assert "PENDING H20 measurement" in no_activation["scenario"]["activation"]["assumption"]
    assert any("h20_measured_activation" in note for note in no_activation["notes"])
    with pytest.raises(ValueError):
        capacity.analyze_capacity("S3", measured={"unknown": 1.0})
    with pytest.raises(ValueError):
        capacity.analyze_capacity("S3", measured={"hbm_peak_gib": -1.0})


def test_missing_and_invalid_scenarios_block_explicitly():
    partial = capacity.analyze_capacity({"kv_tokens": 8192})
    assert partial["verdict"] == "blocked"
    assert "scenario.base_copies missing" in partial["missing_inputs"]
    assert partial["blocking_issues"]
    assert "blocked by missing/invalid scenario inputs" in partial["notes"][-1]

    full = copy.deepcopy(capacity.SCENARIOS["S3"])
    full["kv_tokens"] = -1
    invalid = capacity.analyze_capacity(full)
    assert invalid["verdict"] == "blocked"
    assert any("scenario.kv_tokens invalid" in issue for issue in invalid["blocking_issues"])

    full = copy.deepcopy(capacity.SCENARIOS["S3"])
    full["replay_placement"] = "disk"
    invalid = capacity.analyze_capacity(full)
    assert invalid["verdict"] == "blocked"

    # Explicit analytic over-limit is blocked, not silently passed.
    huge = copy.deepcopy(capacity.SCENARIOS["S5"])
    huge["base_copies"] = 3
    over = capacity.analyze_capacity(huge)
    assert over["blocking_issues"] == []
    assert over["verdict"] == "blocked"
    assert over["dimensions"]["hbm"]["total_gib"] > 84.937

    with pytest.raises(ValueError):
        capacity.analyze_capacity("S9")
    with pytest.raises(ValueError):
        capacity.analyze_capacity("S3", format="fp8")
    with pytest.raises(ValueError):
        capacity.analyze_capacity("S3", device={"nominal_gb": 0})


def _pass_inputs():
    return {
        "hardware": {"gpu": "NVIDIA H20", "memory_gb": 96},
        "software": {"torch": "2.15.0", "cuda": "12.x"},
        "fixture_hashes": {"bf16_payload_sha256": "abc"},
        "checks": {"fixture_validate": True, "cpu_tests": True},
        "measured": {
            "peak_hbm_allocated_gib": 60.0,
            "peak_hbm_reserved_gib": 70.0,
            "host_peak_rss_gib": 20.0,
            "storage_used_gb": 100.0,
            "sync_ms": 1.0,
            "sync_bandwidth_gbs": 41.5,
            "oom": False,
            "swap": False,
        },
    }


def test_validation_report_pending_pass_blocked():
    pending = capacity.build_validation_report(scenario="S3")
    assert pending["schema"] == "rlkernel.glm54_fixture_validation.v1"
    assert pending["status"] == "pending"
    assert pending["status"] in {"pass", "pending", "blocked"}
    assert pending["headroom_gb"] is None
    assert pending["headroom_gib"] is None
    assert "hardware" in pending["missing_inputs"]
    assert "measured.peak_hbm_allocated_gib" in pending["missing_inputs"]
    assert pending["analytic"]["schema"] == capacity.CAPACITY_SCHEMA
    assert pending["scenario"]["device"]["safety_limit_gib"] == 80.466

    inputs = _pass_inputs()
    missing_measured = dict(inputs, measured={})
    partial = capacity.build_validation_report(scenario="S3", **missing_measured)
    assert partial["status"] == "pending"
    assert all(item.startswith("measured.") for item in partial["missing_inputs"])

    passed = capacity.build_validation_report(scenario="S3", **inputs)
    assert passed["status"] == "pass"
    assert passed["missing_inputs"] == []
    assert passed["blocking_reasons"] == []
    expected_headroom_gib = round(96e9 / GIB * 0.9 - 70.0, 3)
    assert passed["headroom_gib"] == expected_headroom_gib
    assert passed["headroom_gb"] > 0
    assert passed["analytic"]["verdict"] == "fits"
    assert passed["measured"]["peak_hbm_reserved_gib"] == 70.0

    high_peak = copy.deepcopy(inputs)
    high_peak["measured"]["peak_hbm_reserved_gib"] = 85.0
    blocked = capacity.build_validation_report(scenario="S3", **high_peak)
    assert blocked["status"] == "blocked"
    assert any("exceeds_safety_limit" in reason for reason in blocked["blocking_reasons"])
    assert blocked["headroom_gib"] < 0
    assert blocked["headroom_gb"] < 0

    oom = copy.deepcopy(inputs)
    oom["measured"]["oom"] = True
    assert capacity.build_validation_report(scenario="S3", **oom)["status"] == "blocked"
    swap = copy.deepcopy(inputs)
    swap["measured"]["swap"] = True
    assert capacity.build_validation_report(scenario="S3", **swap)["status"] == "blocked"
    failed_check = copy.deepcopy(inputs)
    failed_check["checks"] = {"fixture_validate": False}
    result = capacity.build_validation_report(scenario="S3", **failed_check)
    assert result["status"] == "blocked"
    assert "check_failed:fixture_validate" in result["blocking_reasons"]
    # Pass criterion uses the worst of allocated/reserved.
    worst = copy.deepcopy(inputs)
    worst["measured"]["peak_hbm_allocated_gib"] = 60.0
    worst["measured"]["peak_hbm_reserved_gib"] = 81.0
    assert capacity.build_validation_report(scenario="S3", **worst)["status"] == "blocked"
    with pytest.raises(ValueError):
        capacity.build_validation_report(scenario="S3", measured={"bogus": 1})


def test_validation_report_propagates_blocked_analytic():
    inputs = _pass_inputs()
    bad = capacity.analyze_capacity({"kv_tokens": 8192})
    assert bad["verdict"] == "blocked"
    report = capacity.build_validation_report(analytic=bad, **inputs)
    assert report["status"] == "blocked"
    assert "analytic_verdict_blocked" in report["blocking_reasons"]
    assert any(reason.startswith("analytic:scenario.") for reason in report["blocking_reasons"])
    assert any(item.startswith("scenario.") for item in report["missing_inputs"])
    assert report["analytic"]["verdict"] == "blocked"
    # Analytic over-limit with no blocking_issues still blocks.
    over = capacity.analyze_capacity("S5", measured={"hbm_peak_gib": 90.0})
    assert over["verdict"] == "blocked"
    assert over["blocking_issues"] == []
    report2 = capacity.build_validation_report(analytic=over, **inputs)
    assert report2["status"] == "blocked"
    assert "analytic_verdict_blocked" in report2["blocking_reasons"]


def test_generator_peak_estimate_fits_host_ram_budget():
    for fmt in ("bf16", "mxfp8"):
        cfg = fixture.fixture_config(format=fmt)
        peak_gib = fixture.estimated_synthetic_peak_gib(cfg, fmt)
        assert 0.0 < peak_gib < 8.0
        # The 1.9 GB embed/lm_head FP32 source plus BF16 output dominates (~5.3 GiB).
        assert peak_gib < 6.5
        report = capacity.analyze_capacity("S3", format=fmt)
        assert report["dimensions"]["host_ram"]["generator_peak_gib"] == 8.0
        assert any("estimated synthetic tensor peak" in note for note in report["notes"])
    tiny_cfg = fixture.fixture_config(format="bf16", tiny=True)
    assert 0.0 < fixture.estimated_synthetic_peak_gib(tiny_cfg, "bf16") < 0.1


def test_budget_cli_json_and_stability(capsys):
    assert capacity.main(["--scenario", "S3", "--format", "bf16", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == capacity.analyze_capacity("S3")
    assert out["verdict"] == "fits"
    assert capacity.main(["--scenario", "all", "--json"]) == 0
    suite = json.loads(capsys.readouterr().out)
    assert suite["schema"] == capacity.CAPACITY_SUITE_SCHEMA
    assert set(suite["reports"]) == {"S2", "S3", "S4", "S5"}
    assert suite["reports"]["S5"]["verdict"] == "tight"
    assert capacity.main(["--scenario", "S3"]) == 0
    human = capsys.readouterr().out
    assert "S3 bf16" in human
    assert "fits" in human
    measured_json = json.dumps({"hbm_peak_gib": 86.0})
    assert capacity.main(["--scenario", "S3", "--json", "--measured-json", measured_json]) == 0
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["verdict"] == "blocked"
    # Deterministic serialization.
    a = json.dumps(capacity.analyze_capacity("S3"), sort_keys=True)
    b = json.dumps(capacity.analyze_capacity("S3"), sort_keys=True)
    assert a == b
    assert math.isfinite(capacity.analyze_capacity("S5")["dimensions"]["hbm"]["total_gib"])


def test_device_input_validation_and_provenance_validation():
    with pytest.raises(ValueError, match="nominal_gb"):
        capacity.analyze_capacity("S3", device={"nominal_gb": True})
    with pytest.raises(ValueError, match="safety_fraction"):
        capacity.analyze_capacity("S3", device={"safety_fraction": True})
    with pytest.raises(ValueError, match="nominal_gb"):
        capacity.analyze_capacity("S3", device={"nominal_gb": "96"})
    with pytest.raises(ValueError, match="safety_fraction"):
        capacity.analyze_capacity("S3", device={"safety_fraction": "0.9"})
    with pytest.raises(ValueError, match="provenance"):
        capacity.analyze_capacity("S3", provenance="official")
    with pytest.raises(ValueError, match="seed"):
        capacity.analyze_capacity("S3", seed=True)
    sliced = capacity.analyze_capacity("S3", provenance="sliced", seed=7)
    assert sliced["fixture"]["provenance"] == "sliced"
    assert sliced["fixture"]["seed"] is None
    synthetic = capacity.analyze_capacity("S3", provenance="synthetic", seed=7)
    assert synthetic["fixture"]["seed"] == 7


def test_validation_report_requires_complete_boolean_checks():
    assert capacity.REQUIRED_VALIDATION_CHECKS == ("cpu_tests", "fixture_validate")
    inputs = _pass_inputs()

    partial = copy.deepcopy(inputs)
    partial["checks"] = {"cpu_tests": True}
    report = capacity.build_validation_report(scenario="S3", **partial)
    assert report["status"] == "pending"
    assert "checks.fixture_validate" in report["missing_inputs"]
    assert report["blocking_reasons"] == []

    partial = copy.deepcopy(inputs)
    partial["checks"] = {"fixture_validate": True}
    report = capacity.build_validation_report(scenario="S3", **partial)
    assert report["status"] == "pending"
    assert "checks.cpu_tests" in report["missing_inputs"]

    empty = copy.deepcopy(inputs)
    empty["checks"] = {}
    report = capacity.build_validation_report(scenario="S3", **empty)
    assert report["status"] == "pending"
    assert "checks" in report["missing_inputs"]

    for bad_value in ("false", "true", 1, 0, None, [True]):
        invalid = copy.deepcopy(inputs)
        invalid["checks"] = {"cpu_tests": bad_value, "fixture_validate": True}
        with pytest.raises(ValueError, match="checks.cpu_tests must be a boolean"):
            capacity.build_validation_report(scenario="S3", **invalid)

    failed = copy.deepcopy(inputs)
    failed["checks"] = {"fixture_validate": False}
    report = capacity.build_validation_report(scenario="S3", **failed)
    assert report["status"] == "blocked"
    assert "check_failed:fixture_validate" in report["blocking_reasons"]
    # Blocked takes priority over the missing required check key.
    assert "checks.cpu_tests" in report["missing_inputs"]

    both_failed = copy.deepcopy(inputs)
    both_failed["checks"] = {"fixture_validate": False, "cpu_tests": False}
    report = capacity.build_validation_report(scenario="S3", **both_failed)
    assert report["status"] == "blocked"
    assert "check_failed:fixture_validate" in report["blocking_reasons"]
    assert "check_failed:cpu_tests" in report["blocking_reasons"]

    extra_ok = copy.deepcopy(inputs)
    extra_ok["checks"] = {"cpu_tests": True, "fixture_validate": True, "manifest": True}
    assert capacity.build_validation_report(scenario="S3", **extra_ok)["status"] == "pass"


def test_budget_cli_rejects_scenario_all_with_measured_json(capsys):
    measured_json = json.dumps({"hbm_peak_gib": 50.0})
    with pytest.raises(SystemExit) as excinfo:
        capacity.main(["--scenario", "all", "--json", "--measured-json", measured_json])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot be combined with --scenario all" in captured.err
    # The rejected form would otherwise have overridden S5 (tight -> fits).
    assert capacity.analyze_capacity("S5")["verdict"] == "tight"
    assert capacity.analyze_capacity("S5", measured={"hbm_peak_gib": 50.0})["verdict"] == "fits"
    with pytest.raises(SystemExit) as excinfo:
        capacity.run_budget_cli(["--scenario", "S3", "--measured-json", "not-json"])
    assert excinfo.value.code == 2
    assert "not valid JSON" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        capacity.run_budget_cli(["--scenario", "S3", "--measured-json", "[1, 2]"])
    assert excinfo.value.code == 2
    assert "must be a JSON object" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        capacity.main(["--scenario", "S3", "--measured-json", '{"hbm_peak_gib": "x"}'])
    assert excinfo.value.code == 2
    # Single scenario measured overrides still work, including human output.
    assert (
        capacity.main(["--scenario", "S3", "--measured-json", json.dumps({"hbm_peak_gib": 86.0})])
        == 0
    )
    human = capsys.readouterr().out
    assert "analytic_total" in human
    assert "measured_peak_hbm_gib=86.000" in human
    assert "blocked" in human
