# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-33 Ulysses SP SP1-equivalence harness tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import rl_engine.validation.distributed.ulysses_sp as v
from rl_engine.models.qwen4.ulysses_sp import Qwen4QSASPLayout

pytestmark = pytest.mark.ws2

# Explicit CPU environment allowlist mirrored in reports/experiments/qw4-33-ulysses-sp.md.
MEASURED_CPU_FINGERPRINTS = (
    {
        "torch_version": "2.15.0+cpu",
        "platform": "linux",
        "cpu_capability": "AVX512",
        "byteorder": "little",
    },
    {
        "torch_version": "2.15.0+cpu",
        "platform": "linux",
        "cpu_capability": "AVX2",
        "byteorder": "little",
    },
)


def _fingerprint_allowed(report: dict) -> bool:
    env = report["environment"]
    key = {
        "torch_version": env["torch_version"],
        "platform": env["platform"],
        "cpu_capability": env["cpu_capability"],
        "byteorder": env["byteorder"],
    }
    return key in MEASURED_CPU_FINGERPRINTS


def _assert_schema(report: dict) -> None:
    assert report["schema_version"] == "qw4_33_ulysses_sp_equivalence/v1"
    assert report["exchange_execution"] == "in_process_simulation"
    assert "exchange_simulated_in_process_no_collective_ran" in report["notes"]
    assert set(report) == {
        "schema_version",
        "op",
        "claim_scope",
        "exchange_execution",
        "topology",
        "run_params",
        "environment",
        "fixture",
        "self_checks",
        "checks",
        "diagnostic",
        "indexer_sp_policy",
        "status",
        "notes",
    }
    env = report["environment"]
    for key in (
        "torch_version",
        "python_version",
        "platform",
        "cpu_capability",
        "byteorder",
        "env_aten_cpu_capability",
        "ambient_torch_num_threads",
        "execution_torch_num_threads",
    ):
        assert key in env
    assert env["execution_torch_num_threads"] == 1
    assert report["status"] in ("passed", "failed")
    assert report["self_checks"]
    for name, check in report["checks"].items():
        assert name
        assert check["status"] in ("passed", "failed", "empty")
        assert isinstance(check["expected_shape"], list) and isinstance(
            check["observed_shape"], list
        )
        assert isinstance(check["expected_dtype"], str) and isinstance(check["observed_dtype"], str)
    json.dumps(report)
    json.loads(json.dumps(report))


# ---------------------------------------------------------------------------
# QSA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sp_size", [1, 2])
def test_qsa_harness_reports_and_schema(sp_size: int):
    report = v.run_qwen4_qsa_sp_equivalence(
        sp_size=sp_size, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    _assert_schema(report)
    assert report["op"] == "qsa"
    assert report["claim_scope"] == (
        "qsa_dense_causal_reference" if sp_size == 1 else "qsa_dense_causal_exchange_proxy"
    )
    assert report["indexer_sp_policy"] == (
        "not_applicable" if sp_size == 1 else "unsupported_pending_qw4_22_23"
    )
    assert report["self_checks"]["qsa_oracle"]["status"] == "passed"
    assert len(report["fixture"]["sha256"]) == 64
    assert "r0.step1.control.ownership.input.q" in report["checks"]
    assert "r0.step1.output.head_sharded" in report["checks"]
    assert "r0.step1.output.sequence_shard" in report["checks"]
    if _fingerprint_allowed(report):
        assert report["status"] == "passed" and report["diagnostic"] is None
    else:
        assert report["self_checks"]["qsa_oracle"]["status"] == "passed"
        for check_name, check in report["checks"].items():
            if ".control." in check_name:
                assert check["status"] in ("passed", "empty"), (check_name, check)
        if report["status"] == "failed":
            assert report["diagnostic"] and report["diagnostic"]["status"] == "unexpected_drift"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qsa_activation_dtypes_uneven_and_zero_shards(dtype: torch.dtype):
    uneven = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2,
        shard_lengths=(5, 3),
        document_lengths=(4, 4),
        activation_dtype=dtype,
        seed=34,
    )
    _assert_schema(uneven)
    assert uneven["run_params"]["shard_lengths"] == [5, 3]
    assert uneven["self_checks"]["qsa_oracle"]["status"] == "passed"
    for check_name, check in uneven["checks"].items():
        if ".control." in check_name:
            assert check["status"] in ("passed", "empty"), (check_name, check)
    if _fingerprint_allowed(uneven):
        assert uneven["status"] == "passed"
    else:
        for check_name, check in uneven["checks"].items():
            if check_name.endswith(".output.sequence_shard") and check["status"] == "failed":
                assert uneven["diagnostic"]["status"] == "unexpected_drift"
    zero = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2,
        shard_lengths=(0, 8),
        document_lengths=(4, 4),
        activation_dtype=torch.float32,
        seed=34,
    )
    _assert_schema(zero)
    assert zero["checks"]["r0.step1.control.ownership.input.q"]["status"] == "empty"
    assert zero["checks"]["r0.step1.output.sequence_shard"]["status"] == "empty"
    assert zero["self_checks"]["qsa_oracle"]["status"] == "passed"
    for check_name, check in zero["checks"].items():
        if ".control." in check_name:
            assert check["status"] in ("passed", "empty")
    if _fingerprint_allowed(zero):
        assert zero["status"] == "passed"


def test_qsa_fail_closed_unexpected_drift_and_control_failure(monkeypatch):
    original_ref = v.qsa_geometry_reference_attention

    def drifting_ref(q, k, vv, *, document_lengths, causal=True, scale=None, output_dtype=None):
        out, lse = original_ref(
            q,
            k,
            vv,
            document_lengths=document_lengths,
            causal=causal,
            scale=scale,
            output_dtype=output_dtype,
        )
        if q.shape[1] == 8:  # SP2 local geometry only; SP1 canonical is unperturbed.
            out = out + 0.05
        return out, lse

    monkeypatch.setattr(v, "qsa_geometry_reference_attention", drifting_ref)
    drifted = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    assert drifted["status"] == "failed"
    assert drifted["diagnostic"]["status"] == "unexpected_drift"
    assert "qsa_head_slice_invariance_not_established_on_dispatch" in drifted["notes"]
    assert set(drifted["diagnostic"]["ranks"]) == {"r0", "r1"}
    assert all(k.startswith("r") for k in drifted["diagnostic"]["ranks"])
    monkeypatch.undo()

    # Restore bug fails the exchange round-trip control and is a control failure.
    original_restore = Qwen4QSASPLayout.simulate_to_sequence_sharded

    def broken_restore(self, per_rank_outputs):
        outputs = original_restore(self, per_rank_outputs)
        return [t + 1.0 for t in outputs]

    monkeypatch.setattr(Qwen4QSASPLayout, "simulate_to_sequence_sharded", broken_restore)
    restored = v.run_qwen4_qsa_sp_equivalence(
        sp_size=2, document_lengths=(4, 4), activation_dtype=torch.float32, seed=34
    )
    assert restored["status"] == "failed"
    assert restored["diagnostic"]["status"] == "control_failure"
    assert restored["checks"]["r0.step1.control.exchange_roundtrip.output"]["status"] == "failed"


def test_qsa_validation_and_reference_helper_errors():
    for kwargs in (
        {"sp_size": 3},
        {"sp_size": True},
        {"document_lengths": ()},
        {"document_lengths": (0, 4)},
        {"document_lengths": (2049, 1)},
        {"document_lengths": (2048, 2048)},
        {"shard_lengths": (3, 3), "document_lengths": (4, 4)},
        {"shard_lengths": (8,), "document_lengths": (4, 4)},
        {"activation_dtype": torch.float64},
        {"seed": -1},
        {"seed": 2**63},
        {"document_lengths": "44"},
    ):
        args = {"sp_size": 2, "document_lengths": (4, 4)}
        args.update(kwargs)
        with pytest.raises(v.UlyssesSPError):
            v.run_qwen4_qsa_sp_equivalence(**args)
    q = torch.randn(4, 4, 8)
    k = torch.randn(4, 2, 8)
    vv = torch.randn(4, 2, 8)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=(2, 2), causal=1)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=(2, 2), scale=0)
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            q, k, vv, document_lengths=(2, 2), output_dtype=torch.float64
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k, vv, document_lengths=())
    # mixed dtype
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(q, k.bfloat16(), vv, document_lengths=(2, 2))
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            q.to("meta"), k.to("meta"), vv.to("meta"), document_lengths=(2, 2)
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            torch.randn(4, 4, 8),
            torch.randn(4, 3, 8),
            torch.randn(4, 3, 8),
            document_lengths=(2, 2),
        )
    with pytest.raises(v.UlyssesSPError):
        v.qsa_geometry_reference_attention(
            torch.randn(4, 4, 8),
            torch.randn(4, 2, 8).to("meta"),
            torch.randn(4, 2, 8),
            document_lengths=(2, 2),
        )
    # Deterministic fixture hash across identical runs.
    a = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=34)
    b = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=34)
    assert a["fixture"]["sha256"] == b["fixture"]["sha256"]
    c = v.run_qwen4_qsa_sp_equivalence(sp_size=1, document_lengths=(2, 2), seed=35)
    assert a["fixture"]["sha256"] != c["fixture"]["sha256"]


# ---------------------------------------------------------------------------
# GDN
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gdn_sp1_baseline():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=1,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )


@pytest.fixture(scope="module")
def gdn_sp2_baseline():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
    )


@pytest.fixture(scope="module")
def gdn_sp4_zero_bf16_channel_order():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=4,
        shard_lengths=(0, 2, 0, 2),
        sequence_lengths=(2, 2),
        activation_dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        seed=33,
        norm_weight_per_head=True,
        channel_order=("v", "q", "k"),
    )


@pytest.fixture(scope="module")
def gdn_sp2_steps2():
    return v.run_qwen4_gdn_sp_equivalence(
        sp_size=2,
        sequence_lengths=(1, 1),
        activation_dtype=torch.float32,
        state_dtype=torch.float32,
        seed=33,
        steps=2,
    )


def test_gdn_oracle_self_check_and_fixtures():
    oracle = v._gdn_oracle_self_check()
    assert oracle["status"] == "passed"
    expected_cases = {
        "one_token_ratio2",
        "one_token_ratio3",
        "two_token_fp32_state",
        "two_token_bf16_state",
        "packed_multislot_k40_fp32",
        "qk_l2norm_kv_fp32",
        "softplus_threshold_fp32",
        "actual_geometry_one_token_fp32",
        "actual_geometry_two_token_fp32",
        "batched_one_token_ratio2",
        "batched_two_token_fp32_state",
    }
    assert set(oracle["cases"]) == expected_cases
    for name, case in oracle["cases"].items():
        assert case["status"] == "passed"
        assert set(case["tensors"]) == {"output", "state"}
        assert "fixture" in case and "seed" in case["fixture"]
        for entry in case["tensors"].values():
            assert entry["passed"] is True
            assert entry["comparison"] in {"raw_bit", "within_tolerance"}
    disc = oracle["discriminators"]["rounding_discriminator"]
    assert disc["status"] == "passed" and disc["observed"] is True
    bf_state = oracle["cases"]["two_token_bf16_state"]["tensors"]["state"]
    assert bf_state["comparison"] == "raw_bit"
    json.dumps(oracle)


def test_gdn_harness_reports_schema_and_checks(gdn_sp1_baseline, gdn_sp2_baseline):
    for report, sp in ((gdn_sp1_baseline, 1), (gdn_sp2_baseline, 2)):
        _assert_schema(report)
        assert report["op"] == "gdn"
        assert report["claim_scope"] == (
            "gdn_recurrence_reference" if sp == 1 else "gdn_recurrence_exchange_proxy"
        )
        assert report["indexer_sp_policy"] is None
        assert report["self_checks"]["gdn_oracle"]["status"] == "passed"
        assert len(report["fixture"]["step_hashes"]) == 1
        assert len(report["fixture"]["step_hashes"][0]["sha256"]) == 64
        assert report["diagnostic"]["oracle"]["status"] == "passed"
        assert "step1" in report["diagnostic"]
        assert "r0.step1.control.ownership.A_log" in report["checks"]
        assert "r0.step1.control.ownership.conv_state.dim_first" in report["checks"]
        assert "r0.step1.control.ownership.conv_state_bf16.dim_first" in report["checks"]
        assert "r0.step1.control.ownership.norm_weight" in report["checks"]
        assert "r0.step1.control.exchange_roundtrip.output" in report["checks"]
        assert "r0.step1.output.sequence_shard" in report["checks"]
        assert "r0.step1.control.no_exchange_output" in report["checks"]
        if _fingerprint_allowed(report):
            assert report["status"] == "passed", [
                k for k, c in report["checks"].items() if c["status"] == "failed"
            ]
        # GDN report status comes only from checks/self_checks; diagnostic is non-gating.
        assert report["status"] == (
            "passed"
            if all(c["status"] in ("passed", "empty") for c in report["checks"].values())
            and report["self_checks"]["gdn_oracle"]["status"] == "passed"
            else "failed"
        )


def test_gdn_sp4_zero_bf16_and_channel_order(gdn_sp4_zero_bf16_channel_order):
    report = gdn_sp4_zero_bf16_channel_order
    _assert_schema(report)
    assert report["run_params"]["shard_lengths"] == [0, 2, 0, 2]
    assert report["run_params"]["channel_order"] == ["v", "q", "k"]
    assert report["run_params"]["norm_weight_per_head"] is True
    assert report["fixture"]["channel_order"] == ["v", "q", "k"]
    assert report["checks"]["r0.step1.control.ownership.input.q"]["status"] == "empty"
    assert report["checks"]["r2.step1.control.ownership.input.q"]["status"] == "empty"
    assert report["checks"]["r1.step1.output.sequence_shard"]["status"] != "failed"
    failed = [k for k, c in report["checks"].items() if c["status"] == "failed"]
    assert not failed
    if _fingerprint_allowed(report):
        assert report["status"] == "passed"


def test_gdn_multistep_state_mapping(gdn_sp2_steps2):
    report = gdn_sp2_steps2
    _assert_schema(report)
    assert "step1" in report["diagnostic"] and "step2" in report["diagnostic"]
    assert len(report["fixture"]["step_hashes"]) == 2
    assert report["fixture"]["step_hashes"][1]["input_seed"] == 33 + 1000 + 1
    assert "r0.step2.state.head_sharded" in report["checks"]
    assert "r1.step2.control.no_exchange_state" in report["checks"]
    assert "r0.step1.control.ownership.A_log" in report["checks"]
    assert "r0.step2.control.ownership.A_log" not in report["checks"]
    failed = [k for k, c in report["checks"].items() if c["status"] == "failed"]
    assert not failed
    if _fingerprint_allowed(report):
        assert report["status"] == "passed"


def test_gdn_validation_caps_and_errors():
    for kwargs in (
        {"sp_size": 3},
        {"sp_size": True},
        {"sequence_lengths": ()},
        {"sequence_lengths": (0, 2)},
        {"sequence_lengths": (1025,)},
        {"sequence_lengths": (1,) * 33},
        {"steps": 17},
        {"steps": 0},
        {"steps": True},
        {"seed": -1},
        {"seed": 2**63},
        {"norm_weight_per_head": 1},
        {"channel_order": ("q", "k")},
        {"channel_order": "qkv"},
        {"channel_order": b"qkv"},
        {"activation_dtype": torch.float64},
        {"state_dtype": torch.float16},
        {"sequence_lengths": (3,), "sp_size": 2},
    ):
        args = {"sp_size": 1, "sequence_lengths": (1, 1), "steps": 1}
        args.update(kwargs)
        with pytest.raises(v.UlyssesSPError):
            v.run_qwen4_gdn_sp_equivalence(**args)
    # Reference validation errors, including meta tensors.
    fx = v._seed37_fixture()
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"].to("meta"),
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_batched_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=0.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=3,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"],
            fx["a"],
            fx["b"],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            fx["cu_seqlens"],
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=1,  # type: ignore[arg-type]
        )
    with pytest.raises(v.UlyssesSPError):
        v.gdn_per_head_reference(
            fx["mixed_qkv"][:0],
            fx["a"][:0],
            fx["b"][:0],
            fx["A_log"],
            fx["dt_bias"],
            fx["state"],
            fx["indices"],
            torch.tensor([0], dtype=torch.int32),
            num_k_heads=2,
            num_v_heads=4,
            key_dim=2,
            value_dim=2,
            scale=1.0,
            use_qk_l2norm=False,
        )


# ---------------------------------------------------------------------------
# Suite manifest
# ---------------------------------------------------------------------------


def test_suite_manifest_loader_consumer_and_invalid_manifests(tmp_path):
    manifest_path = Path("configs/suites/ws2/qw4-33-ulysses-sp.json")
    manifest = v.load_qwen4_ws2_suite(str(manifest_path))
    assert manifest["schema_version"] == "ws2_suite/v1"
    for target in manifest["pytest_targets"]:
        assert Path(target).exists(), target
    assert {case["name"] for case in manifest["cases"]} == {
        "qsa_sp1",
        "qsa_sp2",
        "gdn_sp1",
        "gdn_sp2",
    }
    reports = v.run_qwen4_ws2_suite(manifest)
    assert set(reports) == {"qsa_sp1", "qsa_sp2", "gdn_sp1", "gdn_sp2"}
    for name, report in reports.items():
        _assert_schema(report)
        if _fingerprint_allowed(report):
            assert report["status"] == "passed", (
                name,
                [k for k, c in report["checks"].items() if c["status"] == "failed"],
            )
        else:
            # Unvalidated dispatch: capability-independent checks/self-checks must pass.
            assert (
                report["self_checks"]["qsa_oracle" if report["op"] == "qsa" else "gdn_oracle"][
                    "status"
                ]
                == "passed"
            )
            for check_name, check in report["checks"].items():
                if ".control." in check_name:
                    assert check["status"] in ("passed", "empty"), (name, check_name)
            if report["op"] == "gdn":
                assert report["status"] == "passed", (
                    name,
                    [k for k, c in report["checks"].items() if c["status"] == "failed"],
                )
            elif report["status"] == "failed":
                assert report["diagnostic"]["status"] == "unexpected_drift"
                assert "qsa_head_slice_invariance_not_established_on_dispatch" in report["notes"]
                for check_name, check in report["checks"].items():
                    if check["status"] == "failed":
                        assert check_name.endswith(
                            (".output.head_sharded", ".lse.head_sharded", ".output.sequence_shard")
                        ), (name, check_name)
                assert any(
                    report["checks"].get(f"r{r}.step1.output.head_sharded", {}).get("status")
                    == "failed"
                    or report["checks"].get(f"r{r}.step1.lse.head_sharded", {}).get("status")
                    == "failed"
                    for r in range(report["topology"]["sp_size"])
                )
    # Negative manifest loading cases.
    base = json.loads(manifest_path.read_text())
    bad_cases = []
    for mutate in (
        lambda d: d.update(schema_version="bad"),
        lambda d: d.update(extra=1),
        lambda d: d["cases"][0].update(runner="unknown"),
        lambda d: d["cases"][0]["kwargs"].pop("sp_size"),
        lambda d: d["cases"][0]["kwargs"].update(unknown_kw=1),
        lambda d: d["cases"].append(dict(d["cases"][0])),
        lambda d: d["cases"][0]["kwargs"].update(document_lengths="22"),
        lambda d: d["cases"][0]["kwargs"].update(activation_dtype="float64"),
    ):
        data = json.loads(json.dumps(base))
        mutate(data)
        path = tmp_path / f"bad_{len(bad_cases)}.json"
        path.write_text(json.dumps(data))
        bad_cases.append(path)
    for path in bad_cases:
        with pytest.raises(v.UlyssesSPError):
            v.load_qwen4_ws2_suite(str(path))
    with pytest.raises(v.UlyssesSPError):
        v.load_qwen4_ws2_suite(str(tmp_path / "missing.json"))
