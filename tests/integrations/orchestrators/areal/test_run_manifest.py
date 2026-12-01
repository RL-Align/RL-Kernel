# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the AReaL run manifest and dispatch audit."""

import json

import pytest

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.orchestrators.areal.manifest import (
    build_run_manifest,
    main,
    write_run_manifest,
)
from rl_engine.runtime.plan import IntegrationPlan

pytestmark = pytest.mark.unit


@pytest.fixture
def run_metadata():
    return {
        "configuration": {
            "schema_version": 1,
            "mode": "relaxed",
            "preset": "example",
            "groups": {"attention": "rl_kernel", "ffn": "native", "logp": "native"},
            "overrides": {},
            "validated": True,
            "integration_plan": IntegrationPlan.from_case_ids(attention="R/R").to_dict(),
            "bitwise_verification": "unverified",
        },
        "versions": {"areal": "example-revision"},
        "layout": {"training": {"tp": 4}, "rollout": {"tp": 4}},
    }


def with_selection(metadata, plan, **selection):
    return {
        **metadata,
        "configuration": {
            **metadata["configuration"],
            "integration_plan": plan.to_dict(),
            **selection,
        },
    }


def worker(target, backend, *, provenance=None, fallbacks=None):
    return {
        "framework": "megatron" if target == "training" else "vllm",
        "target": target,
        "installed_hooks": {"attention": "attention-hook"},
        "operators": {
            "attention": {
                "implementation": "rl_kernel",
                "backend_id": backend,
                "call_count": 2,
                "provenance": provenance or {},
            },
        },
        "fallbacks": fallbacks or [],
    }


def test_manifest_preserves_plan_and_worker_backend_evidence(run_metadata, tmp_path):
    manifest = build_run_manifest(
        **run_metadata,
        readbacks={
            "vllm-rollout-3.json": worker("rollout", "cuda.attention.v2"),
            "vllm-rollout-2.json": worker(
                "rollout",
                "rlkernel.attention",
                provenance={
                    "result": {
                        "actual_backend": "native.flash",
                        "fallback": True,
                        "fallback_reason": "unsupported input shape",
                    }
                },
                fallbacks=[{"module": "attention", "reason": "unsupported input shape"}],
            ),
            "megatron-training-1.json": worker("training", "cuda.attention.v1"),
        },
    )

    dispatch = manifest["dispatch"]
    training, fallback, other_rollout = dispatch["workers"]
    assert manifest["schema_version"] == 1
    assert manifest["configuration"] == run_metadata["configuration"]
    assert manifest["versions"] == run_metadata["versions"]
    assert manifest["layout"] == run_metadata["layout"]
    assert dispatch["missing_targets"] == []
    assert training["operators"]["attention"]["observed_backends"] == [
        {"backend": "cuda.attention.v1", "phase": "train"}
    ]
    assert fallback["source"] == "vllm-rollout-2.json"
    assert fallback["target"] == "rollout"
    assert fallback["operators"]["attention"]["requested_implementation"] == "rl_kernel"
    assert fallback["operators"]["attention"]["observed_backends"] == [
        {"backend": "native.flash", "phase": None}
    ]
    assert fallback["fallbacks"] == [{"module": "attention", "reason": "unsupported input shape"}]
    assert other_rollout["operators"]["attention"]["observed_backends"] == [
        {"backend": "cuda.attention.v2", "phase": None}
    ]

    path = write_run_manifest(tmp_path, manifest)
    assert path.name == "run_manifest.json"
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    manifest["configuration"]["validated"] = False
    write_run_manifest(tmp_path, manifest)
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_reports_hooks_without_execution_and_missing_targets(run_metadata):
    training = worker("training", "cuda.attention")
    training["operators"]["attention"]["call_count"] = 0
    training["profile_calls"] = {"attention": 3}

    manifest = build_run_manifest(
        **run_metadata,
        readbacks={"megatron-training-1.json": training},
    )

    dispatch = manifest["dispatch"]
    assert dispatch["missing_targets"] == ["rollout", "training"]
    assert dispatch["workers"][0]["operators"] == {}
    assert dispatch["workers"][0]["missing_hooks"] == []
    assert dispatch["workers"][0]["missing_execution"] == ["attention"]


def test_manifest_marks_custom_overrides_unvalidated(run_metadata):
    manifest = build_run_manifest(
        **with_selection(
            run_metadata, IntegrationPlan.from_case_ids(), overrides={"attention": "native"}
        ),
        readbacks={},
    )

    assert manifest["configuration"]["overrides"] == {"attention": "native"}
    assert manifest["configuration"]["validated"] is False
    assert run_metadata["configuration"]["validated"] is True


def test_manifest_accepts_prototype_rope_readback(run_metadata):
    manifest = build_run_manifest(
        **run_metadata,
        readbacks={
            "cuda-rope-rollout-2.json": {
                "backend_id": "rlkernel.cuda.rope_sm90",
                "first_call": True,
                "module": "rope",
                "role": "rollout",
            }
        },
    )

    dispatch = manifest["dispatch"]
    assert dispatch["missing_targets"] == ["training"]
    assert dispatch["workers"][0]["target"] == "rollout"
    assert dispatch["workers"][0]["missing_hooks"] == []
    assert dispatch["workers"][0]["missing_execution"] == []
    assert dispatch["workers"][0]["operators"]["rope"]["observed_backends"] == [
        {"backend": "rlkernel.cuda.rope_sm90", "phase": None}
    ]


def test_manifest_detects_missing_hooks_for_requested_operators(run_metadata):
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")

    def attention():
        pass

    readbacks = {}
    for target, framework in (("training", "megatron"), ("rollout", "vllm")):
        integration = FrameworkOperatorIntegration(
            framework=framework,
            target=target,
            plan=plan,
            rl_kernel_operators={"attention": attention},
        )
        integration.record_installed_hook("attention", "attention-hook")
        integration.record_execution(
            "attention", attention, execution_provenance={"actual_backend": "cuda.attention"}
        )
        readbacks[framework] = integration.readback()

    manifest = build_run_manifest(**with_selection(run_metadata, plan), readbacks=readbacks)

    assert manifest["dispatch"]["missing_targets"] == []
    for entry in manifest["dispatch"]["workers"]:
        assert entry["missing_hooks"] == ["logp"]
        assert entry["missing_execution"] == ["logp"]


def test_manifest_summarizes_fallback_from_native_execution_provenance(run_metadata):
    plan = IntegrationPlan.from_case_ids()
    integration = FrameworkOperatorIntegration(
        framework="vllm", target="rollout", plan=plan, rl_kernel_operators={}
    )

    def native():
        pass

    integration.record_execution(
        "attention",
        native,
        execution_provenance={
            "details": [
                {"split_kv_fallback": True, "fallback_reason": "native split-KV unavailable"}
            ]
        },
    )
    readback = integration.readback()
    assert readback["fallbacks"] == []
    manifest = build_run_manifest(
        **with_selection(run_metadata, plan), readbacks={"vllm": readback}
    )

    assert manifest["dispatch"]["workers"][0]["fallbacks"] == [
        {"module": "attention", "reason": "native split-KV unavailable"}
    ]


@pytest.mark.parametrize(
    ("case_id", "route_id"),
    [("P/P", "vllm.production.ffn"), ("R/R", "rlkernel.ffn.unidentified")],
)
def test_manifest_keeps_route_id_when_backend_is_unknown(run_metadata, case_id, route_id):
    plan = IntegrationPlan.from_case_ids(ffn=case_id)

    def ffn():
        pass

    integration = FrameworkOperatorIntegration(
        framework="vllm", target="rollout", plan=plan, rl_kernel_operators={"ffn": ffn}
    )
    integration.record_installed_hook("ffn", "ffn-hook")
    integration.record_execution("ffn", ffn)
    manifest = build_run_manifest(
        **with_selection(run_metadata, plan),
        readbacks={"vllm": integration.readback()},
    )

    entry = manifest["dispatch"]["workers"][0]
    assert entry["missing_execution"] == []
    assert entry["operators"]["ffn"]["backend_id"] == route_id
    assert entry["operators"]["ffn"]["observed_backends"] == []


def test_manifest_reports_missing_plan_coverage_by_target(run_metadata):
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")
    metadata = with_selection(run_metadata, plan)
    readbacks = {
        "megatron-training-1.json": worker("training", "cuda.attention"),
        "cuda-rope-rollout-1.json": {
            "backend_id": "rlkernel.cuda.rope_sm90",
            "first_call": True,
            "module": "rope",
            "role": "rollout",
        },
    }

    dispatch = build_run_manifest(**metadata, readbacks=readbacks)["dispatch"]

    assert dispatch["missing_targets"] == []
    assert dispatch["missing_execution_by_target"] == {
        "training": ["logp"],
        "rollout": ["attention", "logp"],
    }

    readbacks["vllm-rollout-2.json"] = worker("rollout", "cuda.attention")
    readbacks["vllm-rollout-3.json"] = {
        "target": "rollout",
        "framework": "vllm",
        "operators": {"logp": {"backend_id": "cuda.logp", "call_count": 1}},
    }
    dispatch = build_run_manifest(**metadata, readbacks=readbacks)["dispatch"]

    assert dispatch["missing_execution_by_target"] == {"training": ["logp"], "rollout": []}


def test_manifest_preserves_specific_reasons_for_strict_fallback(run_metadata):
    def attention():
        pass

    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=plan,
        rl_kernel_operators={"attention": attention},
    )
    integration.record_installed_hook("attention", "attention-hook")
    with pytest.raises(RuntimeError, match="strict RL-Kernel route reported fallback"):
        integration.record_execution(
            "attention",
            attention,
            execution_provenance={
                "actual_backend": "native.flash",
                "fallback": True,
                "fallback_reason": "unsupported shape",
                "details": [
                    {"fallback_used": True, "fallback_reason": "unsupported shape"},
                    {"split_kv_fallback": True, "fallback_reason": "split-KV unavailable"},
                ],
            },
        )
    readback = integration.readback()
    runtime_reason = {"module": "attention", "reason": "operator provenance selected native.flash"}
    assert readback["fallbacks"] == [runtime_reason]

    manifest = build_run_manifest(
        **with_selection(run_metadata, plan, mode="strict"),
        readbacks={"megatron-training-1.json": readback},
    )

    assert manifest["dispatch"]["workers"][0]["fallbacks"] == [
        runtime_reason,
        {"module": "attention", "reason": "split-KV unavailable"},
        {"module": "attention", "reason": "unsupported shape"},
    ]


def test_manifest_keeps_native_fallback_after_successful_calls(run_metadata, tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids()
    integration = FrameworkOperatorIntegration(
        framework="vllm", target="rollout", plan=plan, rl_kernel_operators={}
    )

    def native():
        pass

    for reason in ("unsupported shape", "split-KV unavailable", "unsupported shape"):
        integration.record_execution(
            "attention",
            native,
            execution_provenance={
                "actual_backend": "native.reference",
                "fallback": True,
                "fallback_reason": reason,
            },
        )
    integration.record_execution(
        "attention", native, execution_provenance={"actual_backend": "native.fast"}
    )

    path = next(tmp_path.glob("*.json"))
    readback = json.loads(path.read_text(encoding="utf-8"))
    integration.assert_strict_ready()
    manifest = build_run_manifest(
        **with_selection(run_metadata, plan), readbacks={path.name: readback}
    )
    entry = manifest["dispatch"]["workers"][0]
    assert entry["operators"]["attention"]["observed_backends"] == [
        {"backend": "native.fast", "phase": None}
    ]
    assert entry["fallbacks"] == [
        {"module": "attention", "reason": "unsupported shape"},
        {"module": "attention", "reason": "split-KV unavailable"},
    ]


def test_manifest_does_not_select_ambiguous_backend_by_key_order(run_metadata):
    plan = IntegrationPlan.from_case_ids()
    integration = FrameworkOperatorIntegration(
        framework="vllm", target="rollout", plan=plan, rl_kernel_operators={}
    )

    def native():
        pass

    provenance = {
        "provider": {"actual_backend": "declared.provider"},
        "execution": {"actual_backend": "executed.backend"},
    }
    integration.record_execution("attention", native, execution_provenance=provenance)
    current = integration.readback()
    persisted = json.loads(json.dumps(current, sort_keys=True))
    assert current["operators"]["attention"].get("observed_backend") is None

    # Old JSON has the same provenance but no normalized backend field.
    persisted["operators"]["attention"].pop("observed_backend", None)
    manifest = build_run_manifest(
        **with_selection(run_metadata, plan),
        readbacks={"memory.json": current, "legacy.json": persisted},
    )
    for entry in manifest["dispatch"]["workers"]:
        record = entry["operators"]["attention"]
        assert record["observed_backends"] == []
        assert record["provenance"] == provenance


def test_framework_readbacks_from_two_workers_do_not_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids()

    def native():
        pass

    integrations = [
        FrameworkOperatorIntegration(
            framework="vllm", target="rollout", plan=plan, rl_kernel_operators={}
        )
        for _ in range(2)
    ]
    for integration, backend in zip(integrations, ("native.one", "native.two"), strict=True):
        integration.record_execution(
            "attention", native, execution_provenance={"actual_backend": backend}
        )
        integration.record_execution(
            "attention", native, execution_provenance={"actual_backend": backend}
        )

    snapshots = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(snapshots) == 2
    assert {row["operators"]["attention"]["observed_backend"] for row in snapshots} == {
        "native.one",
        "native.two",
    }


def test_post_run_cli_preserves_configuration_and_dispatch_phase(tmp_path, run_metadata):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps(run_metadata), encoding="utf-8")
    readback = tmp_path / "readback"
    readback.mkdir()
    (readback / "vllm-rollout.json").write_text(
        json.dumps(worker("rollout", "cuda.attention", provenance={"attention_mode": "decode"})),
        encoding="utf-8",
    )

    assert main([str(tmp_path), "--metadata", str(metadata)]) == 0

    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["configuration"] == run_metadata["configuration"]
    observed = manifest["dispatch"]["workers"][0]["operators"]["attention"]["observed_backends"]
    assert observed == [{"backend": "cuda.attention", "phase": "decode"}]
    assert manifest["dispatch"]["missing_targets"] == ["training"]


def test_post_run_cli_reports_invalid_metadata(tmp_path, capsys):
    metadata = tmp_path / "metadata.json"
    metadata.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main([str(tmp_path), "--metadata", str(metadata)])

    assert error.value.code == 2
    assert "expected an object for 'configuration'" in capsys.readouterr().err
