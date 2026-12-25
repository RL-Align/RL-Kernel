# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the AReaL run manifest and dispatch audit."""

import json

import pytest

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV
from rl_engine.integrations.common.readiness import strict_readiness_issues
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.engines.rollout.vllm.operators import VllmAttentionOperator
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


@pytest.fixture
def make_manifest(run_metadata):
    def build(readbacks, *, plan=None, **selection):
        configuration = run_metadata["configuration"] | selection
        if plan is not None:
            configuration["integration_plan"] = plan.to_dict()
        return build_run_manifest(
            **(run_metadata | {"configuration": configuration}), readbacks=readbacks
        )

    return build


def operator():
    pass


def make_integration(plan=None, *, target="rollout", hooks=()):
    integration = FrameworkOperatorIntegration(
        framework="megatron" if target == "training" else "vllm",
        target=target,
        plan=plan or IntegrationPlan.from_case_ids(),
        rl_kernel_operators=dict.fromkeys(hooks, operator),
    )
    for name in hooks:
        integration.record_installed_hook(name, f"{name}-hook")
    return integration


def legacy_attention(target, backend, *, provenance=None, fallbacks=()):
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
            }
        },
        "fallbacks": list(fallbacks),
    }


def prototype_rope():
    return {
        "backend_id": "rlkernel.cuda.rope_sm90",
        "first_call": True,
        "module": "rope",
        "role": "rollout",
    }


def observed_backends(worker, name="attention"):
    return worker["operators"][name]["observed_backends"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_manifest_preserves_plan_and_worker_backend_evidence(make_manifest, run_metadata, tmp_path):
    fallback = {"module": "attention", "reason": "unsupported input shape"}
    manifest = make_manifest(
        {
            "vllm-rollout-3.json": legacy_attention("rollout", "cuda.attention.v2"),
            "vllm-rollout-2.json": legacy_attention(
                "rollout",
                "rlkernel.attention",
                provenance={
                    "result": {
                        "actual_backend": "native.flash",
                        "fallback": True,
                        "fallback_reason": fallback["reason"],
                    }
                },
                fallbacks=[fallback],
            ),
            "megatron-training-1.json": legacy_attention("training", "cuda.attention.v1"),
        }
    )
    dispatch = manifest["dispatch"]
    training, native, other_rollout = dispatch["workers"]

    assert manifest["schema_version"] == 1
    assert {key: manifest[key] for key in run_metadata} == run_metadata
    assert dispatch["missing_targets"] == []
    assert observed_backends(training) == [{"backend": "cuda.attention.v1", "phase": "train"}]
    assert native["source"] == "vllm-rollout-2.json"
    assert native["target"] == "rollout"
    assert native["plan_matches_metadata"] is None
    assert dispatch["canonical_layout_consistent"] is None
    assert native["operators"]["attention"]["requested_implementation"] == "rl_kernel"
    assert observed_backends(native) == [{"backend": "native.flash", "phase": None}]
    assert native["fallbacks"] == [fallback]
    assert observed_backends(other_rollout) == [{"backend": "cuda.attention.v2", "phase": None}]

    path = write_run_manifest(tmp_path, manifest)
    assert path.name == "run_manifest.json"
    assert read_json(path) == manifest
    manifest["configuration"]["validated"] = False
    write_run_manifest(tmp_path, manifest)
    assert read_json(path) == manifest
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_reports_hooks_without_execution_and_missing_targets(make_manifest):
    training = legacy_attention("training", "cuda.attention")
    training["operators"]["attention"]["call_count"] = 0
    training["profile_calls"] = {"attention": 3}

    dispatch = make_manifest({"megatron-training-1.json": training})["dispatch"]
    entry = dispatch["workers"][0]
    assert dispatch["missing_targets"] == ["rollout", "training"]
    assert entry["operators"] == {}
    assert entry["missing_hooks"] == []
    assert entry["missing_execution"] == ["attention"]


def test_manifest_marks_custom_overrides_unvalidated(make_manifest, run_metadata):
    overrides = {"attention": "native"}
    manifest = make_manifest({}, plan=IntegrationPlan.from_case_ids(), overrides=overrides)

    assert manifest["configuration"]["overrides"] == overrides
    assert manifest["configuration"]["validated"] is False
    assert run_metadata["configuration"]["validated"] is True


def test_manifest_accepts_prototype_rope_readback(make_manifest):
    dispatch = make_manifest({"cuda-rope-rollout-2.json": prototype_rope()})["dispatch"]
    entry = dispatch["workers"][0]

    assert dispatch["missing_targets"] == ["training"]
    assert entry["target"] == "rollout"
    assert entry["missing_hooks"] == []
    assert entry["missing_execution"] == []
    assert observed_backends(entry, "rope") == [
        {"backend": "rlkernel.cuda.rope_sm90", "phase": None}
    ]


def test_manifest_detects_missing_hooks_for_requested_operators(make_manifest):
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")
    readbacks = {}
    for target in ("training", "rollout"):
        integration = make_integration(plan, target=target, hooks=("attention",))
        integration.record_execution(
            "attention", operator, execution_provenance={"actual_backend": "cuda.attention"}
        )
        readbacks[target] = integration.readback()

    dispatch = make_manifest(readbacks, plan=plan)["dispatch"]
    assert dispatch["missing_targets"] == []
    for entry in dispatch["workers"]:
        assert entry["plan_matches_metadata"] is True
        assert entry["missing_hooks"] == entry["missing_execution"] == ["logp"]


def test_worker_plan_disagreement_keeps_both_requests(make_manifest):
    worker_plan = IntegrationPlan.from_case_ids(ffn="P/R")
    integration = make_integration(worker_plan)
    integration.record_execution("attention", operator)
    # Metadata requests attention and logp. Only the worker requests ffn.
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")
    dispatch = make_manifest({"worker": integration.readback()}, plan=plan)["dispatch"]
    worker = dispatch["workers"][0]
    assert worker["plan_matches_metadata"] is False
    assert worker["worker_plan"] == worker_plan.to_dict()
    attention = worker["operators"]["attention"]
    assert attention["requested_implementation"] == "rl_kernel"
    assert attention["worker_requested_implementation"] == "production"
    assert attention["implementation"] == "production"
    assert worker["missing_execution"] == ["ffn", "logp"]
    assert dispatch["missing_execution_by_target"]["rollout"] == ["ffn", "logp"]


def test_manifest_compares_canonical_layout_across_workers_and_metadata(run_metadata):
    training = legacy_attention("training", "cuda.train")
    rollout = legacy_attention("rollout", "cuda.rollout")
    readbacks = {"train": training, "rollout": rollout, "rope": prototype_rope()}
    training["canonical_layout"] = {CANONICAL_TP_ENV: "4"}

    def dispatch():
        return build_run_manifest(**run_metadata, readbacks=readbacks)["dispatch"]

    assert dispatch()["canonical_layout_consistent"] is False
    rollout["canonical_layout"] = {CANONICAL_TP_ENV: "2"}
    assert dispatch()["canonical_layout_consistent"] is False
    rollout["canonical_layout"] = {CANONICAL_TP_ENV: "4"}
    assert dispatch()["canonical_layout_consistent"] is True
    run_metadata["layout"]["canonical_tp"] = 8
    report = dispatch()
    assert report["canonical_layout_consistent"] is False
    assert report["workers"][0]["canonical_layout"] == {CANONICAL_TP_ENV: "4"}


def test_manifest_summarizes_fallback_from_native_execution_provenance(make_manifest):
    integration = make_integration()
    reason = "native split-KV unavailable"
    integration.record_execution(
        "attention",
        operator,
        execution_provenance={"details": [{"split_kv_fallback": True, "fallback_reason": reason}]},
    )
    readback = integration.readback()
    assert readback["fallbacks"] == []

    entry = make_manifest({"vllm": readback}, plan=integration.plan)["dispatch"]["workers"][0]
    assert entry["fallbacks"] == [{"module": "attention", "reason": reason}]


@pytest.mark.parametrize(
    ("case_id", "route_id"),
    [("P/P", "vllm.production.ffn"), ("R/R", "rlkernel.ffn.unidentified")],
)
def test_manifest_keeps_route_id_when_backend_is_unknown(make_manifest, case_id, route_id):
    plan = IntegrationPlan.from_case_ids(ffn=case_id)
    integration = make_integration(plan, hooks=("ffn",))
    integration.record_execution("ffn", operator)

    entry = make_manifest({"vllm": integration.readback()}, plan=plan)["dispatch"]["workers"][0]
    assert entry["missing_execution"] == []
    assert entry["operators"]["ffn"]["backend_id"] == route_id
    assert observed_backends(entry, "ffn") == []
    assert entry["operators"]["ffn"]["has_ambiguous_execution"] is False


def test_manifest_reports_missing_plan_coverage_by_target(make_manifest):
    plan = IntegrationPlan.from_case_ids(attention="R/R", logp="R/R")
    readbacks = {
        "megatron-training-1.json": legacy_attention("training", "cuda.attention"),
        "cuda-rope-rollout-1.json": prototype_rope(),
    }
    dispatch = make_manifest(readbacks, plan=plan)["dispatch"]

    assert dispatch["missing_targets"] == []
    assert dispatch["missing_execution_by_target"] == {
        "training": ["logp"],
        "rollout": ["attention", "logp"],
    }

    readbacks["vllm-rollout-2.json"] = legacy_attention("rollout", "cuda.attention")
    readbacks["vllm-rollout-3.json"] = {
        "target": "rollout",
        "framework": "vllm",
        "operators": {"logp": {"backend_id": "cuda.logp", "call_count": 1}},
    }
    dispatch = make_manifest(readbacks, plan=plan)["dispatch"]
    assert dispatch["missing_execution_by_target"] == {"training": ["logp"], "rollout": []}


def test_manifest_preserves_specific_reasons_for_strict_fallback(make_manifest):
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = make_integration(plan, target="training", hooks=("attention",))
    with pytest.raises(RuntimeError, match="strict RL-Kernel route reported fallback"):
        integration.record_execution(
            "attention",
            operator,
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

    dispatch = make_manifest({"megatron": readback}, plan=plan, mode="strict")["dispatch"]
    assert dispatch["workers"][0]["fallbacks"] == [
        runtime_reason,
        {"module": "attention", "reason": "split-KV unavailable"},
        {"module": "attention", "reason": "unsupported shape"},
    ]


def test_repeated_strict_fallback_fails_each_time_but_publishes_once(monkeypatch):
    integration = make_integration(IntegrationPlan.from_case_ids(ffn="R/R"), hooks=("ffn",))
    writes = []
    monkeypatch.setattr(
        integration, "_persist_readback", lambda: writes.append(integration.readback())
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="strict RL-Kernel route reported fallback"):
            integration.record_execution("ffn", operator, execution_provenance={"fallback": True})
    assert len(writes) == 1
    assert writes[0]["fallbacks"][0]["module"] == "ffn"
    assert writes[0]["observed_fallbacks"] == [{"module": "ffn", "reason": None}]
    assert integration.readback()["operators"]["ffn"]["call_count"] == 2


@pytest.mark.parametrize("decode_backend", ["native.paged", "native.flash"])
def test_manifest_accumulates_backend_phase_pairs_on_disk(
    make_manifest, tmp_path, monkeypatch, decode_backend
):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration = make_integration()
    prefill = {"actual_backend": "native.flash", "attention_mode": "prefill"}
    decode = {"actual_backend": decode_backend, "phase": "decode"}
    for provenance in (prefill, prefill, decode):
        integration.record_execution("attention", operator, execution_provenance=provenance)

    # Read before shutdown: a phase change alone must publish the new evidence.
    (path,) = tmp_path.glob("*.json")
    snapshot = read_json(path)
    latest = snapshot["operators"]["attention"]
    assert latest["observed_backend"] == decode_backend
    assert latest["provenance"] == decode
    worker = make_manifest({path.name: snapshot}, plan=integration.plan)["dispatch"]["workers"][0]
    assert observed_backends(worker) == [
        {"backend": "native.flash", "phase": "prefill"},
        {"backend": decode_backend, "phase": "decode"},
    ]


def test_vllm_attention_records_new_prefill_backend_after_decode(make_manifest):
    integration = make_integration(IntegrationPlan.from_case_ids(attention="R/R"))
    attention = VllmAttentionOperator()
    integration.install_operator("attention", attention)
    for phase, backend in (("prefill", "a"), ("decode", "b"), ("prefill", "c"), ("decode", "b")):
        attention._record_phase_provenance(phase, {"operator": {"actual_backend": backend}})
        integration.record_execution("attention", attention)

    dispatch = make_manifest({"vllm": integration.readback()}, plan=integration.plan)["dispatch"]
    assert observed_backends(dispatch["workers"][0]) == [
        {"backend": "a", "phase": "prefill"},
        {"backend": "b", "phase": "decode"},
        {"backend": "c", "phase": "prefill"},
    ]


def test_only_new_phase_pairs_and_fallback_reasons_trigger_writes(monkeypatch):
    integration = make_integration()
    writes = []
    monkeypatch.setattr(
        integration, "_persist_readback", lambda: writes.append(integration.readback())
    )
    prefill = {"actual_backend": "a", "phase": "prefill"}
    decode = {"actual_backend": "b", "phase": "decode"}
    fallback = {**decode, "fallback": True, "fallback_reason": "unsupported"}
    for evidence in (prefill, decode, prefill, decode, fallback, prefill, fallback):
        integration.record_execution("attention", operator, execution_provenance=evidence)
    assert [w["operators"]["attention"]["call_count"] for w in writes] == [1, 2, 5]
    assert integration.readback()["operators"]["attention"]["call_count"] == 7


def test_repeated_route_persists_projection_readiness_transitions(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids(attention="R/R")
    integration = make_integration(plan, hooks=("attention",))
    stats = {"bound_projections": {"qkv": 1, "o_proj": 1}}
    attention = VllmAttentionOperator(projection_stats=lambda: stats)
    integration.install_operator("attention", attention)
    evidence = {"runtime_platform": "cuda", "actual_backend": "a", "deterministic_projection": {}}
    attention._record_phase_provenance("decode", evidence)
    for calls, ready in enumerate((False, True, False), 1):
        stats["executed_projections"] = {"qkv": 1, "o_proj": int(ready)}
        assert (not strict_readiness_issues(integration.readback())) is ready
        integration.record_execution("attention", attention, call_count=3)
        (path,) = tmp_path.glob("*.json")
        snapshot = read_json(path)
        assert snapshot["operators"]["attention"]["call_count"] == 3 * calls
        assert (not strict_readiness_issues(snapshot)) is ready


def test_manifest_keeps_native_fallback_after_successful_calls(
    make_manifest, tmp_path, monkeypatch
):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration = make_integration()
    for reason in ("unsupported shape", "split-KV unavailable", "unsupported shape"):
        integration.record_execution(
            "attention",
            operator,
            execution_provenance={
                "actual_backend": "native.reference",
                "fallback": True,
                "fallback_reason": reason,
            },
        )
    integration.record_execution(
        "attention", operator, execution_provenance={"actual_backend": "native.fast"}
    )
    integration.assert_strict_ready()

    path = next(tmp_path.glob("*.json"))
    dispatch = make_manifest({path.name: read_json(path)}, plan=integration.plan)["dispatch"]
    entry = dispatch["workers"][0]
    assert observed_backends(entry) == [
        {"backend": "native.reference", "phase": None},
        {"backend": "native.fast", "phase": None},
    ]
    assert entry["fallbacks"] == [
        {"module": "attention", "reason": "unsupported shape"},
        {"module": "attention", "reason": "split-KV unavailable"},
    ]


@pytest.mark.parametrize(
    "declaration",
    [{"provider": {"actual_backend": "backend.a"}}, {"actual_backend": "backend.a"}],
    ids=["siblings", "parent-child"],
)
def test_manifest_does_not_select_ambiguous_backend_by_key_order(make_manifest, declaration):
    integration = make_integration()
    provenance = {**declaration, "execution": {"actual_backend": "backend.b"}}
    integration.record_execution("attention", operator, execution_provenance=provenance)
    current = integration.readback()
    assert current["operators"]["attention"]["observed_backend"] is None

    # Older snapshots may omit the field or cache the outer backend.
    legacy = legacy_attention("rollout", "route.id", provenance=provenance)
    cached = json.loads(json.dumps(legacy, sort_keys=True))
    cached["operators"]["attention"]["observed_backend"] = "backend.a"
    readbacks = {"memory.json": current, "legacy.json": legacy, "cached.json": cached}
    dispatch = make_manifest(readbacks, plan=integration.plan)["dispatch"]
    for entry in dispatch["workers"]:
        assert observed_backends(entry) == []
        assert entry["operators"]["attention"]["has_ambiguous_execution"] is True
        assert entry["operators"]["attention"]["provenance"] == provenance

    integration.record_execution(
        "attention", operator, execution_provenance={"actual_backend": "c"}
    )
    latest = integration.readback()["operators"]["attention"]
    assert latest["has_ambiguous_execution"] is True
    assert latest["observed_backend"] == "c"


def test_framework_readbacks_from_two_workers_do_not_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    for backend in ("native.one", "native.two"):
        integration = make_integration()
        for _ in range(2):
            integration.record_execution(
                "attention", operator, execution_provenance={"actual_backend": backend}
            )

    snapshots = [read_json(path) for path in tmp_path.glob("*.json")]
    assert len(snapshots) == 2
    assert {row["operators"]["attention"]["observed_backend"] for row in snapshots} == {
        "native.one",
        "native.two",
    }


@pytest.mark.parametrize("directory", ["readback", "launch/readback"])
def test_post_run_cli_preserves_configuration_and_dispatch_phase(tmp_path, run_metadata, directory):
    metadata = write_json(tmp_path / "metadata.json", run_metadata)
    readback = tmp_path / directory
    readback.mkdir(parents=True)
    write_json(
        readback / "vllm-rollout.json",
        legacy_attention("rollout", "cuda.attention", provenance={"attention_mode": "decode"}),
    )

    assert main([str(tmp_path), "--metadata", str(metadata)]) == 0

    manifest = read_json(tmp_path / "run_manifest.json")
    assert manifest["configuration"] == run_metadata["configuration"]
    dispatch = manifest["dispatch"]
    assert observed_backends(dispatch["workers"][0]) == [
        {"backend": "cuda.attention", "phase": "decode"}
    ]
    assert dispatch["missing_targets"] == ["training"]


@pytest.mark.parametrize("directories", [(), ("readback",), ("launch/readback",)])
def test_cli_rejects_missing_or_empty_readbacks(tmp_path, run_metadata, capsys, directories):
    metadata = write_json(tmp_path / "metadata.json", run_metadata)
    for directory in directories:
        (tmp_path / directory).mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--metadata", str(metadata)])
    assert exc.value.code == 2
    assert "no readbacks found" in capsys.readouterr().err
    assert not (tmp_path / "run_manifest.json").exists()


def test_cli_does_not_mix_two_readback_directories(tmp_path, run_metadata, capsys):
    metadata = write_json(tmp_path / "metadata.json", run_metadata)
    for directory in ("readback", "launch/readback"):
        (tmp_path / directory).mkdir(parents=True)
        write_json(tmp_path / directory / "worker.json", prototype_rope())
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--metadata", str(metadata)])
    assert exc.value.code == 2
    assert "both readback/ and launch/readback/" in capsys.readouterr().err
    assert not (tmp_path / "run_manifest.json").exists()


@pytest.mark.parametrize(
    "bad_record, message",
    [
        ({}, "invalid worker target"),
        ({"plan": {"cases": []}, "target": "training"}, "plan.cases"),
        ({"canonical_layout": [], "target": "training"}, "invalid canonical_layout"),
        ({"operators": {"ffn": {"call_count": True}}, "target": "training"}, "invalid call_count"),
    ],
)
def test_cli_rejects_invalid_readbacks(tmp_path, run_metadata, capsys, bad_record, message):
    metadata = write_json(tmp_path / "metadata.json", run_metadata)
    (tmp_path / "readback").mkdir()
    write_json(tmp_path / "readback" / "worker.json", bad_record)
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--metadata", str(metadata)])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run_manifest.json").exists()


def test_post_run_cli_reports_invalid_metadata(tmp_path, capsys):
    metadata = write_json(tmp_path / "metadata.json", {})

    with pytest.raises(SystemExit) as error:
        main([str(tmp_path), "--metadata", str(metadata)])

    assert error.value.code == 2
    assert "expected an object for 'configuration'" in capsys.readouterr().err
