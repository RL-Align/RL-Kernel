# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json

import pytest

from rl_engine.integrations.common.runtime import worker_node_key
from rl_engine.integrations.orchestrators.miles.readback import audit_readbacks, main

_MODULES = ("attention", "ffn", "logp")


def _readback(
    *,
    cases: dict[str, str] | None = None,
    hooks: dict[str, str] | None = None,
    operators: dict[str, dict] | None = None,
    fallbacks: list | None = None,
    target: str = "training",
    framework: str = "megatron",
) -> dict:
    resolved = cases or {module: "P/P" for module in _MODULES}
    return {
        "framework": framework,
        "target": target,
        "plan": {
            "schema_version": "rlkernel.debug_matrix.v1",
            "cases": {
                module: {"module": module, "case_id": case_id}
                for module, case_id in resolved.items()
            },
        },
        "installed_hooks": hooks or {},
        "operators": operators or {},
        "fallbacks": fallbacks or [],
    }


def _write(directory, pid: int, payload: dict, *, name: str | None = None):
    path = directory / (name or f"megatron-training-{pid}.json")
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _healthy_logp_r(
    *,
    case_id: str = "R/P",
    target: str = "training",
    framework: str = "megatron",
    executed: bool = True,
) -> dict:
    operators = (
        {
            "logp": {
                "implementation": "rl_kernel",
                "backend_id": "pytorch-vocab-parallel-logp",
                "call_count": 4,
                "provenance": {"runtime_platform": "cuda", "triton_used": False},
            }
        }
        if executed
        else {}
    )
    return _readback(
        cases={"attention": "P/P", "ffn": "P/P", "logp": case_id},
        hooks={"attention": "A.forward", "ffn": "M.forward", "logp": "L.forward"},
        operators=operators,
        target=target,
        framework=framework,
    )


def _rollout_readback(*, executed: bool) -> dict:
    return _healthy_logp_r(case_id="P/R", target="rollout", framework="sglang", executed=executed)


def _write_rollout(directory, payload: dict, pid: int = 101):
    return _write(directory, pid, payload, name=f"sglang-rollout-{pid}.json")


def test_healthy_workers_pass(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r())
    _write(tmp_path, 102, _healthy_logp_r())

    report = audit_readbacks(tmp_path, expected_workers=2)

    assert report.healthy
    assert len(report.workers) == 2
    assert {worker.pid for worker in report.workers} == {101, 102}


def test_native_only_workers_need_no_operator(tmp_path):
    _write(tmp_path, 101, _readback(hooks={"attention": "A.forward"}))

    report = audit_readbacks(tmp_path, expected_workers=1)

    assert report.healthy


def test_missing_worker_file_is_reported(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r())

    report = audit_readbacks(tmp_path, expected_workers=2)

    assert not report.healthy
    assert report.problems == ("expected 2 distinct workers, found 1",)


@pytest.mark.parametrize("expected_workers", [None, 2], ids=["uncounted", "counted"])
def test_duplicate_worker_pid_is_reported(tmp_path, expected_workers):
    _write(tmp_path, 101, _healthy_logp_r())
    _write(tmp_path, 101, _healthy_logp_r(framework="vllm"), name="vllm-training-101.json")

    report = audit_readbacks(tmp_path, expected_workers=expected_workers)

    assert not report.healthy
    assert (
        "duplicate worker identity (101,): " "megatron-training-101.json, vllm-training-101.json"
    ) in report.problems
    distinct_problems = [problem for problem in report.problems if "distinct workers" in problem]
    assert distinct_problems == (
        ["expected 2 distinct workers, found 1"] if expected_workers else []
    )


def _write_structured(directory):
    payload = _readback()
    node = "pod-a"
    node_key = worker_node_key(node)
    payload["worker"] = {
        "node": node,
        "node_key": node_key,
        "pid": 101,
        "process_id": "process-a",
        "global_rank": 2,
    }
    return _write(
        directory, 101, payload, name=f"megatron-training-101--{node_key}--process-a.json"
    )


def test_legacy_and_structured_files_for_the_same_pid_are_ambiguous(tmp_path):
    legacy = _write(tmp_path, 101, _readback())
    structured = _write_structured(tmp_path)

    report = audit_readbacks(tmp_path, expected_workers=2)

    assert not report.healthy
    assert report.problems == (
        f"ambiguous legacy and structured readbacks for pid 101: {structured.name}, {legacy.name}",
    )


def test_duplicate_structured_identity_is_reported(tmp_path):
    first = _write_structured(tmp_path)
    alias = tmp_path / first.name.replace("-101--", "-0101--")
    alias.write_bytes(first.read_bytes())

    report = audit_readbacks(tmp_path, expected_workers=2)

    assert not report.healthy
    assert "expected 2 distinct workers, found 1" in report.problems
    problem = next(message for message in report.problems if "duplicate worker identity" in message)
    assert alias.name in problem and first.name in problem


@pytest.mark.parametrize(
    ("field", "value"),
    [("pid", 102), ("pid", True), ("node_key", "other-node"), ("process_id", "different")],
)
def test_structured_worker_must_match_the_file_name(tmp_path, field, value):
    path = _write_structured(tmp_path)
    payload = json.loads(path.read_bytes())
    payload["worker"][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = audit_readbacks(tmp_path, expected_workers=1)

    assert not report.healthy
    assert f"worker.{field}" in report.workers[0].problems[0]
    assert report.problems == ("expected 1 distinct workers, found 0",)


def test_rollout_rejects_a_megatron_prefix_and_payload(tmp_path):
    path = _write(tmp_path, 101, _readback(target="rollout"), name="megatron-rollout-101.json")

    report = audit_readbacks(tmp_path, target="rollout", expected_workers=1)

    assert not report.healthy
    assert report.workers[0].path == path
    assert report.workers[0].problems == (
        "rollout readback framework must be 'sglang', 'vllm', got 'megatron'",
    )


def test_unparseable_file_name_cannot_pad_the_worker_count(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r())
    _write(tmp_path, 101, _healthy_logp_r(), name="readback.json")

    report = audit_readbacks(tmp_path, expected_workers=2)

    assert not report.healthy
    assert report.problems == ("expected 2 distinct workers, found 1",)
    assert any(
        "unexpected readback file name" in problem
        for worker in report.workers
        for problem in worker.problems
    )


@pytest.mark.parametrize("name", ["megatron-training-².json", "megatron-training-0.json"])
def test_invalid_pid_in_the_file_name_is_rejected_without_crashing(tmp_path, name):
    _write(tmp_path, 101, _healthy_logp_r(), name=name)

    report = audit_readbacks(tmp_path, expected_workers=1)

    assert not report.healthy
    assert report.workers[0].problems == (f"unexpected readback file name {name!r}",)
    assert report.problems == ("expected 1 distinct workers, found 0",)


def test_files_named_for_another_target_are_ignored(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r())
    _write_rollout(tmp_path, _rollout_readback(executed=True), pid=102)

    training = audit_readbacks(tmp_path, expected_workers=1)
    rollout = audit_readbacks(tmp_path, target="rollout", expected_workers=1)

    assert training.healthy
    assert [worker.pid for worker in training.workers] == [101]
    assert rollout.healthy
    assert [worker.pid for worker in rollout.workers] == [102]


def test_files_named_for_an_unknown_target_are_still_reported(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r(), name="megatron-evaluation-101.json")

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("file name target" in problem for problem in report.workers[0].problems)


def test_empty_directory_is_reported(tmp_path):
    report = audit_readbacks(tmp_path, expected_workers=1)

    assert not report.healthy
    assert any("no readback files" in problem for problem in report.problems)


def test_missing_directory_is_reported(tmp_path):
    report = audit_readbacks(tmp_path / "absent", expected_workers=1)

    assert not report.healthy
    assert any("does not exist" in problem for problem in report.problems)


def test_rl_kernel_route_without_hook_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload["installed_hooks"].pop("logp")
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("no installed hook" in problem for problem in report.workers[0].problems)


@pytest.mark.parametrize("hook", [None, "", "   ", 7])
def test_rl_kernel_route_with_an_invalid_hook_is_reported(tmp_path, hook):
    payload = _healthy_logp_r()
    payload["installed_hooks"]["logp"] = hook
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert report.workers[0].problems == (
        f"logp: RL-Kernel route selected but installed hook {hook!r} is not a non-empty string",
    )


def test_rl_kernel_route_that_never_executed_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload["operators"] = {}
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any("never executed" in problem for problem in report.workers[0].problems)


def test_unexecuted_rl_kernel_route_is_allowed_by_default(tmp_path):
    payload = _healthy_logp_r()
    payload["operators"] = {}
    _write(tmp_path, 101, payload)

    assert audit_readbacks(tmp_path).healthy
    assert not audit_readbacks(tmp_path, require_execution=True).healthy


def test_rl_kernel_route_executed_as_production_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload["operators"]["logp"]["implementation"] = "production"
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any("not 'rl_kernel'" in problem for problem in report.workers[0].problems)


def test_rl_kernel_route_with_foreign_backend_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload["operators"]["logp"]["backend_id"] = "megatron.production.logp"
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any("not an RL-Kernel backend" in problem for problem in report.workers[0].problems)


@pytest.mark.parametrize("call_count", [0, -1])
def test_non_positive_call_count_is_reported(tmp_path, call_count):
    payload = _healthy_logp_r()
    payload["operators"]["logp"]["call_count"] = call_count
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any(
        f"non-positive call_count {call_count}" in problem for problem in report.workers[0].problems
    )


@pytest.mark.parametrize("value", [None, "bad", "4", 4.0, True])
def test_non_integer_call_count_is_reported(tmp_path, value):
    payload = _healthy_logp_r()
    payload["operators"]["logp"]["call_count"] = value
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any("call_count" in problem for problem in report.workers[0].problems)


@pytest.mark.parametrize(
    ("provenance", "message"),
    [
        ({"runtime_platform": "cuda", "triton_used": True}, "Triton fallback"),
        ({"runtime_platform": "cuda", "actual_backend": "triton.logp"}, "Triton fallback"),
        (
            {"runtime_platform": "cuda", "provider": {"actual_backend": "triton-logp"}},
            "Triton fallback",
        ),
        ({"runtime_platform": "cpu", "triton_used": False}, "not cuda/rocm"),
        ({"triton_used": False}, "not cuda/rocm"),
    ],
)
def test_execution_provenance_must_be_strict_cuda_or_rocm(tmp_path, provenance, message):
    payload = _healthy_logp_r()
    payload["operators"]["logp"]["provenance"] = provenance
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any(message in problem for problem in report.workers[0].problems)


def test_rejected_triton_candidate_is_not_execution_evidence(tmp_path):
    payload = _healthy_logp_r()
    rejection = {
        "actual_backend": "pytorch-vocab-parallel-logp-ws2",
        "prior_rejections": [
            "TRITON_VOCAB_PARALLEL_LOGP: backend_id=triton-vocab-parallel-logp-ws2 "
            "does not match requested_backend=pytorch-vocab-parallel-logp-ws2"
        ],
    }
    # A real GPU readback mirrors the rejection into both provider and result.
    payload["operators"]["logp"]["provenance"]["provider"] = dict(rejection)
    payload["operators"]["logp"]["provenance"]["result"] = dict(rejection)
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert report.healthy


def test_fallback_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload["fallbacks"] = [{"module": "logp", "reason": "backend"}]
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("fallbacks recorded" in problem for problem in report.workers[0].problems)


def test_inconsistent_plans_are_reported(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r())
    _write(
        tmp_path,
        102,
        _readback(hooks={"attention": "A.forward", "ffn": "M.forward"}),
    )

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("disagree on the integration plan" in problem for problem in report.problems)


def test_unexpected_file_name_is_reported(tmp_path):
    _write(tmp_path, 101, _readback(), name="readback.json")

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("unexpected readback file name" in problem for problem in report.workers[0].problems)


def test_unreadable_json_is_reported(tmp_path):
    (tmp_path / "megatron-training-101.json").write_text("{not json", encoding="utf-8")

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("unreadable readback file" in problem for problem in report.workers[0].problems)


def test_non_utf8_readback_file_is_reported(tmp_path):
    (tmp_path / "megatron-training-101.json").write_bytes(b"\xff\xfe\x00not utf-8")

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("unreadable readback file" in problem for problem in report.workers[0].problems)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload.update(plan=[]), "plan is missing or not an object"),
        (
            lambda payload: payload["plan"].update(cases=[]),
            "plan.cases is missing or not an object",
        ),
        (
            lambda payload: payload["plan"]["cases"].update(logp="R/P"),
            "case record is not an object",
        ),
        (
            lambda payload: payload.update(installed_hooks=[]),
            "installed_hooks is missing or not an object",
        ),
        (lambda payload: payload.update(operators=[]), "operators is missing or not an object"),
        (
            lambda payload: payload["operators"].update(logp="R/P"),
            "operator record is not an object",
        ),
        (lambda payload: payload.update(fallbacks={}), "fallbacks is missing or not a list"),
    ],
)
def test_malformed_payload_shapes_are_reported(tmp_path, mutate, message):
    payload = _healthy_logp_r()
    mutate(payload)
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any(message in problem for problem in report.workers[0].problems)


@pytest.mark.parametrize("case_id", ["invalid", "", None])
def test_invalid_case_id_is_reported(tmp_path, case_id):
    payload = _healthy_logp_r()
    payload["plan"]["cases"]["logp"]["case_id"] = case_id
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("invalid case_id" in problem for problem in report.workers[0].problems)


def test_missing_framework_is_reported(tmp_path):
    payload = _healthy_logp_r()
    payload.pop("framework")
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("framework is missing" in problem for problem in report.workers[0].problems)


def test_framework_must_match_the_file_name(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r(framework="sglang"))

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any(
        "does not match file name framework" in problem for problem in report.workers[0].problems
    )


def test_training_framework_must_be_megatron(tmp_path):
    _write(tmp_path, 101, _healthy_logp_r(framework="vllm"), name="vllm-training-101.json")

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("must be 'megatron'" in problem for problem in report.workers[0].problems)


def test_wrong_target_is_reported(tmp_path):
    _write(tmp_path, 101, _readback(target="rollout"))

    report = audit_readbacks(tmp_path)

    assert not report.healthy
    assert any("rollout" in problem for problem in report.workers[0].problems)


def test_rollout_target_requires_execution_of_the_rollout_route(tmp_path):
    _write_rollout(tmp_path, _rollout_readback(executed=False))

    report = audit_readbacks(tmp_path, target="rollout", require_execution=True)

    assert not report.healthy
    assert any("never executed" in problem for problem in report.workers[0].problems)


def test_rollout_target_accepts_an_executed_rollout_route(tmp_path):
    _write_rollout(tmp_path, _rollout_readback(executed=True))

    report = audit_readbacks(tmp_path, target="rollout", require_execution=True)

    assert report.healthy


def test_training_target_does_not_execute_a_rollout_only_route(tmp_path):
    payload = _healthy_logp_r(case_id="P/R", target="training", executed=False)
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert report.healthy


def test_unknown_target_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="training.*rollout"):
        audit_readbacks(tmp_path, target="evaluation")


def test_cli_exit_codes_and_json(tmp_path, capsys):
    _write(tmp_path, 101, _healthy_logp_r())

    assert main([str(tmp_path), "--expect-workers", "1"]) == 0
    assert "1/1 workers healthy" in capsys.readouterr().out

    assert main([str(tmp_path), "--expect-workers", "2"]) == 1
    capsys.readouterr()

    assert main([str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy"] is True
    assert payload["workers"][0]["pid"] == 101


def test_cli_rollout_target(tmp_path, capsys):
    _write_rollout(tmp_path, _rollout_readback(executed=True))

    assert main([str(tmp_path), "--target", "rollout", "--require-execution"]) == 0
    assert "1/1 workers healthy" in capsys.readouterr().out


@pytest.mark.parametrize("case_id", ["R/P", "R/R"])
def test_training_side_routes_require_evidence(tmp_path, case_id):
    payload = _readback(
        cases={"attention": case_id, "ffn": "P/P", "logp": "P/P"},
        hooks={"attention": "A.forward"},
    )
    _write(tmp_path, 101, payload)

    report = audit_readbacks(tmp_path, require_execution=True)

    assert not report.healthy
    assert any("never executed" in problem for problem in report.workers[0].problems)
