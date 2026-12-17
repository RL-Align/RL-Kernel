# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan


class Operator:
    backend_id = "rlkernel.logp.test"

    def __call__(self):
        return None


@pytest.mark.parametrize(
    ("case_id", "mode", "first", "second", "field", "expected"),
    [
        ("R/P", "compiled_hip_graph", {}, {}, "execution_mode", "compiled_hip_graph"),
        ("R/P", "eager", {}, {"fallback_used": 0}, "fallback_used", 0),
        ("P/P", "compiled_cuda_graph", {}, {}, "execution_mode", "compiled_cuda_graph"),
        ("R/P", "eager", {}, {"runtime_platform": "rocm"}, "runtime_platform", "rocm"),
        (
            "R/P",
            "eager",
            {},
            {"actual_backend": "rlkernel.logp.other"},
            "actual_backend",
            "rlkernel.logp.other",
        ),
        (
            "R/P",
            "eager",
            {"result": [{"enabled": False}]},
            {"result": [{"enabled": 0}]},
            "result",
            [{"enabled": 0}],
        ),
        (
            "R/P",
            "eager",
            {"result": {False: "value"}},
            {"result": {0: "value"}},
            "result",
            {"0": "value"},
        ),
        ("R/P", "eager", {"result": ()}, {"result": []}, "result", []),
    ],
    ids=[
        "cuda-hip",
        "typed-fallback",
        "cpu-cuda",
        "platform",
        "backend",
        "nested-value",
        "nested-key",
        "sequence-type",
    ],
)
def test_execution_route_changes_are_persisted(
    tmp_path, case_id, mode, first, second, field, expected
):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp=case_id),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    provenance = {"runtime_platform": "cpu" if case_id == "P/P" else "cuda", "fallback_used": False}
    try:
        integration.record_execution("logp", selected, execution_provenance={**provenance, **first})
        [readback] = tmp_path.glob("*.json")
        assert json.loads(readback.read_bytes())["operators"]["logp"]["call_count"] == 1

        integration.record_execution(
            "logp", selected, execution_mode=mode, execution_provenance={**provenance, **second}
        )
        record = json.loads(readback.read_bytes())["operators"]["logp"]
        actual = (
            record["execution_mode"] if field == "execution_mode" else record["provenance"][field]
        )
        assert type(actual) is type(expected) and actual == expected
        assert record["call_count"] == 2
        if field == "result" and expected == [{"enabled": 0}]:
            assert type(actual[0]["enabled"]) is int
    finally:
        integration.release_readback()


def test_identical_typed_execution_routes_write_once(tmp_path, monkeypatch):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    write = integration._write_readback_file
    writes = []

    def count_write(path, payload):
        writes.append(path)
        write(path, payload)

    monkeypatch.setattr(integration, "_write_readback_file", count_write)
    first = {"runtime_platform": "cuda", "result": {"a": [False], "b": (0,)}}
    second = {"result": {"b": (0,), "a": [False]}, "runtime_platform": "cuda"}
    try:
        integration.record_execution("logp", selected, execution_provenance=first)
        [readback] = tmp_path.glob("*.json")
        before = readback.read_bytes()
        integration.record_execution("logp", selected, execution_provenance=second)
        assert len(writes) == 1
        assert readback.read_bytes() == before
        assert json.loads(before)["operators"]["logp"]["call_count"] == 1
        assert integration.readback()["operators"]["logp"]["call_count"] == 2
    finally:
        integration.release_readback()


@pytest.fixture
def execution(tmp_path):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )

    def record(result, mode="eager"):
        integration.record_execution(
            "logp",
            selected,
            execution_mode=mode,
            execution_provenance={
                "runtime_platform": "cuda",
                "fallback_used": False,
                "result": result,
            },
        )

    try:
        yield integration, record
    finally:
        integration.release_readback()


def test_mixed_keys_persist_the_second_execution(tmp_path, execution):
    integration, record = execution
    record({"lane": "tp", "0": "rank"})
    [path] = tmp_path.glob("*.json")
    assert path.read_text() == json.dumps(integration.readback(), indent=2, sort_keys=True)

    record({"lane": "tp", 0: "rank"}, "compiled_hip_graph")
    latest = json.loads(path.read_text())["operators"]["logp"]
    assert latest["call_count"] == 2
    assert latest["execution_mode"] == "compiled_hip_graph"
    assert latest["provenance"]["result"] == {"0": "rank", "lane": "tp"}


def test_nested_json_keys_encode_deterministically(tmp_path, execution):
    integration, record = execution
    entries = [("lane", "tp"), (2, "integer"), (1.5, "float"), (True, "bool"), (None, "null")]
    expected = {"lane": "tp", "2": "integer", "1.5": "float", "true": "bool", "null": "null"}
    record([({"keys": dict(entries)},)])
    [path] = tmp_path.glob("*.json")
    before = path.read_bytes()

    record([({"keys": dict(reversed(entries))},)])
    assert path.read_bytes() == before
    integration._persist_readback()
    after = json.loads(path.read_bytes())
    assert after["operators"]["logp"]["call_count"] == 2
    assert after["operators"]["logp"]["provenance"]["result"] == [[{"keys": expected}]]
    assert path.read_text() == before.decode().replace('"call_count": 1', '"call_count": 2')


@pytest.mark.parametrize("problem", ["object", "cycle", "key-collision", "unsupported-key"])
def test_serialization_failure_invalidates_previous_readback(tmp_path, execution, problem):
    integration, record = execution
    first = {"lane": "tp"}
    record(first)
    [path] = tmp_path.glob("*.json")
    assert json.loads(path.read_bytes())["operators"]["logp"]["call_count"] == 1
    cycle = []
    cycle.append(cycle)
    invalid = {
        "object": ({"bad": object()}, TypeError),
        "cycle": ({"bad": cycle}, RecursionError),
        "key-collision": ({"0": "text", 0: "integer"}, ValueError),
        "unsupported-key": ({(0,): "tuple"}, TypeError),
    }
    result, error = invalid[problem]
    with pytest.raises(error):
        record(result)
    assert json.loads(path.read_bytes()) == {"readback_error": "failed to persist readback"}
    assert not list(tmp_path.glob(".*.tmp"))

    record(first)
    assert json.loads(path.read_bytes())["operators"]["logp"]["call_count"] == 3
    assert integration.readback()["operators"]["logp"]["call_count"] == 3


def test_temporary_write_failure_invalidates_previous_readback(tmp_path, execution, monkeypatch):
    integration, record = execution
    record({"lane": "tp"})
    [path] = tmp_path.glob("*.json")
    write = integration._write_readback_file

    def fail_payload_write(temporary, payload):
        if '"operators"' in payload:
            write(temporary, "{")
            raise OSError("injected write failure")
        write(temporary, payload)

    monkeypatch.setattr(integration, "_write_readback_file", fail_payload_write)
    with pytest.raises(OSError, match="injected write failure"):
        record({"lane": "pp"})
    assert json.loads(path.read_bytes()) == {"readback_error": "failed to persist readback"}
    assert not list(tmp_path.glob(".*.tmp"))


def test_duplicate_nan_keys_invalidate_previous_readback(tmp_path, execution):
    _, record = execution
    first, second = float("nan"), float("nan")
    record({first: "rank"})
    [path] = tmp_path.glob("*.json")
    assert json.loads(path.read_bytes())["operators"]["logp"]["provenance"]["result"] == {
        "NaN": "rank"
    }

    with pytest.raises(ValueError, match="duplicate JSON key after normalization: 'NaN'"):
        record({first: "rank", second: "rank"})
    assert json.loads(path.read_bytes()) == {"readback_error": "failed to persist readback"}


@pytest.mark.parametrize("writable", [True, False], ids=["writable-file", "read-only-file"])
def test_read_only_directory_preserves_error_and_invalidates_writable_readback(
    tmp_path, execution, writable
):
    _, record = execution
    record({"lane": "tp"})
    [path] = tmp_path.glob("*.json")
    before = path.read_bytes()
    path.chmod(0o644 if writable else 0o444)
    tmp_path.chmod(0o555)
    try:
        if os.access(tmp_path, os.W_OK):
            pytest.skip("requires enforced directory permissions")
        with pytest.raises(PermissionError) as failure:
            record({"lane": "pp"})
        if writable:
            assert json.loads(path.read_bytes()) == {
                "readback_error": "failed to persist readback"
            }, (failure.value, path.read_text())
        else:
            assert path.read_bytes() == before
        assert Path(failure.value.filename).match(f".{path.name}.*.tmp")
        assert not list(tmp_path.glob(".*.tmp"))
    finally:
        tmp_path.chmod(0o700)
        path.chmod(0o600)


def test_failed_readback_mkdir_clears_route_fingerprint(tmp_path, execution):
    integration, record = execution
    first = {"lane": "tp"}
    record(first)
    [path] = tmp_path.glob("*.json")
    original = tmp_path.with_name(tmp_path.name + "-saved")
    tmp_path.rename(original)
    tmp_path.touch()
    try:
        with pytest.raises(FileExistsError, match="File exists"):
            record({"lane": "pp"})
    finally:
        tmp_path.unlink()
        original.rename(tmp_path)

    record(first)
    assert integration.readback()["operators"]["logp"]["call_count"] == 3
    assert json.loads(path.read_bytes())["operators"]["logp"]["call_count"] == 3


def test_readback_target_directory_preserves_replace_error(tmp_path, execution):
    _, record = execution
    record({"lane": "tp"})
    [path] = tmp_path.glob("*.json")
    path.unlink()
    path.mkdir()
    (path / "keep").touch()
    with pytest.raises(IsADirectoryError) as failure:
        record({"lane": "pp"})

    assert failure.value.filename2 == str(path)
    assert Path(failure.value.filename).match(f".{path.name}.*.tmp")
    assert (path / "keep").is_file()
    assert not list(tmp_path.glob(".*.tmp"))


def test_staged_installation_with_explicit_empty_directory_stays_disabled(tmp_path):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="P/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    try:
        undos = []
        integration.stage_readback_installation(
            write_initial=True, add_undo=undos.append, directory=""
        )
        assert list(tmp_path.iterdir()) == []
        integration.publish_readback_installation(nullcontext)
        assert list(tmp_path.iterdir()) == []
        for undo in reversed(undos):
            undo()
        assert list(tmp_path.iterdir()) == []
    finally:
        integration.release_readback()


def test_staged_installation_with_whitespace_directory_stays_disabled(tmp_path):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="P/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    try:
        undos = []
        integration.stage_readback_installation(
            write_initial=True, add_undo=undos.append, directory="   "
        )
        assert list(tmp_path.iterdir()) == []
        integration.publish_readback_installation(nullcontext)
        assert list(tmp_path.iterdir()) == []
        for undo in reversed(undos):
            undo()
        assert list(tmp_path.iterdir()) == []
    finally:
        integration.release_readback()


def test_staged_installation_publishes_the_explicit_directory(tmp_path):
    selected = Operator()
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="P/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    try:
        undos = []
        integration.stage_readback_installation(
            write_initial=True, add_undo=undos.append, directory=str(tmp_path)
        )
        staged = list(tmp_path.iterdir())
        assert len(staged) == 1 and staged[0].name.startswith(".")
        integration.publish_readback_installation(nullcontext)
        [readback] = tmp_path.glob("*.json")
        payload = json.loads(readback.read_bytes())
        assert payload["framework"] == "megatron"
        assert payload["worker"]["pid"] == os.getpid()
    finally:
        integration.release_readback()
