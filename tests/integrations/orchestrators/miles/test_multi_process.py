# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Each worker process installs into itself and leaves its own readback file."""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from rl_engine.integrations.common import state
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.orchestrators.miles.readback import audit_readbacks, main
from rl_engine.runtime.plan import IntegrationPlan

_WORKERS = 3


def _install_in_worker(directory: str, case: str, *, release: bool = False) -> None:
    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.integrations.orchestrators.miles.install import install_from_config
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention=case, ffn="P/P", logp="P/P")
    integration = install_from_config(
        MilesConfig(enabled=True, plan=plan, readback_dir=directory),
        attention_classes=[],
        ffn_classes=[],
    )
    if release:
        try:
            assert integration._persist_readback()
        finally:
            integration.release_readback()


def _run_workers(directory: str, case: str, count: int) -> list:
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_install_in_worker, args=(directory, case)) for _ in range(count)
    ]
    _start_and_join_workers(processes)
    return processes


def _start_and_join_workers(processes):
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=600)
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)
        if process.is_alive():
            process.kill()
            process.join(timeout=30)


def test_every_worker_writes_its_own_readback(tmp_path):
    processes = _run_workers(str(tmp_path), "P/P", _WORKERS)

    assert [process.exitcode for process in processes] == [0] * _WORKERS
    report = audit_readbacks(tmp_path, expected_workers=_WORKERS)
    assert report.healthy
    assert len({worker.pid for worker in report.workers}) == _WORKERS
    assert {worker.pid for worker in report.workers} == {process.pid for process in processes}


def test_missing_worker_is_detected(tmp_path):
    processes = _run_workers(str(tmp_path), "P/P", _WORKERS - 1)

    assert [process.exitcode for process in processes] == [0] * (_WORKERS - 1)
    report = audit_readbacks(tmp_path, expected_workers=_WORKERS)
    assert not report.healthy
    assert "expected 3 distinct workers, found 2" in report.problems


def _install_on_simulated_node(directory, node, rank):
    with (
        patch("socket.gethostname", return_value=node),
        patch("os.getpid", return_value=101),
        patch.dict(os.environ, RANK=str(rank)),
    ):
        _install_in_worker(directory, "P/R", release=True)


def test_same_pid_on_two_nodes_and_standalone_rollout(tmp_path, monkeypatch):
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_install_on_simulated_node, args=(str(tmp_path), node, rank))
        for rank, node in enumerate(("node.invalid", "node_invalid"))
    ]
    _start_and_join_workers(processes)

    assert [process.exitcode for process in processes] == [0, 0]
    assert main([str(tmp_path), "--expect-workers", "2", "--require-execution"]) == 0
    files = sorted(tmp_path.glob("megatron-training-101--*.json"))
    assert len(files) == 2
    workers = [json.loads(path.read_bytes())["worker"] for path in files]
    assert {worker["global_rank"] for worker in workers} == {0, 1}
    assert len({worker["node_key"] for worker in workers}) == 2

    from rl_engine.integrations.common.state import clear_active_integration

    for key in ("ATTENTION", "FFN", "LOGP"):
        monkeypatch.setenv(f"RL_KERNEL_{key}_CASE", "P/P")
    training_dir = tmp_path / "launcher"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(training_dir))
    try:
        _install_in_worker(str(training_dir), "P/R", release=True)
        env = {**os.environ, "RL_KERNEL_VLLM_INTEGRATION": "1"}
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; "
                "from rl_engine.integrations.engines.rollout.vllm import runtime; "
                "plans = []; "
                "runtime.install_vllm_integration = plans.append; "
                "runtime.register_vllm_plugin(); "
                "[plan] = plans; "
                "assert plan.implementation_for('attention', 'rollout').value == 'rl_kernel'; "
                "print(json.dumps(plan.to_dict()))",
            ],
            env=env,
            text=True,
            timeout=120,
        )
        [training_file] = training_dir.glob("*.json")
        assert json.loads(output.splitlines()[-1]) == json.loads(training_file.read_bytes())["plan"]
    finally:
        clear_active_integration("megatron")


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_forked_process_gets_a_fresh_readback_identity(tmp_path):
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(),
        rl_kernel_operators={},
        readback_dir=str(tmp_path),
    )
    try:
        assert integration._persist_readback()
        [parent_file] = tmp_path.glob("*.json")
        parent = json.loads(parent_file.read_bytes())["worker"]
        assert integration._persist_readback()
        assert list(tmp_path.glob("*.json")) == [parent_file]

        process = multiprocessing.get_context("fork").Process(target=integration._persist_readback)
        _start_and_join_workers([process])

        assert process.exitcode == 0
        [child_file] = set(tmp_path.glob("*.json")) - {parent_file}
        child = json.loads(child_file.read_bytes())["worker"]
        assert child["pid"] == process.pid
        assert child["node_key"] == parent["node_key"]
        assert child["process_id"] != parent["process_id"]
    finally:
        integration.release_readback()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_forked_worker_must_execute_its_own_routes(tmp_path):
    def operator():
        return None

    operator.backend_id = "rlkernel.test.logp"
    operator.provenance = {"runtime_platform": "cuda"}
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": operator},
        readback_dir=str(tmp_path),
    )
    try:
        integration.record_installed_hook("logp", "test_hook")
        integration.record_profile_call("logp")
        integration.execute("logp", operator)
        integration.execute("logp", operator)
        assert integration._persist_readback()
        assert audit_readbacks(tmp_path, expected_workers=1, require_execution=True).healthy

        def write_child_evidence():
            assert integration._persist_readback()
            assert not integration.readback()["profile_calls"]
            with pytest.raises(RuntimeError, match="zero calls: logp"):
                integration.assert_strict_ready()

        process = multiprocessing.get_context("fork").Process(target=write_child_evidence)
        _start_and_join_workers([process])

        assert process.exitcode == 0
        report = audit_readbacks(tmp_path, expected_workers=2, require_execution=True)
        assert not report.healthy
        [child] = [worker for worker in report.workers if worker.pid == process.pid]
        assert child.hooks == ("logp",)
        assert child.operators == {}
        assert any("never executed" in problem for problem in child.problems), child.problems
        assert integration.readback()["operators"]["logp"]["call_count"] == 2
    finally:
        integration.release_readback()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_forked_worker_writes_with_contended_parent_locks(tmp_path):
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(),
        rl_kernel_operators={},
        readback_dir=str(tmp_path),
    )
    locked, release = threading.Event(), threading.Event()

    def hold_locks():
        with integration._lock, state._LOCK:
            locked.set()
            release.wait(timeout=15)

    def write_child_readback():
        assert state.get_active_integration("megatron") is integration
        assert integration._persist_readback()

    state.set_active_integration("megatron", integration)
    holder = threading.Thread(target=hold_locks)
    holder.start()
    process = multiprocessing.get_context("fork").Process(target=write_child_readback)
    try:
        assert locked.wait(timeout=5)
        try:
            process.start()
            assert holder.is_alive()
        finally:
            release.set()
            holder.join(timeout=5)
        process.join(timeout=10)
        assert process.exitcode == 0
        [child_file] = tmp_path.glob(f"megatron-training-{process.pid}--*.json")
        assert json.loads(child_file.read_bytes())["worker"]["pid"] == process.pid
    finally:
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(timeout=5)
        state.clear_active_integration("megatron")
        integration.release_readback()


def test_empty_hostname_readback_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "")
    _install_in_worker(str(tmp_path), "P/P", release=True)

    report = audit_readbacks(tmp_path, expected_workers=1, require_execution=True)
    assert report.healthy, report.to_dict()
    [worker] = report.workers
    assert worker.worker["node"] == ""
