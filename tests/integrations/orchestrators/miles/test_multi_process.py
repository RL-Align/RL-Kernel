# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Each worker process installs into itself and leaves its own readback file."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import traceback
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
def test_forked_worker_writes_with_contended_parent_readback_lock(tmp_path):
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(),
        rl_kernel_operators={},
        readback_dir=str(tmp_path),
    )
    locked, release = threading.Event(), threading.Event()

    def hold_locks():
        with integration._lock:
            locked.set()
            release.wait(timeout=15)

    def write_child_readback():
        assert state._PUBLISHED_SNAPSHOT["megatron"].pid == os.getpid()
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
        assert state._PUBLISHED_SNAPSHOT["megatron"].pid == os.getpid()
        [child_file] = tmp_path.glob(f"megatron-training-{process.pid}--*.json")
        assert json.loads(child_file.read_bytes())["worker"]["pid"] == process.pid
    finally:
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(timeout=5)
        state.clear_active_integration("megatron")
        integration.release_readback()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
@pytest.mark.parametrize("during_patch", [True, False], ids=["patch", "registration"])
def test_fork_during_megatron_install_discards_pending_patches(tmp_path, monkeypatch, during_patch):
    from rl_engine.integrations.engines.train.megatron import runtime
    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.integrations.orchestrators.miles.install import install_from_config

    class Attention:
        def forward(self, value):
            return value

    directory = str(tmp_path)
    config = MilesConfig(enabled=True, plan=IntegrationPlan.from_case_ids(), readback_dir=directory)
    native_forward = Attention.forward
    patch_forward = runtime._patch_forward
    publish = state._publish_megatron_install

    def install():
        return install_from_config(config, attention_classes=[Attention], ffn_classes=[])

    def fork_child(integration):
        assert Attention.forward is not native_forward
        assert state.get_active_integration("megatron") is None
        assert Attention().forward("parent") == "parent"
        assert integration.readback()["operators"] == {}

        def reinstall():
            assert Attention.forward is native_forward
            assert not hasattr(Attention, runtime._PATCH_MARKER)
            assert state.get_active_integration("megatron") is None
            assert not integration._persist_readback()
            monkeypatch.setattr(runtime, "_patch_forward", patch_forward)
            monkeypatch.setattr(state, "_publish_megatron_install", publish)
            child_integration = install()
            assert child_integration is not integration
            assert child_integration.readback()["operators"] == {}

        process = multiprocessing.get_context("fork").Process(target=reinstall)
        _start_and_join_workers([process])
        assert process.exitcode == 0
        [child_file] = tmp_path.glob(f"megatron-training-{process.pid}--*.json")
        assert json.loads(child_file.read_bytes())["operators"] == {}

    def patch_then_fork(cls, *, integration, module):
        patch_forward(cls, integration=integration, module=module)
        fork_child(integration)

    def fork_then_publish(tx, check_sigint):
        fork_child(tx.integration)
        publish(tx, check_sigint)

    if during_patch:
        monkeypatch.setattr(runtime, "_patch_forward", patch_then_fork)
    else:
        monkeypatch.setattr(state, "_publish_megatron_install", fork_then_publish)
    try:
        integration = install()
        assert state.get_active_integration("megatron") is integration
        assert Attention.forward is not native_forward
        assert Attention().forward("parent") == "parent"
        assert integration.readback()["operators"]["attention"]["call_count"] == 1
    finally:
        integration = state.get_active_integration("megatron")
        if integration is not None:
            integration.release_readback()
        state.clear_active_integration("megatron")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize(
    "fork_point", ["marker", "before_publish", "owner_checked", "before_readback", "after_readback"]
)
def test_fork_resume_aborts_install_and_retries_once(tmp_path, monkeypatch, fork_point):
    from rl_engine.integrations.engines.train.megatron import runtime
    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.integrations.orchestrators.miles.install import install_from_config

    child_pid = None
    publish = state._publish_megatron_install
    check_owner = state.MegatronInstallTransaction.check_owner
    readback_dir = tmp_path / "readbacks"
    config = MilesConfig(
        enabled=True, plan=IntegrationPlan.from_case_ids(), readback_dir=str(readback_dir)
    )
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path / "original"))

    def fork_here():
        nonlocal child_pid
        child_pid = os.fork()
        if child_pid == 0:
            signal.alarm(30)

    class ForkOnMarker(type):
        def __setattr__(cls, name, value):
            super().__setattr__(name, value)
            if name == runtime._PATCH_MARKER and fork_point == "marker" and child_pid is None:
                fork_here()

    class Attention(metaclass=ForkOnMarker):
        def forward(self, value):
            return value

    def fork_then_publish(tx, check_sigint):
        if fork_point == "before_publish" and child_pid is None:
            fork_here()
        publish(tx, check_sigint)

    def check_owner_then_fork(transaction):
        check_owner(transaction)
        if child_pid is None and sys._getframe(1).f_code is publish.__code__:
            fork_here()

    stage = runtime.MegatronIntegration.stage_readback_installation

    def stage_readback_then_fork(integration, **kwargs):
        if child_pid is None and fork_point == "before_readback":
            fork_here()
        stage(integration, **kwargs)
        if child_pid is None and fork_point == "after_readback":
            fork_here()

    def install():
        return install_from_config(config, attention_classes=[Attention], ffn_classes=[])

    if fork_point == "owner_checked":
        monkeypatch.setattr(state.MegatronInstallTransaction, "check_owner", check_owner_then_fork)
    elif fork_point in ("before_readback", "after_readback"):
        monkeypatch.setattr(
            runtime.MegatronIntegration, "stage_readback_installation", stage_readback_then_fork
        )
    native_forward = Attention.forward
    monkeypatch.setattr(state, "_publish_megatron_install", fork_then_publish)
    try:
        try:
            integration = install()
        except RuntimeError as error:
            if child_pid != 0:
                raise
            assert str(error) == "Installation interrupted by fork in child process"
        else:
            assert child_pid != 0, "interrupted install returned in the child"

        if child_pid == 0:
            assert "megatron" not in state._PUBLISHED_SNAPSHOT
            assert state.get_active_integration("megatron") is None
            assert Attention.forward is native_forward
            assert not hasattr(Attention, runtime._PATCH_MARKER)
            assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path / "original")
            child_integration = install()
            assert state.get_active_integration("megatron") is child_integration
            assert getattr(Attention, runtime._PATCH_MARKER) is native_forward
            assert Attention().forward("child") == "child"
            assert child_integration.readback()["operators"]["attention"]["call_count"] == 1
            os._exit(0)

        assert child_pid is not None
        pid, child_status = os.waitpid(child_pid, 0)
        child_pid = None
        assert os.waitstatus_to_exitcode(child_status) == 0
        assert state.get_active_integration("megatron") is integration
        assert getattr(Attention, runtime._PATCH_MARKER) is native_forward
        assert Attention().forward("parent") == "parent"
        assert integration.readback()["operators"]["attention"]["call_count"] == 1
        [child_file] = readback_dir.glob(f"megatron-training-{pid}--*.json")
        assert json.loads(child_file.read_bytes())["operators"]["attention"]["call_count"] == 1
    except BaseException:
        if child_pid == 0:
            traceback.print_exc()
            os._exit(1)
        raise
    finally:
        if child_pid:
            os.waitpid(child_pid, 0)
        integration = state.get_active_integration("megatron")
        if integration is not None:
            integration.release_readback()
        state.clear_active_integration("megatron")


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_fork_rolls_back_megatron_install_in_another_thread(monkeypatch):
    from rl_engine.integrations.engines.train.megatron import runtime

    class Attention:
        def forward(self, value):
            return value

    patched, finish_install, starting_fork, fork_returned = (threading.Event() for _ in range(4))
    patch_forward = runtime._patch_forward
    native_forward = Attention.forward

    def patch_and_wait(cls, *, integration, module):
        patch_forward(cls, integration=integration, module=module)
        patched.set()
        assert finish_install.wait(timeout=10)

    def install():
        runtime.install_megatron_integration(
            IntegrationPlan.from_case_ids(), attention_classes=[Attention], ffn_classes=[]
        )

    def check_inherited_install():
        assert Attention.forward is native_forward
        assert not hasattr(Attention, runtime._PATCH_MARKER)
        assert state.get_active_integration("megatron") is None

    process = multiprocessing.get_context("fork").Process(target=check_inherited_install)

    def start_child():
        starting_fork.set()
        process.start()
        fork_returned.set()

    monkeypatch.setattr(runtime, "_patch_forward", patch_and_wait)
    installer = threading.Thread(target=install)
    forker = threading.Thread(target=start_child)
    installer.start()
    try:
        assert patched.wait(timeout=5)
        forker.start()
        assert starting_fork.wait(timeout=5)
        assert fork_returned.wait(timeout=5)
        assert installer.is_alive()
    finally:
        finish_install.set()
        installer.join(timeout=5)
        if forker.ident is not None:
            forker.join(timeout=5)
        if process.pid is not None:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        state.clear_active_integration("megatron")

    assert not installer.is_alive()
    assert not forker.is_alive()
    assert process.exitcode == 0


def test_empty_hostname_readback_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "")
    _install_in_worker(str(tmp_path), "P/P", release=True)

    report = audit_readbacks(tmp_path, expected_workers=1, require_execution=True)
    assert report.healthy, report.to_dict()
    [worker] = report.workers
    assert worker.worker["node"] == ""
