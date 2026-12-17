# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
import inspect
import os
import signal
import subprocess
import sys
import threading
import traceback
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from rl_engine.integrations.common import state
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.orchestrators.miles import install as install_module
from rl_engine.runtime.plan import IntegrationPlan
from tests.integrations.orchestrators.miles import test_install as install_tests


@pytest.fixture(autouse=True)
def clean_megatron_registry(monkeypatch):
    for name in install_tests._ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    state.clear_active_integration("megatron")
    yield
    if state._STAGED is not None:
        state._release_megatron_install(state._STAGED)
    state.clear_active_integration("megatron")


@pytest.fixture
def megatron_stubs(monkeypatch):
    class LinearCrossEntropyModule:
        def forward(self, *args, **kwargs):
            return None

    names = (
        "megatron",
        "megatron.core",
        "megatron.core.transformer",
        "megatron.core.transformer.linear_cross_entropy",
    )
    modules = [types.ModuleType(name) for name in names]
    for module in modules[:-1]:
        module.__path__ = []
    modules[-1].LinearCrossEntropyModule = LinearCrossEntropyModule
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for parent, child in zip(modules[:-1], modules[1:], strict=True):
        setattr(parent, child.__name__.rsplit(".", 1)[-1], child)
    return types.SimpleNamespace(output_layer=LinearCrossEntropyModule)


class FakeAttention:
    def forward(self, hidden_states):
        return hidden_states


def _install(plan, readback_dir=None):
    return install_tests.install_from_config(
        install_tests._enabled_config(plan, readback_dir),
        attention_classes=[],
        ffn_classes=[],
    )


@pytest.mark.parametrize("phase", ["logging", "staged-readback", "before-commit"])
@pytest.mark.parametrize("reuse", [False, True], ids=["provider", "readback-backfill"])
def test_keyboard_interrupt_keeps_prepublication_state_invisible(
    monkeypatch, tmp_path, phase, reuse, megatron_stubs
):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    destination = str(tmp_path / "workers")
    plan = (
        install_tests._NATIVE_PLAN
        if reuse
        else IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="R/R")
    )
    existing = _install(plan) if reuse else None

    publication = importlib.import_module(megatron_runtime._provider_impl.__module__)
    backend_calls = []
    monkeypatch.setattr(publication, "_provider_impl", backend_calls.append)
    parked, resume = threading.Event(), threading.Event()
    stage = MegatronIntegration.stage_readback_installation

    def interrupt(*args, **kwargs):
        parked.set()
        assert resume.wait(timeout=10)
        raise KeyboardInterrupt

    def stage_then_interrupt(integration, **kwargs):
        stage(integration, **kwargs)
        interrupt()

    def interrupt_before_commit(transaction, check_sigint):
        interrupt()

    if phase == "logging":
        monkeypatch.setattr(install_module.logger, "info", interrupt)
    elif phase == "staged-readback":
        monkeypatch.setattr(
            MegatronIntegration, "stage_readback_installation", stage_then_interrupt
        )
    else:
        monkeypatch.setattr(state, "_publish_megatron_install", interrupt_before_commit)

    with ThreadPoolExecutor(max_workers=1) as executor:
        installer = executor.submit(_install, plan, destination)
        try:
            assert parked.wait(timeout=10)
            assert get_active_integration("megatron") is existing
            assert os.environ["RL_KERNEL_LOGP_CASE"] == "P/P"
            assert "RL_KERNEL_READBACK_DIR" not in os.environ
            if reuse:
                assert existing.matches_readback(None)
                assert not existing.matches_readback(destination)
            with pytest.raises(RuntimeError, match="production Megatron logp route"):
                publication.provider(object())
            assert backend_calls == []
        finally:
            resume.set()
        with pytest.raises(KeyboardInterrupt):
            installer.result(timeout=10)

    assert get_active_integration("megatron") is existing
    assert backend_calls == []
    if reuse:
        assert existing.matches_readback(None)
    assert not list(tmp_path.glob("**/*.tmp"))
    assert not list(tmp_path.glob("**/*.json"))


def test_reservation_interrupt_and_release_interrupt_wake_waiters(monkeypatch):
    original_event = threading.Event
    waiter_is_waiting = threading.Event()

    class TrackingEvent(original_event):
        def wait(self, timeout=None):
            waiter_is_waiting.set()
            return super().wait(timeout)

    monkeypatch.setattr(state, "Event", TrackingEvent)
    reserve = state._reserve_megatron_install
    original_lock = state._STATE_LOCK
    first_reserved, interrupt_first = threading.Event(), threading.Event()
    first_transaction = []
    reservation_count = 0
    reservation_lock = threading.Lock()

    def reserve_then_interrupt(transaction):
        nonlocal reservation_count
        with reservation_lock:
            reservation_count += 1
            first = reservation_count == 1
        reserve(transaction)
        if first:
            first_transaction.append(transaction)
            first_reserved.set()
            assert interrupt_first.wait(timeout=10)
            raise KeyboardInterrupt

    monkeypatch.setattr(state, "_reserve_megatron_install", reserve_then_interrupt)

    def enter_install():
        with state.megatron_installation():
            return threading.current_thread().name

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(enter_install)
        try:
            assert first_reserved.wait(timeout=10)
            second = executor.submit(enter_install)
            assert waiter_is_waiting.wait(timeout=10)
            interrupt_first.set()
            with pytest.raises(KeyboardInterrupt):
                first.result(timeout=10)
            assert second.result(timeout=10) is not None
        finally:
            interrupt_first.set()
            with original_lock:
                pending = first_transaction[0] if first_transaction else None
                if pending is not None and state._STAGED is pending:
                    state._STAGED = None
                if pending is not None:
                    pending.done.set()

    assert state._STAGED is None

    waiter_is_waiting.clear()
    owner_entered, release_owner = threading.Event(), threading.Event()
    release_started = threading.Event()
    release = state._release_megatron_install
    injected = threading.Event()
    owner_transaction = []

    class InterruptAfterUnoccupy:
        def __enter__(self):
            original_lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            original_lock.release()
            if release_started.is_set() and state._STAGED is None and not injected.is_set():
                injected.set()
                raise KeyboardInterrupt

    def interrupt_release(transaction):
        release_started.set()
        return release(transaction)

    monkeypatch.setattr(state, "_STATE_LOCK", InterruptAfterUnoccupy())
    monkeypatch.setattr(state, "_release_megatron_install", interrupt_release)

    def owner_install():
        with state.megatron_installation() as transaction:
            owner_transaction.append(transaction)
            owner_entered.set()
            assert release_owner.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        owner = executor.submit(owner_install)
        try:
            assert owner_entered.wait(timeout=10)
            waiter = executor.submit(enter_install)
            assert waiter_is_waiting.wait(timeout=10)
            release_owner.set()
            with pytest.raises(KeyboardInterrupt):
                owner.result(timeout=10)
            waiter.result(timeout=10)
        finally:
            release_owner.set()
            with original_lock:
                pending = owner_transaction[0] if owner_transaction else None
                if pending is not None and state._STAGED is pending:
                    state._STAGED = None
                if pending is not None:
                    pending.done.set()

    assert injected.is_set()
    assert state._STAGED is None


def test_patched_attention_and_output_layer_bypass_while_logger_is_blocked(
    monkeypatch, megatron_stubs
):
    monkeypatch.setattr(megatron_runtime, "_patch_strict_rocm_rope", lambda: None)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_attention_projections", lambda: None)
    output_layer_cls = megatron_stubs.output_layer
    output_marker = object()

    def native_output(instance, input_, *args, **kwargs):
        return output_marker

    monkeypatch.setattr(output_layer_cls, "forward", native_output)
    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="R/R")
    parked, resume = threading.Event(), threading.Event()

    def block_log(*args, **kwargs):
        parked.set()
        assert resume.wait(timeout=10)
        raise RuntimeError("logger failed")

    monkeypatch.setattr(install_module.logger, "info", block_log)

    with ThreadPoolExecutor(max_workers=1) as executor:
        installer = executor.submit(
            lambda: install_tests.install_from_config(
                install_tests._enabled_config(plan),
                attention_classes=[FakeAttention],
                ffn_classes=[],
            )
        )
        try:
            assert parked.wait(timeout=10)
            hidden = torch.zeros(1, 2)
            assert FakeAttention().forward(hidden) is hidden
            assert output_layer_cls().forward(hidden) is output_marker
            assert get_active_integration("megatron") is None
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="logger failed"):
            installer.result(timeout=10)

    assert FakeAttention.forward.__name__ == "forward"
    assert output_layer_cls.forward is native_output


def test_keyboard_interrupt_after_staged_writer_return_leaves_no_temporary_file(
    monkeypatch, tmp_path
):
    integration_cls = MegatronIntegration
    writer = integration_cls._write_readback_file

    def write_then_interrupt(integration, *args, **kwargs):
        writer(integration, *args, **kwargs)
        assert len(list(tmp_path.glob("*.tmp"))) == 1
        raise KeyboardInterrupt

    monkeypatch.setattr(integration_cls, "_write_readback_file", write_then_interrupt)
    plan = install_tests._NATIVE_PLAN
    config = install_tests._enabled_config(plan, str(tmp_path))

    with pytest.raises(KeyboardInterrupt):
        install_tests.install_from_config(config, attention_classes=[FakeAttention], ffn_classes=[])

    assert list(tmp_path.iterdir()) == []
    assert get_active_integration("megatron") is None


def test_interrupt_at_release_entry_wakes_waiter(monkeypatch):
    waiting, owner_ready, release_owner, interrupted = (threading.Event() for _ in range(4))
    installation = state.megatron_installation.__wrapped__
    lines, first_line = inspect.getsourcelines(installation)
    release_line = first_line + next(
        i for i, line in enumerate(lines) if line.strip() == "_release_megatron_install(tx)"
    )

    class WaiterEvent(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    monkeypatch.setattr(state, "Event", WaiterEvent)

    def trace(frame, event, arg):
        if frame.f_code is installation.__code__:
            if event == "line" and frame.f_lineno == release_line:
                interrupted.set()
                raise KeyboardInterrupt
            return trace
        return None

    def owner():
        sys.settrace(trace)
        try:
            with state.megatron_installation():
                owner_ready.set()
                assert release_owner.wait(timeout=10)
        finally:
            sys.settrace(None)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(owner)
        try:
            assert owner_ready.wait(timeout=10)
            waiter = executor.submit(_install, install_tests._NATIVE_PLAN)
            assert waiting.wait(timeout=10)
        finally:
            release_owner.set()
        with pytest.raises(KeyboardInterrupt):
            first.result(timeout=10)
        assert waiter.result(timeout=10) is get_active_integration("megatron")
    assert interrupted.is_set()
    assert state._STAGED is None


@pytest.mark.parametrize("phase", ["between-reads", "during-commit"])
def test_provider_reads_only_one_install_generation(monkeypatch, megatron_stubs, phase):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    provider = importlib.import_module(megatron_runtime._provider_impl.__module__)
    parked, resume, reader_started = (threading.Event() for _ in range(3))
    finalize = state._finalize_megatron_install
    get_active = state.get_active_integration
    routed = object()
    request = object()

    def standalone(*args, **kwargs):
        pytest.fail("provider bypassed the committed Megatron integration")

    def execute(integration, module, native, value, **kwargs):
        assert integration is get_active("megatron")
        assert module == "logp"
        assert value is request
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/R"
        return routed

    def read_integration(framework):
        integration = get_active(framework)
        if reader_started.is_set() and not parked.is_set():
            assert integration is None
            parked.set()
            assert resume.wait(timeout=10)
        return integration

    def finalize_then_wait(tx, check_sigint):
        parked.set()
        assert resume.wait(timeout=10)
        finalize(tx, check_sigint)

    def wait_for_generation(delay):
        reader_started.set()
        assert resume.wait(timeout=10)

    def read_provider():
        if phase == "between-reads":
            reader_started.set()
        return provider.provider(request)

    monkeypatch.setattr(provider, "_provider_impl", standalone)
    monkeypatch.setattr(MegatronIntegration, "execute", execute)
    if phase == "between-reads":
        monkeypatch.setattr(state, "get_active_integration", read_integration)
    else:
        monkeypatch.setattr(state, "_finalize_megatron_install", finalize_then_wait)
        monkeypatch.setattr(state, "sleep", wait_for_generation)

    plan = IntegrationPlan.from_case_ids(logp="R/R")
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            if phase == "between-reads":
                reader = executor.submit(read_provider)
                assert parked.wait(timeout=10)
                assert executor.submit(_install, plan).result(timeout=10) is not None
            else:
                installer = executor.submit(_install, plan)
                assert parked.wait(timeout=10)
                reader = executor.submit(read_provider)
                assert reader_started.wait(timeout=10)
                assert not reader.done()
        finally:
            resume.set()
        assert reader.result(timeout=10) is routed
        if phase == "during-commit":
            assert installer.result(timeout=10) is not None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fork_after_final_owner_check_preserves_vllm(monkeypatch, tmp_path, megatron_stubs):
    sibling = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=install_tests._NATIVE_PLAN,
        rl_kernel_operators={},
        readback_dir="",
    )
    state.set_active_integration("vllm", sibling)
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    before = {name: os.getenv(name) for name in install_tests._ENVIRONMENT_VARIABLES}
    check_owner = state.MegatronInstallTransaction.check_owner
    publish = state._publish_megatron_install
    child_pid = None

    def fork_after_check(tx):
        nonlocal child_pid
        check_owner(tx)
        if child_pid is None and sys._getframe(1).f_code is publish.__code__:
            assert not list(tmp_path.glob("*.json"))
            assert get_active_integration("vllm") is sibling
            child_pid = os.fork()
            if child_pid == 0:
                signal.alarm(15)

    monkeypatch.setattr(state.MegatronInstallTransaction, "check_owner", fork_after_check)
    try:
        try:
            integration = _install(IntegrationPlan.from_case_ids(logp="R/R"), str(tmp_path))
        except RuntimeError as error:
            if child_pid != 0:
                raise
            assert str(error) == "Installation interrupted by fork in child process"
            assert get_active_integration("vllm") is sibling
            assert get_active_integration("megatron") is None
            assert {name: os.getenv(name) for name in before} == before
            os._exit(0)
        assert child_pid not in (None, 0), "forked install returned in the child"
        _, status = os.waitpid(child_pid, 0)
        child_pid = None
        assert os.waitstatus_to_exitcode(status) == 0
        assert get_active_integration("vllm") is sibling
        assert get_active_integration("megatron") is integration
        assert os.getenv("RL_KERNEL_LOGP_CASE") == "R/R"
        assert len(list(tmp_path.glob("*.json"))) == 1
    except BaseException:
        if child_pid == 0:
            traceback.print_exc()
            os._exit(1)
        raise
    finally:
        if child_pid:
            os.waitpid(child_pid, 0)
        state.clear_active_integration("vllm")


@pytest.mark.parametrize("backfill", [False, True], ids=["fresh", "backfill"])
def test_putenv_audit_hook_reads_precommit_state(tmp_path, backfill):
    script = """
import os
import sys

from rl_engine.integrations.common import state
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.runtime.plan import IntegrationPlan

path, backfill = sys.argv[1], sys.argv[2] == "True"
os.environ.pop("RL_KERNEL_READBACK_DIR", None)
os.environ["RL_KERNEL_LOGP_CASE"] = "R/P"
integration = FrameworkOperatorIntegration(
    framework="megatron", target="training", plan=IntegrationPlan.from_case_ids(),
    rl_kernel_operators={}, readback_dir=None,
)
if backfill:
    state.set_active_integration("megatron", integration)
observations = []

def hook(event, arguments):
    if event == "os.putenv" and arguments[0] == b"RL_KERNEL_LOGP_CASE":
        observations.append((
            state.get_active_integration("megatron"),
            state.get_committed_env("RL_KERNEL_READBACK_DIR", ""),
            integration.matches_readback(None),
            integration.matches_readback(path),
        ))

sys.addaudithook(hook)
with state.megatron_installation() as tx:
    if backfill:
        tx.readback_backfill = (integration, path)
    else:
        tx.integration = integration
    tx.pending_env.update(RL_KERNEL_READBACK_DIR=path, RL_KERNEL_LOGP_CASE="R/R")

assert observations == [(integration if backfill else None, "", True, False)], observations
assert state.get_active_integration("megatron") is integration
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(backfill)],
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize("directory", [False, True], ids=["memory-only", "readback"])
def test_deferred_sigint_aborts_before_readback_replace(
    monkeypatch, tmp_path, directory, megatron_stubs
):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    native = megatron_stubs.output_layer.forward
    before = {name: os.getenv(name) for name in install_tests._ENVIRONMENT_VARIABLES}
    publish = state.MegatronInstallTransaction.publish_environment
    plan = IntegrationPlan.from_case_ids(logp="R/R")
    destination = str(tmp_path) if directory else None
    interrupted = []

    def publish_and_interrupt(tx):
        publish(tx)
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/R"
        signal.raise_signal(signal.SIGINT)
        interrupted.append(True)

    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                state.MegatronInstallTransaction, "publish_environment", publish_and_interrupt
            )
            patch.setattr(
                os, "replace", lambda *args: pytest.fail("readback must not be published")
            )
            with pytest.raises(KeyboardInterrupt):
                _install(plan, destination)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, handler)

    assert interrupted == [True]
    assert get_active_integration("megatron") is None
    assert state._STAGED is None
    assert {name: os.getenv(name) for name in before} == before
    assert megatron_stubs.output_layer.forward is native
    assert not list(tmp_path.iterdir())
    assert _install(plan, destination) is get_active_integration("megatron")


def test_sigint_after_checkpoint_rolls_back_before_replace(
    monkeypatch, request, tmp_path, megatron_stubs
):
    registered, unregistered = install_tests._track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    before = {name: os.getenv(name) for name in install_tests._ENVIRONMENT_VARIABLES}
    snapshot = state._PUBLISHED_SNAPSHOT
    native = megatron_stubs.output_layer.forward
    plan = IntegrationPlan.from_case_ids(logp="R/R")
    publish = FrameworkOperatorIntegration.publish_readback_installation
    lines, start = inspect.getsourcelines(publish)
    [replace_line] = [
        start + offset for offset, line in enumerate(lines) if line.strip() == "os.replace(*staged)"
    ]
    signals = []

    def before_replace(frame, event, arg):
        if event == "line" and frame.f_lineno == replace_line:
            assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/R"
            assert list(tmp_path.glob("*.tmp"))
            signals.append(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
        return before_replace

    def trace_publish(frame, event, arg):
        if event == "call" and frame.f_code is publish.__code__:
            return before_replace
        return None

    previous_trace = sys.gettrace()
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        sys.settrace(trace_publish)
        with pytest.raises(KeyboardInterrupt):
            _install(plan, str(tmp_path))
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        sys.settrace(previous_trace)
        signal.signal(signal.SIGINT, previous_handler)

    assert signals == [signal.SIGINT]
    assert not list(tmp_path.iterdir())
    assert state._PUBLISHED_SNAPSHOT is snapshot
    assert state._STAGED is None
    assert {name: os.getenv(name) for name in before} == before
    assert megatron_stubs.output_layer.forward is native
    assert registered and registered == unregistered
    assert _install(plan, str(tmp_path)) is get_active_integration("megatron")


def test_standalone_execution_provenance_keeps_selected_case_during_rollback(monkeypatch):
    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper

    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    provider = importlib.import_module(megatron_runtime._provider_impl.__module__)
    publish = state.MegatronInstallTransaction.publish_environment
    observed = []

    def publish_then_fail(tx):
        publish(tx)
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/R"
        observed.append(LinearLogpWrapper._mismatch_provenance())
        raise RuntimeError("abort publication")

    def execute(request):
        with pytest.raises(RuntimeError, match="abort publication"):
            with state.megatron_installation() as tx:
                tx.pending_env["RL_KERNEL_LOGP_CASE"] = "R/R"
        return observed[0]

    monkeypatch.setattr(state.MegatronInstallTransaction, "publish_environment", publish_then_fail)
    monkeypatch.setattr(provider, "_provider_impl", execute)
    provenance = provider.provider(object())
    assert provenance["case_id"] == "R/P"
    assert provenance["training_implementation"] != provenance["rollout_implementation"]
    assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/P"
    assert state._STAGED is None
