# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
import os
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from rl_engine.integrations.common import state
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


@pytest.mark.parametrize("phase", ["logging", "staged-readback", "post-rename"])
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
    prepare = state._publish_megatron_install

    def interrupt(*args, **kwargs):
        parked.set()
        assert resume.wait(timeout=10)
        raise KeyboardInterrupt

    def stage_then_interrupt(integration, **kwargs):
        stage(integration, **kwargs)
        interrupt()

    def prepare_then_interrupt(transaction):
        prepare(transaction)
        interrupt()

    if phase == "logging":
        monkeypatch.setattr(install_module.logger, "info", interrupt)
    elif phase == "staged-readback":
        monkeypatch.setattr(
            MegatronIntegration, "stage_readback_installation", stage_then_interrupt
        )
    else:
        monkeypatch.setattr(state, "_publish_megatron_install", prepare_then_interrupt)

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
