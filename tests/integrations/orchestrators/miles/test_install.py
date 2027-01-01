# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import argparse
import atexit
import builtins
import importlib
import importlib.util
import io
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from pathlib import Path

import pytest
import torch

from rl_engine.backends.cuda.gemm.det_gemm import _EXT_AVAILABLE as _STRICT_GEMM_AVAILABLE
from rl_engine.integrations.common import state
from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
from rl_engine.integrations.engines.train.megatron.runtime import install_megatron_integration
from rl_engine.integrations.orchestrators.miles import install as install_module
from rl_engine.integrations.orchestrators.miles.config import (
    CALLBACK_CASE_FIELDS,
    CALLBACK_ENABLED_FIELD,
    CALLBACK_READBACK_FIELD,
    MilesConfig,
)
from rl_engine.integrations.orchestrators.miles.install import (
    CUSTOM_MEGATRON_INIT_PATH,
    callback_arguments,
    custom_megatron_init,
    install_from_config,
)
from rl_engine.runtime.plan import IntegrationPlan

_NATIVE_PLAN = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
_ENVIRONMENT_VARIABLES = (
    "RL_KERNEL_MILES_INTEGRATION",
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_READBACK_DIR",
)


def _wait_for_install_checkpoint(installer, checkpoint, *, timeout=60):
    installer.add_done_callback(lambda _: checkpoint.set())
    reached = checkpoint.wait(timeout=timeout)
    if installer.done():
        installer.result()
        pytest.fail("installation finished before reaching the logging checkpoint")
    return reached


def test_install_checkpoint_forwards_early_exception():
    def install():
        raise RuntimeError("early installer failure")

    with ThreadPoolExecutor(max_workers=1) as executor:
        installer = executor.submit(install)
        with pytest.raises(RuntimeError, match="early installer failure"):
            _wait_for_install_checkpoint(installer, threading.Event())


class _FakeAttention(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states


def _stub_megatron_modules(make_module):
    """Provide the Megatron surface the runtime patches in isolation."""

    class ColumnParallelLinear:
        def _forward_impl(self, *args, **kwargs): ...

    class RowParallelLinear:
        def _forward_impl(self, *args, **kwargs): ...

    class SelfAttention:
        def __init__(self, *args, **kwargs): ...

    class LinearCrossEntropyModule:
        def forward(self, *args, **kwargs): ...

    def replace_sharded_keys(state_dict, *_args):
        return state_dict

    make_module(
        "megatron.core.tensor_parallel.layers",
        ColumnParallelLinear=ColumnParallelLinear,
        RowParallelLinear=RowParallelLinear,
    )
    make_module("megatron.core.transformer.attention", SelfAttention=SelfAttention)
    make_module(
        "megatron.core.transformer.linear_cross_entropy",
        LinearCrossEntropyModule=LinearCrossEntropyModule,
    )
    make_module(
        "megatron.core.dist_checkpointing.strategies.torch",
        _replace_sharded_keys_with_state_dict_keys=replace_sharded_keys,
    )


@pytest.fixture(autouse=True)
def _clean_megatron_registry(monkeypatch):
    for name in _ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    clear_active_integration("megatron")
    try:
        yield
    finally:
        clear_active_integration("megatron")


@pytest.fixture(autouse=True)
def _framework_stubs(monkeypatch, request):
    canonical = "canonical_checkpoint" in request.fixturenames
    if not canonical and importlib.util.find_spec("megatron") is not None:
        yield
        return

    packages = ("megatron",)

    def framework_modules():
        return {
            name: module
            for name, module in sys.modules.copy().items()
            if name.partition(".")[0] in packages
        }

    original = framework_modules()
    stubs = {}
    with monkeypatch.context() as modules:
        for name in original:
            modules.delitem(sys.modules, name)

        def make_module(name, **attrs):
            if name not in stubs:
                module = stubs[name] = types.ModuleType(name)
                modules.setitem(sys.modules, name, module)
                parent, _, child = name.rpartition(".")
                if parent:
                    setattr(make_module(parent, __path__=[]), child, module)
            module = stubs[name]
            vars(module).update(attrs)
            return module

        _stub_megatron_modules(make_module)
        try:
            yield make_module
        finally:
            active = framework_modules()
            for name in active.keys() - stubs.keys():
                del sys.modules[name]

    assert framework_modules() == original
    assert active == stubs


def _enabled_config(
    plan: IntegrationPlan,
    readback_dir: str | None = None,
    *,
    readback_disabled: bool = False,
) -> MilesConfig:
    return MilesConfig(
        enabled=True,
        plan=plan,
        readback_dir=readback_dir,
        readback_disabled=readback_disabled,
    )


def _disabled_config() -> MilesConfig:
    return MilesConfig(enabled=False, plan=_NATIVE_PLAN, readback_dir=None)


def _callback_args(**overrides):
    values = {
        "rl_kernel_miles_enabled": None,
        "rl_kernel_attention_case": None,
        "rl_kernel_ffn_case": None,
        "rl_kernel_logp_case": None,
        "rl_kernel_readback_dir": None,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _assert_failed_install_restores_environment(monkeypatch, previous, install):
    if previous is not None:
        for name in ("RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_READBACK_DIR"):
            monkeypatch.setenv(name, previous)
    snapshot = dict(os.environ)

    def failing_install(*args, **kwargs):
        assert dict(os.environ) == snapshot
        assert kwargs["plan"] == _NATIVE_PLAN
        raise RuntimeError("install failed")

    monkeypatch.setattr(install_module, "initialize_from_environment", failing_install)
    monkeypatch.setattr(install_module, "install_megatron_integration", failing_install)

    with pytest.raises(RuntimeError, match="install failed"):
        install()

    assert dict(os.environ) == snapshot


def _track_readback_registrations(monkeypatch, request):
    """Wrap the real ``atexit`` hooks and record only integration readback callbacks.

    PyTorch registers its own exit hooks while these tests run: the first operator
    call imports ``torch._dynamo``, which registers ``dump_compile_times`` and
    ``_log_traced_frames``.  Such callbacks must still reach the real registry
    untouched, so they pass through and stay out of the recorded lists.
    """

    registered, unregistered = [], []
    real_register, real_unregister = atexit.register, atexit.unregister

    def is_readback(callback):
        return getattr(callback, "__name__", None) == "_persist_readback"

    def register(callback, *args, **kwargs):
        if is_readback(callback):
            registered.append(callback)
        return real_register(callback, *args, **kwargs)

    def unregister(callback, *args, **kwargs):
        if is_readback(callback):
            unregistered.append(callback)
        return real_unregister(callback, *args, **kwargs)

    def release_pending():
        for callback in registered:
            if callback not in unregistered:
                real_unregister(callback)

    monkeypatch.setattr(atexit, "register", register)
    monkeypatch.setattr(atexit, "unregister", unregister)
    request.addfinalizer(release_pending)
    return registered, unregistered


def test_disabled_config_keeps_process_native(tmp_path):
    config = MilesConfig(enabled=False, plan=_NATIVE_PLAN, readback_dir=str(tmp_path))

    assert install_from_config(config) is None
    assert get_active_integration("megatron") is None
    assert list(tmp_path.iterdir()) == []


def test_enabled_plan_installs_and_registers():
    integration = install_from_config(
        _enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[]
    )

    assert integration is not None
    assert integration.plan == _NATIVE_PLAN
    assert get_active_integration("megatron") is integration


def test_reinstall_same_plan_is_idempotent():
    config = _enabled_config(_NATIVE_PLAN)

    first = install_from_config(config, attention_classes=[], ffn_classes=[])
    second = install_from_config(config, attention_classes=[], ffn_classes=[])

    assert first is second


def test_concurrent_conflicting_install_cannot_redirect_readback(tmp_path, monkeypatch):
    first_dir, conflicting_dir = tmp_path / "first", tmp_path / "conflicting"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(first_dir))
    patching, attempting, finish_first = (threading.Event() for _ in range(3))
    patch_forward = megatron_runtime._patch_forward

    class ObservedEvent(threading.Event):
        def wait(self, timeout=None):
            attempting.set()
            return super().wait(timeout)

    class Attention(_FakeAttention):
        pass

    def hold_forward(cls, **kwargs):
        patching.set()
        assert finish_first.wait(timeout=10)
        patch_forward(cls, **kwargs)

    def install_first():
        return install_from_config(
            _enabled_config(_NATIVE_PLAN),
            attention_classes=[Attention],
            ffn_classes=[],
        )

    def install_conflicting():
        return install_from_config(
            _enabled_config(_NATIVE_PLAN, str(conflicting_dir)),
            attention_classes=[],
            ffn_classes=[],
        )

    monkeypatch.setattr(state, "Event", ObservedEvent)
    monkeypatch.setattr(megatron_runtime, "_patch_forward", hold_forward)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(install_first)
        try:
            assert patching.wait(timeout=10)
            conflicting = executor.submit(install_conflicting)
            assert attempting.wait(timeout=10)
            directory_during_install = os.environ["RL_KERNEL_READBACK_DIR"]
        finally:
            finish_first.set()
        integration = first.result(timeout=10)
        try:
            assert directory_during_install == str(first_dir)
            with pytest.raises(RuntimeError, match="another readback directory"):
                conflicting.result(timeout=10)
            assert get_active_integration("megatron") is integration
            [readback] = first_dir.glob("*.json")
            assert json.loads(readback.read_bytes())["installed_hooks"]["attention"]
            assert not conflicting_dir.exists()
            assert os.environ["RL_KERNEL_READBACK_DIR"] == str(first_dir)
        finally:
            integration.release_readback()


@pytest.mark.parametrize("readback", ["path", "disabled"])
def test_reinstall_same_plan_and_readback_is_idempotent(tmp_path, readback):
    config = (
        _enabled_config(_NATIVE_PLAN, readback_disabled=True)
        if readback == "disabled"
        else _enabled_config(_NATIVE_PLAN, readback_dir=str(tmp_path))
    )

    first = install_from_config(config, attention_classes=[], ffn_classes=[])
    second = install_from_config(config, attention_classes=[], ffn_classes=[])

    assert first is second


def test_reinstall_different_plan_raises():
    install_from_config(_enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[])
    rerouted = IntegrationPlan.from_case_ids(attention="P/R", ffn="P/P", logp="P/P")

    with pytest.raises(RuntimeError, match="already installed with another plan"):
        install_from_config(_enabled_config(rerouted), attention_classes=[], ffn_classes=[])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("path", False), (None, True)),
        ((None, True), (None, False)),
        ((None, True), ("path", False)),
    ],
    ids=["path-then-disabled", "disabled-then-inherit", "disabled-then-path"],
)
def test_reinstall_same_plan_with_different_readback_raises(tmp_path, first, second):
    def config(mode):
        name, disabled = mode
        return _enabled_config(
            _NATIVE_PLAN,
            readback_dir=None if name is None else str(tmp_path / name),
            readback_disabled=disabled,
        )

    install_from_config(config(first), attention_classes=[], ffn_classes=[])

    with pytest.raises(RuntimeError, match="another readback directory"):
        install_from_config(config(second), attention_classes=[], ffn_classes=[])


def test_dynamic_reinstall_after_exporting_readback_directory_is_idempotent(monkeypatch, tmp_path):
    config = _enabled_config(_NATIVE_PLAN)
    first = install_from_config(config, attention_classes=[], ffn_classes=[])
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    second = install_from_config(config, attention_classes=[], ffn_classes=[])

    assert first is second
    assert first.matches_readback(None)


def test_pinned_reinstall_matches_the_explicit_path(monkeypatch, tmp_path):
    first, second = str(tmp_path / "first"), str(tmp_path / "second")
    integration = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=first
    )

    assert integration.matches_readback(first)
    with pytest.raises(RuntimeError, match="another readback directory"):
        install_megatron_integration(
            _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=second
        )
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", second)
    reinstall = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=first
    )
    assert reinstall is integration
    integration.release_readback()


def test_disabled_config_conflicts_with_active_integration():
    install_from_config(_enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[])

    with pytest.raises(RuntimeError, match="disabled but a Megatron integration"):
        install_from_config(_disabled_config())


def test_custom_megatron_init_disabled_stays_native(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "0")

    assert custom_megatron_init(None) is None
    assert get_active_integration("megatron") is None


def test_custom_megatron_init_disabled_conflicts_with_active_integration():
    install_from_config(_enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[])

    with pytest.raises(RuntimeError, match="disabled but a Megatron integration"):
        custom_megatron_init(_callback_args(rl_kernel_miles_enabled="0"))
    with pytest.raises(RuntimeError, match="disabled but a Megatron integration"):
        custom_megatron_init(None)


def test_custom_megatron_init_enabled_installs(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "1")
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "P/P")
    monkeypatch.setenv("RL_KERNEL_FFN_CASE", "P/P")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: ())
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: ())

    integration = custom_megatron_init(None)

    assert integration is not None
    assert get_active_integration("megatron") is integration


def test_custom_megatron_init_logs_the_installed_plan(monkeypatch, caplog):
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "1")
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: ())
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: ())

    with caplog.at_level(logging.INFO):
        custom_megatron_init(None)

    assert (
        "miles integration installed: plan={'attention': 'P/P', 'ffn': 'P/P', 'logp': 'P/P'} "
        "readback_dir=None"
    ) in caplog.text


def test_rl_kernel_logprob_records_hook_and_readback_file(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="R/P")

    integration = install_from_config(_enabled_config(plan), attention_classes=[], ffn_classes=[])

    hooks = integration.readback()["installed_hooks"]
    assert "logp" in hooks
    assert "attention" not in hooks
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert files[0].name.startswith("megatron-training-")


def test_callback_empty_readback_does_not_fall_back_to_environment(monkeypatch, tmp_path):
    env_readback = tmp_path / "from-env"
    env_readback.mkdir()
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(env_readback))
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: ())
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: ())
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="R/P",
        rl_kernel_readback_dir="",
    )

    integration = custom_megatron_init(args)

    assert integration is not None
    assert integration.matches_readback("")
    assert not integration.matches_readback(None)
    assert "RL_KERNEL_READBACK_DIR" not in os.environ
    assert list(env_readback.iterdir()) == []


def test_explicit_empty_readback_is_disabled_and_idempotent(monkeypatch, tmp_path):
    env_readback = tmp_path / "from-env"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(env_readback))

    integration = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=""
    )

    assert integration.matches_readback("")
    assert not integration.matches_readback(None)
    integration._persist_readback()
    reinstall = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=""
    )

    assert reinstall is integration
    assert not env_readback.exists()
    with pytest.raises(RuntimeError, match="another readback directory"):
        install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])


def test_null_callback_readback_follows_changes_to_the_environment(monkeypatch, request, tmp_path):
    registrations, _ = _track_readback_registrations(monkeypatch, request)
    config = MilesConfig.resolve(_callback_args(rl_kernel_miles_enabled="1"))
    integration = install_from_config(config, attention_classes=[], ffn_classes=[])
    first, second = tmp_path / "first", tmp_path / "second"

    assert integration.matches_readback(None)
    integration.attention(lambda payload: payload, "x")
    assert registrations == []
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(first))
    integration.attention(lambda payload: payload, "x")

    [readback] = first.iterdir()
    payload = json.loads(readback.read_text(encoding="utf-8"))
    assert payload["operators"]["attention"]["call_count"] == 2
    assert registrations == [integration._persist_readback]

    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(second))
    integration.attention(lambda payload: payload, "x")
    assert not integration.matches_readback(str(first))
    assert not integration.matches_readback(str(second))
    [new_readback] = second.iterdir()
    assert new_readback.name == readback.name
    assert json.loads(new_readback.read_text())["operators"]["attention"]["call_count"] == 3

    reinstall = install_from_config(
        MilesConfig.resolve(_callback_args(rl_kernel_miles_enabled="1")),
        attention_classes=[],
        ffn_classes=[],
    )
    assert reinstall is integration
    assert registrations == [integration._persist_readback]


@pytest.mark.parametrize("pin_first", [False, True])
def test_inherited_and_pinned_readback_conflict_even_at_the_same_path(
    monkeypatch, tmp_path, pin_first
):
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(first))
    inherited = MilesConfig(enabled=True, plan=_NATIVE_PLAN, readback_dir=None)
    pinned = MilesConfig(enabled=True, plan=_NATIVE_PLAN, readback_dir=str(first))
    initial, conflicting = (pinned, inherited) if pin_first else (inherited, pinned)
    integration = install_from_config(initial, attention_classes=[], ffn_classes=[])

    with pytest.raises(RuntimeError, match="another readback directory"):
        install_from_config(conflicting, attention_classes=[], ffn_classes=[])

    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(second))
    integration.attention(lambda value: value, "x")
    destination = first if pin_first else second
    [readback] = destination.glob("*.json")
    assert json.loads(readback.read_bytes())["operators"]["attention"]["call_count"] == 1
    if pin_first:
        assert not second.exists()


def test_explicit_callback_directory_stays_pinned(monkeypatch, tmp_path):
    pinned, inherited = tmp_path / "pinned", tmp_path / "inherited"
    config = MilesConfig.resolve(
        _callback_args(rl_kernel_miles_enabled="1", rl_kernel_readback_dir=str(pinned))
    )
    integration = install_from_config(config, attention_classes=[], ffn_classes=[])

    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(inherited))
    integration.attention(lambda payload: payload, "x")

    [readback] = pinned.iterdir()
    assert json.loads(readback.read_text())["operators"]["attention"]["call_count"] == 1
    assert not inherited.exists()
    assert integration.matches_readback(str(pinned))
    assert not integration.matches_readback(None)


def test_failed_readback_write_is_retried_for_the_same_route(monkeypatch, tmp_path):
    integration = install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])
    destination = tmp_path / "readback"
    destination.touch()
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(destination))

    with pytest.raises(FileExistsError):
        integration.attention(lambda payload: payload, "x")

    destination.unlink()
    integration.attention(lambda payload: payload, "x")
    [readback] = destination.iterdir()
    assert json.loads(readback.read_text())["operators"]["attention"]["call_count"] == 2

    def unexpected_write(*args, **kwargs):
        pytest.fail("an unchanged route should not write again")

    monkeypatch.setattr(integration, "_persist_readback", unexpected_write)
    integration.attention(lambda payload: payload, "x")


def test_disabled_readback_ignores_a_late_environment(monkeypatch, tmp_path):
    integration = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=""
    )

    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration.attention(lambda payload: payload, "x")
    integration._persist_readback()

    assert list(tmp_path.iterdir()) == []


def test_failed_hook_install_leaves_nothing_active_or_registered(monkeypatch, request, tmp_path):
    class AttentionA(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    class AttentionB(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    native_forwards = {AttentionA: AttentionA.forward, AttentionB: AttentionB.forward}
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    patch_forward = megatron_runtime._patch_forward
    attempts = []

    def fail_attention_b_once(cls, *, integration, module):
        attempts.append(cls)
        if cls is AttentionB and attempts.count(AttentionB) == 1:
            raise RuntimeError("hook installation failed")
        patch_forward(cls, integration=integration, module=module)

    monkeypatch.setattr(megatron_runtime, "_patch_forward", fail_attention_b_once)

    with pytest.raises(RuntimeError, match="hook installation failed"):
        install_megatron_integration(
            _NATIVE_PLAN, attention_classes=[AttentionA, AttentionB], ffn_classes=[]
        )

    assert attempts == [AttentionA, AttentionB]
    for cls in (AttentionA, AttentionB):
        assert not hasattr(cls, megatron_runtime._PATCH_MARKER)
        assert cls.forward is native_forwards[cls]
    assert get_active_integration("megatron") is None
    assert not registered
    assert not unregistered
    assert not list(tmp_path.glob("*.json"))

    integration = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[AttentionA, AttentionB], ffn_classes=[]
    )

    assert get_active_integration("megatron") is integration
    hooks = integration.readback()["installed_hooks"]
    assert "AttentionA.forward" in hooks["attention"]
    assert "AttentionB.forward" in hooks["attention"]
    value = torch.zeros(2)
    assert torch.equal(AttentionA()(value), value)
    assert torch.equal(AttentionB()(value), value)
    assert integration.readback()["operators"]["attention"]["call_count"] == 2
    assert registered == [integration._persist_readback]


def test_failed_hook_install_undoes_the_strict_patches_it_applied(monkeypatch):
    class NativeAttention(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    class StrictSurface:
        pass

    undone = []

    def patch_strict_surface():
        StrictSurface.forward = lambda self: "strict"

        def undo():
            del StrictSurface.forward
            undone.append("strict surface")

        return undo

    monkeypatch.setattr(
        megatron_runtime, "_patch_layer_alignment_diagnostics", patch_strict_surface
    )

    def fail_hook_install(*args, **kwargs):
        raise RuntimeError("hook installation failed")

    monkeypatch.setattr(megatron_runtime, "_patch_forward", fail_hook_install)

    with pytest.raises(RuntimeError, match="hook installation failed"):
        install_megatron_integration(
            _NATIVE_PLAN, attention_classes=[NativeAttention], ffn_classes=[]
        )

    assert undone == ["strict surface"]
    assert not hasattr(StrictSurface, "forward")


@pytest.mark.parametrize("configured", [True, False], ids=["configured", "inherited-later"])
def test_released_readback_never_registers_or_persists_again(
    monkeypatch, request, tmp_path, configured
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    integration = install_megatron_integration(
        _NATIVE_PLAN,
        attention_classes=[],
        ffn_classes=[],
        readback_dir=str(tmp_path) if configured else None,
    )
    clear_active_integration("megatron")

    integration.release_readback()
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))

    assert integration._persist_readback() is False
    integration.attention(lambda payload: payload, "x")
    integration.record_installed_hook("attention", "test.attention")

    assert len(registered) == (1 if configured else 0)
    assert unregistered == registered
    assert integration._atexit_registered is False
    assert list(tmp_path.iterdir()) == []


def test_concurrent_release_serializes_with_the_readback_write(monkeypatch, request, tmp_path):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    integration = install_megatron_integration(
        _NATIVE_PLAN, attention_classes=[], ffn_classes=[], readback_dir=str(tmp_path)
    )
    clear_active_integration("megatron")
    writing, releasing, proceed = threading.Event(), threading.Event(), threading.Event()
    readback = integration.readback
    persisted = []

    def parked_readback():
        # Reached while the writer holds the lock: park the writer there so
        # another thread tries to release the readback in the middle of the write.
        writing.set()
        assert proceed.wait(10)
        assert integration._readback_released is False
        return readback()

    def persist():
        persisted.append(integration._persist_readback())

    def release():
        releasing.set()
        integration.release_readback()

    monkeypatch.setattr(integration, "readback", parked_readback)
    writer = threading.Thread(target=persist, daemon=True)
    releaser = threading.Thread(target=release, daemon=True)
    writer.start()
    try:
        assert writing.wait(10)
        releaser.start()
        assert releasing.wait(10)
        releaser.join(0.2)
        # The release is blocked on the lock the writer still holds.
        assert releaser.is_alive()
        proceed.set()
    finally:
        proceed.set()
        writer.join(10)
        releaser.join(10)

    assert not writer.is_alive() and not releaser.is_alive()
    # The writer reentered the lock for ``readback`` and completed its file
    # before the release could take effect.
    assert persisted == [True]
    [readback_file] = tmp_path.iterdir()
    assert json.loads(readback_file.read_text(encoding="utf-8"))["framework"] == "megatron"
    assert integration._readback_released is True
    assert integration._persist_readback() is False
    assert list(tmp_path.iterdir()) == [readback_file]
    assert registered == unregistered == [integration._persist_readback]


def test_callback_only_install_syncs_plan_environment_and_readback(monkeypatch, tmp_path):
    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: ())
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: ())
    for name in (
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
    ):
        assert name not in os.environ
    readback_dir = tmp_path / "readback"
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/R",
        rl_kernel_logp_case="R/P",
        rl_kernel_readback_dir=f" {readback_dir} ",
    )
    expected_plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/R", logp="R/P")

    try:
        integration = custom_megatron_init(args)

        assert integration is not None
        assert integration.plan == expected_plan
        assert os.environ["RL_KERNEL_ATTENTION_CASE"] == "P/P"
        assert os.environ["RL_KERNEL_FFN_CASE"] == "P/R"
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "R/P"
        assert os.environ["RL_KERNEL_READBACK_DIR"] == str(readback_dir)
        assert integration._readback_dir == str(readback_dir)
        readback_files = list(readback_dir.iterdir())
        assert len(readback_files) == 1
        assert readback_files[0].name.startswith("megatron-training-")
    finally:
        clear_active_integration("megatron")


@pytest.mark.parametrize("previous", [None, "stale"])
def test_failed_callback_install_restores_the_environment(monkeypatch, previous):
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir="/tmp/from-callback",
    )

    _assert_failed_install_restores_environment(
        monkeypatch, previous, lambda: custom_megatron_init(args)
    )


@pytest.fixture
def canonical_checkpoint(monkeypatch, _framework_stubs):
    make_module = _framework_stubs

    class GPTModel:
        def forward(self): ...

    class Embedding:
        def forward(self): ...

    class CheckpointFunction:
        @staticmethod
        def forward(): ...

    def model_loss(): ...

    def loss_module_loss(): ...

    def get_batch(): ...

    def get_norm(): ...

    model = types.SimpleNamespace(loss_function=model_loss, get_batch=get_batch)
    loss = types.SimpleNamespace(loss_function=loss_module_loss)
    data = types.SimpleNamespace(get_batch=get_batch)
    clip_grads = types.SimpleNamespace(get_grad_norm_fp32=get_norm)
    optimizer = types.SimpleNamespace(get_grad_norm_fp32=get_norm)
    make_module("megatron.core", parallel_state=object())
    make_module("megatron.core.tensor_parallel.layers", VocabParallelEmbedding=Embedding)
    strategy_name = "_replace_sharded_keys_with_state_dict_keys"
    strategy = make_module("megatron.core.dist_checkpointing.strategies.torch")
    native_strategy = getattr(strategy, strategy_name)
    make_module("megatron.core.models.gpt.gpt_model", GPTModel=GPTModel)
    make_module(
        "megatron.core.tensor_parallel.mappings",
        reduce_from_tensor_model_parallel_region=lambda: None,
    )
    checkpoint_module = "megatron.core.tensor_parallel.random"
    make_module(checkpoint_module, CheckpointFunction=CheckpointFunction)
    make_module("megatron.core.optimizer", clip_grads=clip_grads, optimizer=optimizer)

    class Attention(_FakeAttention):
        pass

    monkeypatch.setattr(megatron_runtime, "_discover_attention_classes", lambda: (Attention,))
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: ())
    native_forward = Attention.forward
    native_checkpoint = vars(CheckpointFunction)["forward"]

    def assert_clean(expected_strategy=native_strategy):
        assert model.loss_function is model_loss
        assert loss.loss_function is loss_module_loss
        assert getattr(strategy, strategy_name) is expected_strategy
        assert clip_grads.get_grad_norm_fp32 is get_norm
        assert optimizer.get_grad_norm_fp32 is get_norm
        assert not hasattr(clip_grads, "_rlk_exact_norm")
        assert not hasattr(GPTModel, "_rlk_cp_parameter_grads")
        assert vars(CheckpointFunction)["forward"] is native_checkpoint
        assert data.get_batch is model.get_batch is get_batch

    def assert_partial_patches(expected_integration, *, staged=False):
        assert get_active_integration("megatron") is expected_integration
        assert Attention.forward is not native_forward
        assert getattr(strategy, strategy_name) is not native_strategy
        assert model.loss_function is not model_loss
        assert loss.loss_function is not loss_module_loss
        if staged:
            assert model.loss_function() is None
            assert loss.loss_function() is None

    return types.SimpleNamespace(
        attention=Attention,
        native_forward=native_forward,
        strategy=strategy,
        strategy_name=strategy_name,
        assert_clean=assert_clean,
        assert_partial_patches=assert_partial_patches,
        checkpoint_module=checkpoint_module,
        model=model,
        loss=loss,
        data=data,
        loss_owners=(model, loss),
        batch_owners=(model, data),
    )


@pytest.fixture
def canonical_cp_targets(monkeypatch, canonical_checkpoint):
    def resolve_targets():
        return canonical_checkpoint.loss_owners, canonical_checkpoint.batch_owners

    monkeypatch.setattr(install_module, "_unsupported_miles_canonical_cp_targets", resolve_targets)
    return resolve_targets


def test_canonical_cp_dispatches_to_each_wrapped_entry_point(monkeypatch, canonical_checkpoint):
    from rl_engine.distributed.algorithms import canonical_cp

    core = sys.modules["megatron.core"]
    monkeypatch.setattr(
        core, "parallel_state", types.SimpleNamespace(get_context_parallel_world_size=lambda: 2)
    )
    model = canonical_checkpoint.model
    loss = canonical_checkpoint.loss
    data = canonical_checkpoint.data

    def model_loss():
        return torch.tensor(1.0, requires_grad=True), 1, {"source": "model"}

    def module_loss():
        return torch.tensor(2.0, requires_grad=True), 2, {"source": "loss"}

    def make_batch(length):
        return {
            "packed_seq_params": types.SimpleNamespace(),
            "unconcat_tokens": [torch.arange(length)],
        }

    monkeypatch.setattr(model, "loss_function", model_loss)
    monkeypatch.setattr(loss, "loss_function", module_loss)
    monkeypatch.setattr(model, "get_batch", lambda: make_batch(2))
    monkeypatch.setattr(data, "get_batch", lambda: make_batch(3))
    active = False

    def patch_attribute(owner, name, value):
        monkeypatch.setattr(owner, name, value, raising=False)

    canonical_cp.install(
        patch_attribute=patch_attribute,
        is_active=lambda: active,
        loss_owners=canonical_checkpoint.loss_owners,
        batch_owners=canonical_checkpoint.batch_owners,
    )

    assert loss.loss_function()[1:] == (2, {"source": "loss"})
    assert not hasattr(model.get_batch()["packed_seq_params"], "_rlk_true_lengths")
    active = True
    assert model.loss_function()[1:] == (1, {"source": "model"})
    assert loss.loss_function()[1:] == (2, {"source": "loss"})
    assert model.get_batch()["packed_seq_params"]._rlk_true_lengths == (2,)
    assert data.get_batch()["packed_seq_params"]._rlk_true_lengths == (3,)


def test_canonical_cp_wraps_repeated_owner_once(monkeypatch, canonical_checkpoint):
    from rl_engine.distributed.algorithms import canonical_cp

    core = sys.modules["megatron.core"]
    monkeypatch.setattr(
        core, "parallel_state", types.SimpleNamespace(get_context_parallel_world_size=lambda: 2)
    )
    model = canonical_checkpoint.model
    leaf = torch.tensor(2.0, requires_grad=True)
    batch_calls = []

    def shared_loss():
        return leaf.square(), 1, {}

    def shared_batch():
        batch_calls.append(None)
        return {
            "packed_seq_params": types.SimpleNamespace(),
            "unconcat_tokens": [torch.arange(3)],
        }

    monkeypatch.setattr(model, "loss_function", shared_loss)
    monkeypatch.setattr(model, "get_batch", shared_batch)
    patches = []

    def patch_attribute(owner, name, value):
        patches.append((owner, name))
        monkeypatch.setattr(owner, name, value, raising=False)

    canonical_cp.install(
        patch_attribute=patch_attribute,
        is_active=lambda: True,
        loss_owners=(model, model),
        batch_owners=(model, model),
    )

    assert [pair for pair in patches if pair[0] is model] == [
        (model, "loss_function"),
        (model, "get_batch"),
    ]
    value, normalizer, metrics = model.loss_function()
    assert (normalizer, metrics) == (1, {})
    value.backward()
    assert leaf.grad.item() == 2.0
    batch = model.get_batch()
    assert batch["packed_seq_params"]._rlk_true_lengths == (3,)
    assert batch_calls == [None]


@pytest.mark.parametrize("missing", ["loss_function", "get_batch"])
def test_canonical_cp_validates_all_owner_attributes_before_patching(
    monkeypatch, canonical_checkpoint, missing
):
    from rl_engine.distributed.algorithms import canonical_cp

    core = sys.modules["megatron.core"]
    monkeypatch.setattr(
        core, "parallel_state", types.SimpleNamespace(get_context_parallel_world_size=lambda: 2)
    )
    model = canonical_checkpoint.model
    if missing == "loss_function":
        broken = types.SimpleNamespace(get_batch=lambda: None)
        loss_owners = (model, broken)
        batch_owners = canonical_checkpoint.batch_owners
    else:
        broken = types.SimpleNamespace(loss_function=lambda: None)
        loss_owners = canonical_checkpoint.loss_owners
        batch_owners = (model, broken)
    patches = []

    def patch_attribute(owner, name, value):
        patches.append((owner, name))
        monkeypatch.setattr(owner, name, value, raising=False)

    with pytest.raises(AttributeError, match=missing):
        canonical_cp.install(
            patch_attribute=patch_attribute,
            is_active=lambda: True,
            loss_owners=loss_owners,
            batch_owners=batch_owners,
        )

    assert patches == []
    canonical_checkpoint.assert_clean()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"loss_owners": None, "batch_owners": None},
        {"loss_owners": (), "batch_owners": ()},
        {"loss_owners": [object()], "batch_owners": ()},
        {"loss_owners": (), "batch_owners": [object()]},
    ],
)
def test_canonical_cp_install_requires_explicit_targets(kwargs):
    from rl_engine.distributed.algorithms import canonical_cp

    patches = []

    def patch_attribute(owner, name, value):
        patches.append((owner, name, value))

    with pytest.raises(
        ValueError,
        match=(
            r"canonical_cp\.install\(\) requires explicit non-empty "
            r"loss_owners and batch_owners"
        ),
    ):
        canonical_cp.install(patch_attribute=patch_attribute, **kwargs)

    assert patches == []


def test_initialize_from_environment_falls_back_to_vime_canonical_cp_targets(monkeypatch):
    from rl_engine.integrations.orchestrators.vime import canonical_cp as vime_canonical_cp

    loss_owners = (object(), object())
    batch_owners = (object(),)
    calls = []

    def resolve_targets():
        calls.append("resolve")
        return loss_owners, batch_owners

    monkeypatch.setattr(vime_canonical_cp, "resolve_targets", resolve_targets)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")

    integration = object()
    transaction = types.SimpleNamespace(
        integration=integration,
        write_initial_readback=False,
        is_published=lambda: False,
        patch_attribute=lambda owner, name, value: None,
        check_owner=lambda: None,
    )

    class TransactionContext:
        def __enter__(self):
            return transaction

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        megatron_runtime, "megatron_installation", lambda tx=None: TransactionContext()
    )
    monkeypatch.setattr(
        megatron_runtime,
        "_prepare_megatron_integration",
        lambda plan, attention, ffn, directory, tx: integration,
    )
    monkeypatch.setattr(
        megatron_runtime, "_install_torch_dist_object_compatibility", lambda **kwargs: None
    )
    installed = []

    def install(**kwargs):
        calls.append("install")
        installed.append(kwargs)

    monkeypatch.setattr(megatron_runtime.canonical_cp, "install", install)
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")

    megatron_runtime.initialize_from_environment(plan=plan)
    assert calls == []
    assert installed == []

    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    assert megatron_runtime.initialize_from_environment(plan=plan) is integration

    assert calls == ["resolve", "install"]
    assert transaction.write_initial_readback is True
    assert len(installed) == 1
    assert installed[0]["loss_owners"] is loss_owners
    assert installed[0]["batch_owners"] is batch_owners
    assert installed[0]["patch_attribute"] is transaction.patch_attribute
    assert installed[0]["is_active"]() is False


def test_miles_canonical_cp_env_fails_closed_without_vime(
    monkeypatch, tmp_path, canonical_checkpoint
):
    patched = canonical_checkpoint
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    vime_prefixes = ("vime", "rl_engine.integrations.orchestrators.vime")
    with monkeypatch.context() as modules:
        for name in list(sys.modules):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in vime_prefixes):
                modules.delitem(sys.modules, name)
        with pytest.raises(RuntimeError) as error:
            custom_megatron_init(args)
        assert "PR-C" in str(error.value)
        assert "Vime" in str(error.value)
        assert not any(
            name == prefix or name.startswith(prefix + ".")
            for name in sys.modules
            for prefix in vime_prefixes
        )
    assert get_active_integration("megatron") is None
    assert not list(tmp_path.iterdir())
    patched.assert_clean()
    assert patched.attention.forward is patched.native_forward
    assert not hasattr(patched.attention, megatron_runtime._PATCH_MARKER)


_SUBPROCESS_ISOLATION_SCRIPT = """import os
import sys
import types
from types import SimpleNamespace

import torch


def make_module(name, **attrs):
    parts = name.split(".")
    parent = None
    for index in range(1, len(parts) + 1):
        full_name = ".".join(parts[:index])
        module = sys.modules.get(full_name)
        if module is None:
            module = types.ModuleType(full_name)
            module.__path__ = []
            sys.modules[full_name] = module
            if parent is not None:
                setattr(parent, parts[index - 1], module)
        parent = module
    vars(parent).update(attrs)
    return parent


class GPTModel:
    def forward(self):
        ...


class VocabParallelEmbedding:
    def forward(self):
        ...


class CheckpointFunction:
    @staticmethod
    def forward():
        ...


def model_loss():
    return torch.tensor(1.0, requires_grad=True), 1, {"source": "model"}


def module_loss():
    return torch.tensor(2.0, requires_grad=True), 2, {"source": "loss"}


def get_batch():
    return {
        "packed_seq_params": SimpleNamespace(),
        "unconcat_tokens": [torch.arange(2), torch.arange(3)],
    }


def get_norm():
    ...


model = SimpleNamespace(loss_function=model_loss, get_batch=get_batch)
loss_module = SimpleNamespace(loss_function=module_loss)
data = SimpleNamespace(get_batch=get_batch)
make_module(
    "megatron.core",
    parallel_state=SimpleNamespace(get_context_parallel_world_size=lambda: 2),
)
make_module("megatron.core.tensor_parallel.layers", VocabParallelEmbedding=VocabParallelEmbedding)
make_module(
    "megatron.core.tensor_parallel.mappings",
    reduce_from_tensor_model_parallel_region=lambda: None,
)
make_module("megatron.core.models.gpt.gpt_model", GPTModel=GPTModel)
make_module("megatron.core.tensor_parallel.random", CheckpointFunction=CheckpointFunction)
make_module(
    "megatron.core.optimizer",
    clip_grads=SimpleNamespace(get_grad_norm_fp32=get_norm),
    optimizer=SimpleNamespace(get_grad_norm_fp32=get_norm),
)
make_module(
    "megatron.core.dist_checkpointing.strategies.torch",
    _replace_sharded_keys_with_state_dict_keys=lambda state_dict, *args: state_dict,
)

patches = []


def patch_attribute(owner, name, value):
    patches.append((owner, name, value))
    setattr(owner, name, value)


from rl_engine.distributed.algorithms import canonical_cp

canonical_cp.install(
    patch_attribute=patch_attribute,
    loss_owners=(model, loss_module),
    batch_owners=(model, data),
)
assert model.loss_function is not model_loss
assert loss_module.loss_function is not module_loss
assert model.loss_function is not loss_module.loss_function
assert model.get_batch is not get_batch
assert data.get_batch is model.get_batch
assert model.loss_function()[1:] == (1, {"source": "model"})
assert loss_module.loss_function()[1:] == (2, {"source": "loss"})
batch = model.get_batch()
assert batch["packed_seq_params"]._rlk_true_lengths == (2, 3)

from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime

megatron_runtime._discover_attention_classes = lambda: ()
megatron_runtime._discover_ffn_classes = lambda: ()

from rl_engine.integrations.orchestrators.miles.install import custom_megatron_init

try:
    custom_megatron_init()
except RuntimeError as error:
    assert "PR-C" in str(error), str(error)
    assert "Vime" in str(error), str(error)
else:
    raise AssertionError("Miles canonical CP install did not fail closed")

assert "vime" not in sys.modules
assert "rl_engine.integrations.orchestrators.vime" not in sys.modules
assert not any(name == "vime" or name.startswith("vime.") for name in sys.modules)
assert not any(
    name.startswith("rl_engine.integrations.orchestrators.vime.") for name in sys.modules
)
"""


def test_canonical_cp_subprocess_isolation():
    root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("RL_KERNEL_"):
            env.pop(name)
    env.update(
        {
            "RL_KERNEL_MILES_INTEGRATION": "1",
            "RL_KERNEL_ATTENTION_CASE": "P/P",
            "RL_KERNEL_FFN_CASE": "P/P",
            "RL_KERNEL_LOGP_CASE": "P/P",
            "RL_KERNEL_CANONICAL_CP_GRAD": "1",
        }
    )
    existing_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(root) if not existing_path else str(root) + os.pathsep + existing_path
    result = subprocess.run(
        [sys.executable, "-B", "-c", _SUBPROCESS_ISOLATION_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_vime_canonical_cp_adapter_preserves_targets_and_aliases(monkeypatch, canonical_checkpoint):
    from rl_engine.distributed.algorithms import canonical_cp
    from rl_engine.integrations.orchestrators.vime import canonical_cp as vime_canonical_cp

    core = sys.modules["megatron.core"]
    monkeypatch.setattr(
        core, "parallel_state", types.SimpleNamespace(get_context_parallel_world_size=lambda: 2)
    )
    vime_modules = {}
    for name in ("vime", "vime.backends", "vime.backends.megatron_utils"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        vime_modules[name] = module

    def make_submodule(name, **attrs):
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        setattr(vime_modules[parent_name], child, module)
        vime_modules[name] = module
        return module

    def shared_loss():
        return torch.tensor(1.0, requires_grad=True), 1, {"source": "shared"}

    def shared_batch():
        return {
            "packed_seq_params": types.SimpleNamespace(),
            "unconcat_tokens": [torch.arange(2), torch.arange(3)],
        }

    model = make_submodule(
        "vime.backends.megatron_utils.model",
        loss_function=shared_loss,
        get_batch=shared_batch,
    )
    loss_module = make_submodule(
        "vime.backends.megatron_utils.loss",
        loss_function=shared_loss,
    )
    data = make_submodule(
        "vime.backends.megatron_utils.data",
        get_batch=shared_batch,
    )

    loss_owners, batch_owners = vime_canonical_cp.resolve_targets()

    assert loss_owners == (model, loss_module)
    assert batch_owners == (model, data)

    active = False
    patches = []

    def patch_attribute(owner, name, value):
        patches.append((owner, name))
        monkeypatch.setattr(owner, name, value, raising=False)

    canonical_cp.install(
        patch_attribute=patch_attribute,
        is_active=lambda: active,
        loss_owners=loss_owners,
        batch_owners=batch_owners,
    )

    assert [pair for pair in patches if pair[0] in (model, loss_module, data)] == [
        (model, "loss_function"),
        (loss_module, "loss_function"),
        (model, "get_batch"),
        (data, "get_batch"),
    ]
    assert model.loss_function is not shared_loss
    assert loss_module.loss_function is model.loss_function
    assert model.get_batch is not shared_batch
    assert data.get_batch is model.get_batch
    assert not hasattr(model.get_batch()["packed_seq_params"], "_rlk_true_lengths")
    active = True
    assert model.loss_function()[1:] == (1, {"source": "shared"})
    assert loss_module.loss_function()[1:] == (1, {"source": "shared"})
    assert model.get_batch()["packed_seq_params"]._rlk_true_lengths == (2, 3)
    assert data.get_batch()["packed_seq_params"]._rlk_true_lengths == (2, 3)


@pytest.mark.parametrize("reuse_existing", [False, True], ids=["new", "reused"])
def test_checkpoint_import_failure_rolls_back_megatron_and_canonical_cp(
    monkeypatch, request, tmp_path, reuse_existing, canonical_checkpoint, canonical_cp_targets
):
    patched = canonical_checkpoint
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir=str(tmp_path / "first"),
    )
    existing = None
    if reuse_existing:
        existing = install_megatron_integration(
            _NATIVE_PLAN, readback_dir=args.rl_kernel_readback_dir
        )
        megatron_runtime._install_torch_dist_object_compatibility()
    previous_strategy = getattr(patched.strategy, patched.strategy_name)
    forward_before = patched.attention.forward
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path / "previous"))
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    environment_before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    original_import = builtins.__import__

    def fail_checkpoint_import(name, *args, **kwargs):
        if name == patched.checkpoint_module:
            patched.assert_partial_patches(existing, staged=True)
            assert registered == ([] if existing is None else [existing._persist_readback])
            raise ImportError("CheckpointFunction deliberately unavailable")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", fail_checkpoint_import)
        with pytest.raises(ImportError, match="CheckpointFunction deliberately unavailable"):
            custom_megatron_init(args)

    assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == environment_before
    assert get_active_integration("megatron") is existing
    assert ("megatron" in state._PUBLISHED_SNAPSHOT) is reuse_existing
    patched.assert_clean(previous_strategy)
    assert patched.attention.forward is forward_before
    assert not unregistered
    if not reuse_existing:
        assert not hasattr(patched.attention, megatron_runtime._PATCH_MARKER)
        assert not list(tmp_path.iterdir())
        args.rl_kernel_ffn_case = "P/R"
        args.rl_kernel_readback_dir = str(tmp_path / "retry")

    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    retry = custom_megatron_init(args)
    assert get_active_integration("megatron") is retry
    assert retry.plan.cases["ffn"].case_id == args.rl_kernel_ffn_case
    assert (retry is existing) is reuse_existing
    assert os.environ["RL_KERNEL_READBACK_DIR"] == args.rl_kernel_readback_dir
    assert retry.matches_readback(args.rl_kernel_readback_dir)
    active_strategy = getattr(patched.strategy, patched.strategy_name)
    assert getattr(active_strategy, "__rl_kernel_dcp_object_compatibility__", False)
    if reuse_existing:
        assert active_strategy is previous_strategy
    else:
        assert active_strategy is not previous_strategy
    patched.assert_clean(active_strategy)
    assert retry._persist_readback()


def test_callback_installs_dcp_compatibility_without_canonical_cp(
    monkeypatch, request, tmp_path, canonical_checkpoint
):
    patched = canonical_checkpoint
    _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    observed = []

    def record_strategy(state_dict, flat_mapping, rename_mapping):
        observed.append((state_dict["state"], flat_mapping, rename_mapping))
        return state_dict

    monkeypatch.setattr(patched.strategy, patched.strategy_name, record_strategy)
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    staged_payload = io.BytesIO()
    torch.save({"step": 1}, staged_payload)
    fail_once = [True]

    def log_and_inspect(*_args, **_kwargs):
        strategy_fn = getattr(patched.strategy, patched.strategy_name)
        assert getattr(strategy_fn, "__rl_kernel_dcp_object_compatibility__", False)
        strategy_fn({"state": staged_payload}, "flat-staged", "rename-staged")
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("abort before commit")

    monkeypatch.setattr(install_module.logger, "info", log_and_inspect)
    with pytest.raises(RuntimeError, match="abort before commit"):
        custom_megatron_init(args)

    assert getattr(patched.strategy, patched.strategy_name) is record_strategy
    assert get_active_integration("megatron") is None
    patched.assert_clean(record_strategy)

    integration = custom_megatron_init(args)
    assert get_active_integration("megatron") is integration
    wrapped = getattr(patched.strategy, patched.strategy_name)
    assert wrapped is not record_strategy
    assert getattr(wrapped, "__rl_kernel_dcp_object_compatibility__", False)
    patched.assert_clean(wrapped)

    committed_payload = io.BytesIO()
    torch.save({"step": 2}, committed_payload)
    wrapped({"state": committed_payload}, "flat-live", "rename-live")

    assert observed == [
        (staged_payload, "flat-staged", "rename-staged"),
        (staged_payload, "flat-staged", "rename-staged"),
        ({"step": 2}, "flat-live", "rename-live"),
    ]


@pytest.mark.parametrize("failure", ["commit", "rename", "hook", "after-stage", "after-forward"])
def test_failed_install_never_leaves_worker_readback(
    monkeypatch, request, tmp_path, canonical_checkpoint, failure, canonical_cp_targets
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    readback_dir = tmp_path / "workers"
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_readback_dir=str(readback_dir),
    )
    finish = megatron_runtime.MegatronIntegration.stage_readback_installation
    register = atexit.register

    def fail_commit(tx, check_sigint):
        assert tx.integration is not None
        assert get_active_integration("megatron") is None
        assert len(list(readback_dir.glob("*.tmp"))) == 1
        assert not list(readback_dir.glob("*.json"))
        raise RuntimeError("commit interrupted")

    def fail_before_rename(source, destination):
        assert source.is_file()
        assert not destination.exists()
        assert state._PUBLISHED_SNAPSHOT["megatron"].integration is not None
        assert os.getenv("RL_KERNEL_READBACK_DIR") == str(readback_dir)
        raise OSError("rename interrupted")

    def register_then_fail(callback, *args, **kwargs):
        result = register(callback, *args, **kwargs)
        if getattr(callback, "__name__", None) == "_persist_readback":
            raise RuntimeError("exit hook interrupted")
        return result

    def finish_then_fail(integration, *args, **kwargs):
        finish(integration, *args, **kwargs)
        [path] = readback_dir.glob("*.tmp")
        assert not list(readback_dir.glob("*.json"))
        if failure == "after-forward":
            initial = path.read_bytes()
            hidden = torch.zeros(1)
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = executor.submit(canonical_checkpoint.attention().forward, hidden)
                assert result.result(timeout=10) is hidden
            assert path.read_bytes() == initial
            assert integration.readback()["operators"] == {}
        raise RuntimeError("publish interrupted")

    with monkeypatch.context() as patch:
        if failure == "commit":
            patch.setattr(state, "_publish_megatron_install", fail_commit)
        elif failure == "rename":
            patch.setattr(os, "replace", fail_before_rename)
        elif failure == "hook":
            patch.setattr(atexit, "register", register_then_fail)
        elif failure in {"after-stage", "after-forward"}:
            patch.setattr(
                megatron_runtime.MegatronIntegration,
                "stage_readback_installation",
                finish_then_fail,
            )
        with pytest.raises(OSError if failure == "rename" else RuntimeError, match="interrupted"):
            custom_megatron_init(args)

    assert not list(readback_dir.iterdir())
    assert registered == unregistered
    assert get_active_integration("megatron") is None
    assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
    canonical_checkpoint.assert_clean()
    assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before

    retry = custom_megatron_init(args)
    assert get_active_integration("megatron") is retry
    [readback] = readback_dir.glob("*.json")
    assert json.loads(readback.read_bytes())["installed_hooks"]["attention"]


@pytest.fixture(params=["callback", "config"])
def miles_install_entry(request, tmp_path, canonical_checkpoint):
    if request.param == "callback":
        args = _callback_args(
            rl_kernel_miles_enabled="1",
            rl_kernel_attention_case="P/P",
            rl_kernel_readback_dir=str(tmp_path),
        )
        return lambda: custom_megatron_init(args)
    config = _enabled_config(_NATIVE_PLAN, str(tmp_path))
    return lambda: install_from_config(
        config, attention_classes=[canonical_checkpoint.attention], ffn_classes=[]
    )


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reused"])
def test_install_log_handler_failure_rolls_back_install(
    monkeypatch, request, caplog, tmp_path, canonical_checkpoint, miles_install_entry, reuse
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    existing = miles_install_entry() if reuse else None
    previous_files = {path: path.read_bytes() for path in tmp_path.glob("*.json")}
    previous_forward = canonical_checkpoint.attention.forward
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    previous_env = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    logger = install_module.logger

    class FailingHandler(logging.Handler):
        def emit(self, record):
            assert record.getMessage().startswith("miles integration installed:")
            assert get_active_integration("megatron") is existing
            assert {path: path.read_bytes() for path in tmp_path.iterdir()} == previous_files
            assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == previous_env
            assert len(registered) == int(reuse)
            assert not unregistered
            raise RuntimeError("installation log interrupted")

    handler = FailingHandler()
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger=logger.name):
            with pytest.raises(RuntimeError, match="installation log interrupted"):
                miles_install_entry()
    finally:
        logger.removeHandler(handler)
        handler.close()

    assert get_active_integration("megatron") is existing
    assert bool(state._PUBLISHED_SNAPSHOT) is reuse
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == previous_files
    assert canonical_checkpoint.attention.forward is previous_forward
    assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == previous_env
    assert not unregistered
    assert len(registered) == int(reuse)

    retry = miles_install_entry()
    assert get_active_integration("megatron") is retry
    assert (retry is existing) is reuse
    [published] = tmp_path.glob("*.json")
    assert json.loads(published.read_bytes())["installed_hooks"]["attention"]


@pytest.mark.parametrize("attempt", range(3))
def test_install_logging_does_not_deadlock_registry_lookup(
    monkeypatch, request, caplog, miles_install_entry, attempt
):
    _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    holding_handler, install_logging = threading.Event(), threading.Event()
    logger = install_module.logger
    probe = logging.getLogger(f"{logger.name}.lock_probe")

    class RegistryLookupHandler(logging.Handler):
        observed = None

        def handle(self, record):
            if record.name == logger.name:
                install_logging.set()
                if not self.lock.acquire(timeout=3):
                    raise TimeoutError("install log blocked on handler lock during registry lookup")
                try:
                    return super().handle(record)
                finally:
                    self.release()
            return super().handle(record)

        def emit(self, record):
            if record.name == probe.name:
                holding_handler.set()
                assert install_logging.wait(timeout=10)
                self.observed = get_active_integration("megatron")

    handler = RegistryLookupHandler()
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger=logger.name):
            with ThreadPoolExecutor(max_workers=2) as executor:
                lookup = executor.submit(probe.info, "enter registry lookup with handler locked")
                assert holding_handler.wait(timeout=10)
                install = executor.submit(miles_install_entry)
                integration = install.result(timeout=15)
                lookup.result(timeout=15)
        assert handler.observed is None
        assert get_active_integration("megatron") is integration
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_failed_install_preserves_same_pid_readback_from_another_host(
    monkeypatch, request, tmp_path, canonical_checkpoint
):
    _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    monkeypatch.setattr(socket, "gethostname", lambda: "worker.one")
    foreign = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=_NATIVE_PLAN,
        rl_kernel_operators={},
        readback_dir=str(tmp_path),
    )
    try:
        assert foreign._persist_readback()
    finally:
        foreign.release_readback()
    [foreign_path] = tmp_path.glob("*.json")
    foreign_bytes = foreign_path.read_bytes()
    foreign_stat = foreign_path.stat()
    monkeypatch.setattr(socket, "gethostname", lambda: "worker_one")
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    finish = megatron_runtime.MegatronIntegration.stage_readback_installation

    def finish_then_fail(integration, *args, **kwargs):
        finish(integration, *args, **kwargs)
        raise RuntimeError("publish interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(
            megatron_runtime.MegatronIntegration, "stage_readback_installation", finish_then_fail
        )
        with pytest.raises(RuntimeError, match="publish interrupted"):
            custom_megatron_init(args)

    assert get_active_integration("megatron") is None
    assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
    assert list(tmp_path.iterdir()) == [foreign_path]
    assert foreign_path.read_bytes() == foreign_bytes
    assert os.path.samestat(foreign_stat, foreign_path.stat())

    retry = custom_megatron_init(args)
    assert get_active_integration("megatron") is retry
    [local_path] = set(tmp_path.glob("*.json")) - {foreign_path}
    local_worker = json.loads(local_path.read_bytes())["worker"]
    foreign_worker = json.loads(foreign_path.read_bytes())["worker"]
    assert local_worker["pid"] == foreign_worker["pid"] == os.getpid()
    assert local_worker["node_key"] != foreign_worker["node_key"]
    assert foreign_path.read_bytes() == foreign_bytes
    assert os.path.samestat(foreign_stat, foreign_path.stat())


@pytest.mark.parametrize("previous", [None, "stale"])
def test_failed_config_install_restores_the_environment(monkeypatch, tmp_path, previous):
    config = _enabled_config(_NATIVE_PLAN, readback_dir=str(tmp_path / "readback"))

    _assert_failed_install_restores_environment(
        monkeypatch,
        previous,
        lambda: install_from_config(config, attention_classes=[], ffn_classes=[]),
    )


def test_failed_install_rolls_back_only_the_synced_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    monkeypatch.setenv("UNRELATED_UPDATED", "before")
    snapshot = set(os.environ)
    config = _enabled_config(_NATIVE_PLAN, readback_dir=str(tmp_path))

    def failing_install(*args, **kwargs):
        assert set(os.environ) == snapshot
        monkeypatch.setenv("UNRELATED_ADDED", "during")
        monkeypatch.setenv("UNRELATED_UPDATED", "during")
        raise RuntimeError("install failed")

    monkeypatch.setattr(install_module, "install_megatron_integration", failing_install)

    with pytest.raises(RuntimeError, match="install failed"):
        install_from_config(config, attention_classes=[], ffn_classes=[])

    assert os.environ["RL_KERNEL_ATTENTION_CASE"] == "stale"
    assert "RL_KERNEL_FFN_CASE" not in os.environ
    assert "RL_KERNEL_LOGP_CASE" not in os.environ
    assert "RL_KERNEL_READBACK_DIR" not in os.environ
    assert os.environ["UNRELATED_ADDED"] == "during"
    assert os.environ["UNRELATED_UPDATED"] == "during"


@pytest.mark.skipif(_STRICT_GEMM_AVAILABLE, reason="strict GEMM extension is available")
def test_rl_kernel_attention_install_fails_closed_without_extension():
    plan = IntegrationPlan.from_case_ids(attention="R/P", ffn="P/P", logp="P/P")

    with pytest.raises(RuntimeError, match="refusing non-strict fallback"):
        install_from_config(
            _enabled_config(plan), attention_classes=[_FakeAttention], ffn_classes=[]
        )


def test_custom_megatron_init_path_matches_miles_loader_format():
    module_path, separator, attribute = CUSTOM_MEGATRON_INIT_PATH.rpartition(".")
    assert separator == "."

    module = importlib.import_module(module_path)
    resolved = getattr(module, attribute)

    assert resolved is custom_megatron_init


@pytest.mark.parametrize(
    "declare",
    [
        install_module.callback_arguments,
        custom_megatron_init.add_arguments,  # type: ignore[attr-defined]
    ],
    ids=["callback_arguments", "custom_megatron_init.add_arguments"],
)
def test_callback_field_contract_declares_config_constants(declare):
    parser = argparse.ArgumentParser()

    declare(parser)

    actions = [action for action in parser._actions if action.dest != "help"]
    expected = {
        "--rl-kernel-miles-enabled": CALLBACK_ENABLED_FIELD,
        "--rl-kernel-readback-dir": CALLBACK_READBACK_FIELD,
        **{f"--rl-kernel-{module}-case": field for module, field in CALLBACK_CASE_FIELDS.items()},
    }
    declared = {}
    for action in actions:
        assert action.default is None
        assert action.option_strings
        for option in action.option_strings:
            assert option.startswith("--rl-kernel-")
            declared[option] = action.dest
    assert len(declared) == len(expected)
    assert declared == expected


def test_custom_megatron_init_exposes_callback_arguments():
    assert custom_megatron_init.add_arguments is install_module.callback_arguments


def test_custom_megatron_init_passes_callback_plan_to_the_installer(monkeypatch):
    seen = []

    def fake_initialize(
        args,
        *,
        plan=None,
        readback_dir=None,
        transaction=None,
        canonical_cp_targets_provider=None,
    ):
        assert canonical_cp_targets_provider is (
            install_module._unsupported_miles_canonical_cp_targets
        )
        seen.append((args, plan, readback_dir))
        return "installed"

    monkeypatch.setattr(install_module, "initialize_from_environment", fake_initialize)
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "0")
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "P/P")
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="R/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="R/R",
        rl_kernel_readback_dir=" /tmp/from-callback ",
    )

    assert custom_megatron_init(args) == "installed"
    ((seen_args, plan, readback_dir),) = seen
    assert seen_args is None
    assert plan.cases["attention"].case_id == "R/P"
    assert plan.cases["logp"].case_id == "R/R"
    assert readback_dir == "/tmp/from-callback"


def test_custom_megatron_init_callback_flag_overrides_environment(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "1")
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "P/P")
    args = _callback_args(rl_kernel_miles_enabled="0")

    assert custom_megatron_init(args) is None
    assert get_active_integration("megatron") is None


def test_callback_contract_is_stable_across_the_miles_plugin_boundary():
    assert CALLBACK_ENABLED_FIELD == "rl_kernel_miles_enabled"
    assert CALLBACK_CASE_FIELDS == {
        "attention": "rl_kernel_attention_case",
        "ffn": "rl_kernel_ffn_case",
        "logp": "rl_kernel_logp_case",
    }
    assert CALLBACK_READBACK_FIELD == "rl_kernel_readback_dir"
    assert custom_megatron_init.add_arguments is callback_arguments


def test_callback_arguments_parse_into_a_resolved_config():
    parser = argparse.ArgumentParser()
    callback_arguments(parser)

    configured = MilesConfig.resolve(
        parser.parse_args(
            [
                "--rl-kernel-miles-enabled",
                "1",
                "--rl-kernel-attention-case",
                "P/R",
                "--rl-kernel-ffn-case",
                "P/P",
                "--rl-kernel-logp-case",
                "R/R",
                "--rl-kernel-readback-dir",
                "/tmp/readback",
            ]
        )
    )
    disabled_readback = MilesConfig.resolve(parser.parse_args(["--rl-kernel-readback-dir", ""]))
    defaults = MilesConfig.resolve(parser.parse_args([]))

    assert configured.enabled is True
    assert {name: case.case_id for name, case in configured.plan.cases.items()} == {
        "attention": "P/R",
        "ffn": "P/P",
        "logp": "R/R",
    }
    assert configured.readback_dir == "/tmp/readback"
    assert configured.readback_disabled is False
    assert disabled_readback.enabled is False
    assert disabled_readback.readback_dir is None
    assert disabled_readback.readback_disabled is True
    assert defaults.enabled is False
    assert defaults.readback_dir is None
    assert defaults.readback_disabled is False


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("new_context", [False, True], ids=["same-context", "new-context"])
def test_fork_during_canonical_cp_rolls_back_before_child_resumes(
    monkeypatch, request, tmp_path, canonical_checkpoint, new_context, canonical_cp_targets
):
    patched = canonical_checkpoint
    registered, _ = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path / "previous"))
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    previous_env = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_ffn_case="P/P",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir=str(tmp_path / "parent"),
    )
    child_pid = None
    original_import = builtins.__import__

    def assert_pristine():
        assert not state._PUBLISHED_SNAPSHOT
        assert get_active_integration("megatron") is None
        assert patched.attention.forward is patched.native_forward
        assert not hasattr(patched.attention, megatron_runtime._PATCH_MARKER)
        assert not registered
        assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == previous_env
        patched.assert_clean()

    def fork_during_checkpoint_import(name, *args, **kwargs):
        nonlocal child_pid
        if name == patched.checkpoint_module and child_pid is None:
            patched.assert_partial_patches(None, staged=True)
            child_pid = Context().run(os.fork) if new_context else os.fork()
            if child_pid == 0:
                signal.alarm(30)
                assert_pristine()
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", fork_during_checkpoint_import)
        try:
            try:
                parent = custom_megatron_init(args)
            except RuntimeError as error:
                if child_pid != 0:
                    raise
                assert str(error) == "Installation interrupted by fork in child process"
                assert_pristine()
                monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
                args.rl_kernel_readback_dir = str(tmp_path / "child")
                retry = custom_megatron_init(args)
                assert get_active_integration("megatron") is retry
                assert retry._persist_readback()
                retry_strategy = getattr(patched.strategy, patched.strategy_name)
                assert getattr(retry_strategy, "__rl_kernel_dcp_object_compatibility__", False)
                patched.assert_clean(retry_strategy)
                os._exit(0)

            assert child_pid not in (None, 0)
            child_status = os.waitpid(child_pid, 0)[1]
            child_pid = None
            assert os.waitstatus_to_exitcode(child_status) == 0
            patched.assert_partial_patches(parent)
            assert registered == [parent._persist_readback]
            assert parent._persist_readback()
        except BaseException:
            if child_pid == 0:
                traceback.print_exc()
                os._exit(1)
            raise
        finally:
            if child_pid:
                os.waitpid(child_pid, 0)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize(
    "boundary", ["reuse-owner-check", "reuse-before-publish", "fresh-owner-check"]
)
def test_fork_at_install_return_boundary_aborts_child(
    monkeypatch, request, tmp_path, canonical_checkpoint, boundary, canonical_cp_targets
):
    patched = canonical_checkpoint
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_attention_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    existing = custom_megatron_init(args) if boundary.startswith("reuse") else None
    previous_strategy = getattr(patched.strategy, patched.strategy_name)
    previous_forward = patched.attention.forward
    previous_readbacks = {path: path.read_bytes() for path in tmp_path.glob("*.json")}
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "stale")
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    previous_env = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    transaction = state.MegatronInstallTransaction
    check_owner = transaction.check_owner
    publish = state._publish_megatron_install
    child_pid = None

    def assert_child_restored():
        assert get_active_integration("megatron") is existing
        patched.assert_clean(previous_strategy)
        assert patched.attention.forward is previous_forward
        assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == previous_env
        if existing is None:
            assert not registered
            assert not unregistered
        else:
            assert registered == [existing._persist_readback]
            assert not unregistered

    def fork_now(tx):
        nonlocal child_pid
        assert (tx.integration is None) is (existing is not None)
        patched.assert_partial_patches(existing, staged=True)
        [path] = tmp_path.glob("*.json" if existing is not None else "*.tmp")
        assert json.loads(path.read_bytes())["installed_hooks"]["attention"]
        child_pid = os.fork()
        if child_pid == 0:
            signal.alarm(30)
            assert_child_restored()

    def check_then_fork(tx):
        check_owner(tx)
        caller = sys._getframe(1).f_code
        if child_pid is None and boundary.endswith("owner-check") and caller is publish.__code__:
            fork_now(tx)

    def fork_then_publish(tx, check_sigint):
        fork_now(tx)
        publish(tx, check_sigint)

    if boundary == "reuse-before-publish":
        monkeypatch.setattr(state, "_publish_megatron_install", fork_then_publish)
    else:
        monkeypatch.setattr(transaction, "check_owner", check_then_fork)

    try:
        try:
            installed = custom_megatron_init(args)
        except RuntimeError as error:
            if child_pid != 0:
                raise
            assert str(error) == "Installation interrupted by fork in child process"
            assert_child_restored()
            os._exit(0)

        assert child_pid not in (None, 0), "interrupted installation returned in the child"
        status = os.waitpid(child_pid, 0)[1]
        child_pid = None
        assert os.waitstatus_to_exitcode(status) == 0
        patched.assert_partial_patches(installed)
        if existing is None:
            [parent_readback] = tmp_path.glob("*.json")
            assert json.loads(parent_readback.read_bytes())["worker"]["pid"] == os.getpid()
        else:
            assert installed is existing
            assert {
                path: path.read_bytes() for path in tmp_path.glob("*.json")
            } == previous_readbacks
    except BaseException:
        if child_pid == 0:
            traceback.print_exc()
            os._exit(1)
        raise
    finally:
        if child_pid:
            os.waitpid(child_pid, 0)


@pytest.mark.parametrize("fail_first,fail_second", [(False, False), (True, False), (True, True)])
def test_staged_install_waits_for_log_outcome(
    monkeypatch,
    request,
    tmp_path,
    canonical_checkpoint,
    miles_install_entry,
    fail_first,
    fail_second,
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path / "previous"))
    before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    parked, resume, second_started, second_logged = (threading.Event() for _ in range(4))
    first_thread = None

    def log(*args, **kwargs):
        if threading.get_ident() == first_thread:
            parked.set()
            assert resume.wait(timeout=10)
            if fail_first:
                raise RuntimeError("first log failed")
        else:
            second_logged.set()
            if fail_first:
                assert not registered
                assert not unregistered
                assert get_active_integration("megatron") is None
            if fail_second:
                raise RuntimeError("second log failed")

    def first_install():
        nonlocal first_thread
        first_thread = threading.get_ident()
        return miles_install_entry()

    def second_install():
        second_started.set()
        return miles_install_entry()

    monkeypatch.setattr(install_module.logger, "info", log)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_install)
        try:
            assert _wait_for_install_checkpoint(first, parked)
            second = executor.submit(second_install)
            assert _wait_for_install_checkpoint(second, second_started)
            assert not _wait_for_install_checkpoint(second, second_logged, timeout=0.25)
            assert get_active_integration("megatron") is None
            assert not list(tmp_path.glob("*.json"))
        finally:
            resume.set()
        if fail_first:
            with pytest.raises(RuntimeError, match="first log failed"):
                first.result(timeout=10)
        else:
            assert first.result(timeout=10) is second.result(timeout=10)
        if fail_second:
            with pytest.raises(RuntimeError, match="second log failed"):
                second.result(timeout=10)

    if fail_second:
        assert get_active_integration("megatron") is None
        assert not list(tmp_path.iterdir())
        assert registered == unregistered
        assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
        assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
    else:
        integration = second.result()
        assert get_active_integration("megatron") is integration
        assert registered == unregistered + [integration._persist_readback]
        [path] = tmp_path.iterdir()
        assert json.loads(path.read_bytes())["installed_hooks"]["attention"]


@pytest.mark.parametrize("entry", ["callback-property", "config-iterator"])
def test_install_input_logging_does_not_block_registry_lookup(
    monkeypatch, request, caplog, tmp_path, canonical_checkpoint, entry
):
    _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    holding_handler, reading_input = threading.Event(), threading.Event()
    logger = logging.getLogger(f"{install_module.logger.name}.input_probe")

    class RegistryLookupHandler(logging.Handler):
        def handle(self, record):
            if record.msg == "materialize input":
                reading_input.set()
                assert self.lock.acquire(timeout=3), "input logging deadlocked"
                self.lock.release()
            return super().handle(record)

        def emit(self, record):
            if record.msg == "query registry":
                holding_handler.set()
                assert reading_input.wait(timeout=10)
                assert get_active_integration("megatron") is None

    class Args:
        rl_kernel_readback_dir = str(tmp_path)
        rl_kernel_attention_case = "P/P"

        @property
        def rl_kernel_miles_enabled(self):
            logger.info("materialize input")
            return "1"

    def classes():
        logger.info("materialize input")
        yield canonical_checkpoint.attention

    def install():
        if entry == "callback-property":
            return custom_megatron_init(Args())
        return install_from_config(
            _enabled_config(_NATIVE_PLAN, str(tmp_path)),
            attention_classes=classes(),
            ffn_classes=[],
        )

    handler = RegistryLookupHandler()
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger=logger.name):
            with ThreadPoolExecutor(max_workers=2) as executor:
                query = executor.submit(logger.info, "query registry")
                assert holding_handler.wait(timeout=10)
                installation = executor.submit(install)
                query.result(timeout=10)
                assert installation.result(timeout=10) is get_active_integration("megatron")
    finally:
        logger.removeHandler(handler)
        handler.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
@pytest.mark.parametrize("fail_parent", [False, True], ids=["publish", "rollback"])
def test_fork_unwinds_install_while_parent_logger_is_blocked(
    monkeypatch, request, tmp_path, canonical_checkpoint, miles_install_entry, fail_parent
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path / "previous"))
    before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    parked, resume = threading.Event(), threading.Event()

    def log(*args, **kwargs):
        parked.set()
        assert resume.wait(timeout=15)
        if fail_parent:
            raise RuntimeError("parent log failed")

    def fork_child():
        pid = os.fork()
        if pid != 0:
            return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        signal.alarm(10)
        try:
            assert get_active_integration("megatron") is None
            assert not list(tmp_path.glob("*.json"))
            assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
            assert not hasattr(canonical_checkpoint.attention, megatron_runtime._PATCH_MARKER)
            assert not unregistered
            assert registered == unregistered
            assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)

    monkeypatch.setattr(install_module.logger, "info", log)
    with ThreadPoolExecutor(max_workers=2) as executor:
        parent = executor.submit(miles_install_entry)
        try:
            assert parked.wait(timeout=10)
            child = executor.submit(fork_child)
            assert child.result(timeout=10) == 0
            assert not parent.done()
            assert not registered
            assert not unregistered
        finally:
            resume.set()
        if fail_parent:
            with pytest.raises(RuntimeError, match="parent log failed"):
                parent.result(timeout=10)
            assert not list(tmp_path.iterdir())
            assert registered == unregistered
            assert not unregistered
            assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
            assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
            assert get_active_integration("megatron") is None
        else:
            assert parent.result(timeout=10) is get_active_integration("megatron")
            [path] = tmp_path.iterdir()
            assert json.loads(path.read_bytes())["worker"]["pid"] == os.getpid()


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "backfill"])
@pytest.mark.parametrize("entry", ["callback", "config"])
def test_waiting_backfill_cannot_use_uncommitted_readback(
    monkeypatch, request, tmp_path, canonical_checkpoint, entry, reuse
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    destination = str(tmp_path / "workers")

    def install_at(directory):
        if entry == "callback":
            return custom_megatron_init(
                _callback_args(rl_kernel_miles_enabled="1", rl_kernel_readback_dir=directory)
            )
        return install_from_config(
            _enabled_config(_NATIVE_PLAN, directory),
            attention_classes=[canonical_checkpoint.attention],
            ffn_classes=[],
        )

    existing = install_at(None) if reuse else None
    before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    parked, waiting, resume = (threading.Event() for _ in range(3))
    observed = []

    class GateEvent(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    def log(*args, **kwargs):
        observed.append(get_active_integration("megatron"))
        if len(observed) == 1:
            parked.set()
            assert resume.wait(timeout=10)
        raise RuntimeError("log failed")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=3) as executor:
        patch.setattr(state, "Event", GateEvent)
        patch.setattr(install_module.logger, "info", log)
        first = executor.submit(install_at, destination)
        try:
            assert parked.wait(timeout=10)
            second = executor.submit(install_at, destination)
            assert waiting.wait(timeout=10)
            assert not second.done()
            assert observed == [existing]
            if existing is not None:
                route = executor.submit(existing._persist_readback)
                assert route.result(timeout=10) is False
            assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
            assert not list(tmp_path.iterdir())
            assert not registered
        finally:
            resume.set()
        for installation in (first, second):
            with pytest.raises(RuntimeError, match="log failed"):
                installation.result(timeout=10)

    assert observed == [existing, existing]
    assert get_active_integration("megatron") is existing
    assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
    assert not list(tmp_path.iterdir())
    assert registered == unregistered == []

    retry = install_at(destination)
    assert get_active_integration("megatron") is retry
    assert (retry is existing) is reuse
    assert install_at(destination) is retry
    assert os.environ["RL_KERNEL_READBACK_DIR"] == destination
    assert registered == [retry._persist_readback]
    [readback] = (tmp_path / "workers").iterdir()
    assert json.loads(readback.read_bytes())["installed_hooks"]["attention"]
    redirected = tmp_path / "redirected"
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(redirected))
    assert retry._persist_readback()
    assert not redirected.exists()


@pytest.mark.parametrize("boundary", ["finalize", "partial-environment", "transient-unlink"])
def test_prepublication_interrupt_restores_state(
    monkeypatch, request, tmp_path, canonical_checkpoint, boundary, canonical_cp_targets
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "stale")
    before = {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES}
    previous_snapshot = state._PUBLISHED_SNAPSHOT
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    unlink = Path.unlink
    unlinks = []

    def interrupt(tx, *args):
        assert state._PUBLISHED_SNAPSHOT["megatron"].integration is tx.integration
        assert state._GENERATION % 2
        assert not list(tmp_path.glob("*.json"))
        if boundary != "finalize":
            os.environ["RL_KERNEL_LOGP_CASE"] = tx.pending_env["RL_KERNEL_LOGP_CASE"]
            assert os.environ["RL_KERNEL_LOGP_CASE"] != before["RL_KERNEL_LOGP_CASE"]
        raise KeyboardInterrupt

    def check_unlink(path, *args, **kwargs):
        if path.suffix == ".tmp":
            assert state._PUBLISHED_SNAPSHOT is previous_snapshot
            assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
            unlinks.append(path)
            if boundary == "transient-unlink" and len(unlinks) == 1:
                raise PermissionError("transient unlink failure")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", check_unlink)
        target = state if boundary == "finalize" else state.MegatronInstallTransaction
        name = "_finalize_megatron_install" if boundary == "finalize" else "publish_environment"
        patch.setattr(target, name, interrupt)
        with pytest.raises(KeyboardInterrupt):
            custom_megatron_init(args)

    assert len(unlinks) == (2 if boundary == "transient-unlink" else 1)
    assert state._PUBLISHED_SNAPSHOT is previous_snapshot
    assert get_active_integration("megatron") is None
    assert {name: os.getenv(name) for name in _ENVIRONMENT_VARIABLES} == before
    assert not list(tmp_path.iterdir())
    assert registered == unregistered
    assert canonical_checkpoint.attention.forward is canonical_checkpoint.native_forward
    assert not hasattr(canonical_checkpoint.attention, megatron_runtime._PATCH_MARKER)
    canonical_checkpoint.assert_clean()
    retry = custom_megatron_init(args)
    assert get_active_integration("megatron") is retry
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("real_signal", [False, True], ids=["injected", "sigint"])
def test_readback_is_visible_only_after_state_publication(
    monkeypatch, tmp_path, canonical_checkpoint, real_signal
):
    args = _callback_args(
        rl_kernel_miles_enabled="1",
        rl_kernel_logp_case="P/P",
        rl_kernel_readback_dir=str(tmp_path),
    )
    replace = os.replace
    published = []

    def visible_to_another_process(expected):
        probe = """
from importlib.util import find_spec
from pathlib import Path
import sys

directory = Path(sys.argv[1])
expected = int(sys.argv[2])
assert len(list(directory.glob("*.json"))) == expected
module = "rl_engine.integrations.orchestrators.miles.readback"
if find_spec(module) is not None:
    from rl_engine.integrations.orchestrators.miles.readback import audit_readbacks

    report = audit_readbacks(directory, expected_workers=1)
    assert report.healthy is bool(expected), report.to_dict()
"""
        subprocess.run(
            [sys.executable, "-c", probe, str(tmp_path), str(expected)],
            check=True,
            timeout=120,
        )

    def replace_and_interrupt(source, destination):
        assert source.is_file()
        visible_to_another_process(0)
        assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path)
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "P/P"
        published.append(state._PUBLISHED_SNAPSHOT["megatron"].integration)
        replace(source, destination)
        visible_to_another_process(1)
        if real_signal:
            signal.raise_signal(signal.SIGINT)
        else:
            raise KeyboardInterrupt

    old_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", replace_and_interrupt)
            with pytest.raises(KeyboardInterrupt):
                custom_megatron_init(args)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, old_sigint)

    [integration] = published
    assert get_active_integration("megatron") is integration
    assert canonical_checkpoint.attention.forward is not canonical_checkpoint.native_forward
    assert os.environ["RL_KERNEL_READBACK_DIR"] == str(tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert custom_megatron_init(args) is integration


@pytest.mark.parametrize("entry", ["callback", "config"])
def test_linear_logp_provider_cannot_see_uncommitted_route(
    monkeypatch, request, tmp_path, canonical_checkpoint, entry
):
    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    monkeypatch.setenv("RL_KERNEL_CANONICAL_CP_GRAD", "0")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    provider_module = importlib.import_module(megatron_runtime._provider_impl.__module__)
    backend_calls = []
    parked, resume = (threading.Event() for _ in range(2))

    def provider_backend(request, **kwargs):
        backend_calls.append(request)

    def log(*args, **kwargs):
        parked.set()
        assert resume.wait(timeout=10)
        raise RuntimeError("install log failed")

    def install():
        if entry == "callback":
            return custom_megatron_init(
                _callback_args(
                    rl_kernel_miles_enabled="1",
                    rl_kernel_logp_case="R/R",
                    rl_kernel_readback_dir=str(tmp_path),
                )
            )
        return install_from_config(
            _enabled_config(IntegrationPlan.from_case_ids(logp="R/R"), str(tmp_path)),
            attention_classes=[canonical_checkpoint.attention],
            ffn_classes=[],
        )

    def read_provider():
        assert get_active_integration("megatron") is None
        with pytest.raises(RuntimeError, match="production Megatron logp route"):
            provider_module.provider(object())
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "P/P"

    monkeypatch.setattr(provider_module, "_provider_impl", provider_backend)
    monkeypatch.setattr(install_module.logger, "info", log)
    with ThreadPoolExecutor(max_workers=2) as executor:
        installer = executor.submit(install)
        try:
            assert _wait_for_install_checkpoint(installer, parked)
            executor.submit(read_provider).result(timeout=10)
            assert not registered
            assert not list(tmp_path.iterdir())
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="install log failed"):
            installer.result(timeout=10)

    read_provider()
    assert not backend_calls
    assert registered == unregistered == []
    assert "RL_KERNEL_READBACK_DIR" not in os.environ
    assert not list(tmp_path.iterdir())


def test_dynamic_integration_ignores_uncommitted_environment_during_publication(
    monkeypatch, request, tmp_path
):
    """A dynamic integration built mid-publication must not trust the pending env."""

    registered, unregistered = _track_readback_registrations(monkeypatch, request)
    existing = install_from_config(
        _enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[]
    )
    destination = tmp_path / "workers"
    parked, resume = threading.Event(), threading.Event()

    def failing_replace(source, target):
        parked.set()
        assert resume.wait(timeout=10)
        raise RuntimeError("replace failed")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as executor:
        patch.setattr(os, "replace", failing_replace)
        install = executor.submit(
            install_from_config,
            _enabled_config(_NATIVE_PLAN, str(destination)),
            attention_classes=[],
            ffn_classes=[],
        )
        assert parked.wait(timeout=10)
        stray = executor.submit(
            FrameworkOperatorIntegration,
            framework="vllm",
            target="training",
            plan=IntegrationPlan.from_case_ids(logp="P/P"),
            rl_kernel_operators={},
            readback_dir=None,
        )
        resume.set()
        integration = stray.result(timeout=10)
        with pytest.raises(RuntimeError, match="replace failed"):
            install.result(timeout=10)
    try:
        assert get_active_integration("megatron") is existing
        assert "RL_KERNEL_READBACK_DIR" not in os.environ
        assert [path for path in tmp_path.rglob("*") if path.is_file()] == []
        assert [callback for callback in registered if callback not in unregistered] == []
    finally:
        integration.release_readback()
        existing.release_readback()
