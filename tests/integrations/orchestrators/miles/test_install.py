# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import argparse
import atexit
import importlib
import importlib.util
import json
import logging
import os
import sys
import threading
import types

import pytest
import torch

from rl_engine.backends.cuda.gemm.det_gemm import _EXT_AVAILABLE as _STRICT_GEMM_AVAILABLE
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


class _FakeAttention(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states


def _ensure_megatron_modules(monkeypatch):
    """Provide the Megatron surface the runtime patches when CPU CI lacks it."""

    if importlib.util.find_spec("megatron") is not None:
        return

    megatron = types.ModuleType("megatron")
    megatron.__path__ = []
    core = types.ModuleType("megatron.core")
    core.__path__ = []
    tensor_parallel = types.ModuleType("megatron.core.tensor_parallel")
    tensor_parallel.__path__ = []
    layers = types.ModuleType("megatron.core.tensor_parallel.layers")
    transformer = types.ModuleType("megatron.core.transformer")
    transformer.__path__ = []
    attention = types.ModuleType("megatron.core.transformer.attention")
    linear_cross_entropy = types.ModuleType("megatron.core.transformer.linear_cross_entropy")
    dist_checkpointing = types.ModuleType("megatron.core.dist_checkpointing")
    dist_checkpointing.__path__ = []
    dist_strategies = types.ModuleType("megatron.core.dist_checkpointing.strategies")
    dist_strategies.__path__ = []
    dist_torch = types.ModuleType("megatron.core.dist_checkpointing.strategies.torch")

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

    dist_torch._replace_sharded_keys_with_state_dict_keys = replace_sharded_keys
    layers.ColumnParallelLinear = ColumnParallelLinear
    layers.RowParallelLinear = RowParallelLinear
    attention.SelfAttention = SelfAttention
    linear_cross_entropy.LinearCrossEntropyModule = LinearCrossEntropyModule
    megatron.core = core
    core.tensor_parallel = tensor_parallel
    tensor_parallel.layers = layers
    core.transformer = transformer
    transformer.attention = attention
    transformer.linear_cross_entropy = linear_cross_entropy
    core.dist_checkpointing = dist_checkpointing
    dist_checkpointing.strategies = dist_strategies
    dist_strategies.torch = dist_torch
    modules = (
        megatron,
        core,
        tensor_parallel,
        layers,
        transformer,
        attention,
        linear_cross_entropy,
        dist_checkpointing,
        dist_strategies,
        dist_torch,
    )
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture(autouse=True)
def _clean_megatron_registry(monkeypatch):
    for name in _ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    clear_active_integration("megatron")
    _ensure_megatron_modules(monkeypatch)
    yield
    clear_active_integration("megatron")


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
        assert os.environ["RL_KERNEL_FFN_CASE"] == "P/P"
        assert os.environ["RL_KERNEL_LOGP_CASE"] == "P/P"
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


def test_reinstall_after_exporting_the_readback_directory_is_idempotent(tmp_path):
    first = install_from_config(_enabled_config(_NATIVE_PLAN), attention_classes=[], ffn_classes=[])
    second = install_from_config(
        _enabled_config(_NATIVE_PLAN, readback_dir=str(tmp_path)),
        attention_classes=[],
        ffn_classes=[],
    )

    assert first is second
    assert first.matches_readback(str(tmp_path))


def test_inherited_reinstall_fails_closed_when_the_environment_moves(monkeypatch, tmp_path):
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
    with pytest.raises(RuntimeError, match="another readback directory"):
        install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", first)
    reinstall = install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])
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


def test_inherited_readback_persists_once_the_environment_is_exported(
    monkeypatch, request, tmp_path
):
    registrations, _ = _track_readback_registrations(monkeypatch, request)
    integration = install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])

    assert integration.matches_readback(None)
    integration.attention(lambda payload: payload, "x")
    assert registrations == []
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration.attention(lambda payload: payload, "x")

    [readback] = tmp_path.iterdir()
    payload = json.loads(readback.read_text(encoding="utf-8"))
    assert payload["operators"]["attention"]["call_count"] == 2
    assert registrations == [integration._persist_readback]
    integration.ffn(lambda payload: payload, "x")
    assert registrations == [integration._persist_readback]
    reinstall = install_megatron_integration(_NATIVE_PLAN, attention_classes=[], ffn_classes=[])
    assert reinstall is integration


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
    assert len(registered) == 1
    assert unregistered == registered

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
    assert registered == [unregistered[0], integration._persist_readback]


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
        assert set(os.environ) - snapshot == {
            "RL_KERNEL_FFN_CASE",
            "RL_KERNEL_LOGP_CASE",
            "RL_KERNEL_READBACK_DIR",
        }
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
    [install_module.callback_arguments, getattr(custom_megatron_init, "add_arguments")],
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
    assert getattr(custom_megatron_init, "add_arguments") is install_module.callback_arguments


def test_custom_megatron_init_passes_callback_plan_to_the_installer(monkeypatch):
    seen = []

    def fake_initialize(args, *, plan=None, readback_dir=None):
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
    assert seen_args is args
    assert plan.cases["attention"].case_id == "R/P"
    assert plan.cases["logp"].case_id == "R/R"
    assert readback_dir == "/tmp/from-callback"


def test_custom_megatron_init_callback_flag_overrides_environment(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MILES_INTEGRATION", "1")
    monkeypatch.setenv("RL_KERNEL_ATTENTION_CASE", "P/P")
    args = _callback_args(rl_kernel_miles_enabled="0")

    assert custom_megatron_init(args) is None
    assert get_active_integration("megatron") is None


def test_miles_validates_the_callback_config():
    pytest.importorskip("miles", reason="miles package not installed in CPU CI")
    from miles.utils.args.custom_function import CustomFunctionConfig

    config = CustomFunctionConfig(
        path=CUSTOM_MEGATRON_INIT_PATH,
        config={
            "rl_kernel_miles_enabled": "1",
            "rl_kernel_attention_case": "P/R",
            "rl_kernel_ffn_case": "P/P",
            "rl_kernel_logp_case": "R/R",
            "rl_kernel_readback_dir": "/tmp/readback",
        },
    )

    assert config.config is not None
    dumped = config.config.model_dump()
    assert dumped["rl_kernel_attention_case"] == "P/R"
    assert dumped["rl_kernel_logp_case"] == "R/R"


def test_callback_contract_is_stable_across_the_miles_plugin_boundary():
    assert CALLBACK_ENABLED_FIELD == "rl_kernel_miles_enabled"
    assert CALLBACK_CASE_FIELDS == {
        "attention": "rl_kernel_attention_case",
        "ffn": "rl_kernel_ffn_case",
        "logp": "rl_kernel_logp_case",
    }
    assert CALLBACK_READBACK_FIELD == "rl_kernel_readback_dir"
    assert getattr(custom_megatron_init, "add_arguments") is callback_arguments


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
