# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the RFC #924 row-55 Miles timing / token probe and its bootstrap hooks."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import perf_probe

pytestmark = pytest.mark.unit

BOOT = env.BOOTSTRAP_DIR / "sitecustomize.py"


def _load_bootstrap_module():
    spec = importlib.util.spec_from_file_location("_k31_sitecustomize_perf_test", BOOT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    old = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(env.PREFIX)}
    try:
        spec.loader.exec_module(module)
    finally:
        os.environ.update(old)
    return module


def _records(out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(out_dir.glob("perf-*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    return rows


@pytest.fixture
def perf_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(perf_probe.PERF_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(perf_probe, "_WRITER", None)
    return tmp_path


class _FakeTimer:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.event_sinks = []
        return cls._instance


def test_contract_and_bootstrap_mirror_the_probe():
    module = _load_bootstrap_module()
    assert env.PERF_DIR == perf_probe.PERF_DIR_ENV == module.PERF_DIR_ENV
    assert tuple(module.PERF_TARGETS) == perf_probe.TARGETS
    assert module.PERF_PROBE == perf_probe.__name__


def test_bootstrap_hooks_by_variable():
    module = _load_bootstrap_module()
    assert module.build_hooks({}) == {}
    native_perf = module.build_hooks({env.PERF_DIR: "/p"})
    # native arm with the probe: probe targets + Ray env forwarding, no operator binding
    assert set(native_perf) == set(perf_probe.TARGETS) | {module.ENV_TARGET}
    assert not set(module.BINDING_TARGETS) & set(native_perf)
    strict_perf = module.build_hooks({env.STRICT: "1", env.PERF_DIR: "/p"})
    assert set(strict_perf) == set(perf_probe.TARGETS) | set(module.BINDING_TARGETS) | {
        module.ENV_TARGET
    }
    strict_only = module.build_hooks({env.STRICT: "1"})
    assert set(strict_only) == set(module.BINDING_TARGETS) | {module.ENV_TARGET}


def test_probe_is_off_without_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv(perf_probe.PERF_DIR_ENV, raising=False)
    monkeypatch.setattr(perf_probe, "_WRITER", None)
    timer_mod = types.SimpleNamespace(Timer=_FakeTimer)
    _FakeTimer._instance = None
    perf_probe.on_import(perf_probe.TIMER_MODULE, timer_mod)
    assert _FakeTimer().event_sinks == []


def test_timer_sink_records_phases_once(perf_dir):
    _FakeTimer._instance = None
    timer_mod = types.SimpleNamespace(Timer=_FakeTimer)
    perf_probe.on_import(perf_probe.TIMER_MODULE, timer_mod)
    perf_probe.on_import(perf_probe.TIMER_MODULE, timer_mod)  # idempotent
    sinks = _FakeTimer().event_sinks
    assert len(sinks) == 1
    sinks[0]("train", 10.0, 12.5)
    (row,) = _records(perf_dir)
    assert row["kind"] == "phase" and row["name"] == "train"
    assert (row["t0"], row["t1"]) == (10.0, 12.5)
    assert row["schema"] == perf_probe.SCHEMA and row["pid"] == os.getpid()


def test_update_weights_wrapper_keeps_result_and_records_rollout_id(perf_dir):
    calls = []

    async def update_weights(
        args, actor, executor, controller, *, rollout_id=None, trainer_model_id=None
    ):
        calls.append(rollout_id)
        return "done"

    placement = types.SimpleNamespace(update_weights=update_weights)
    perf_probe.on_import(perf_probe.PLACEMENT_MODULE, placement)
    wrapped = placement.update_weights
    perf_probe.on_import(perf_probe.PLACEMENT_MODULE, placement)
    assert placement.update_weights is wrapped
    assert asyncio.run(wrapped(1, 2, 3, 4)) == "done"
    assert asyncio.run(wrapped(1, 2, 3, 4, rollout_id=0)) == "done"
    assert calls == [None, 0]
    syncs = [r for r in _records(perf_dir) if r["kind"] == "sync"]
    assert [s["rollout_id"] for s in syncs] == [None, 0]
    assert all(s["t1"] >= s["t0"] for s in syncs)


def test_update_weights_wrapper_records_failed_sync(perf_dir):
    async def update_weights(*args, **kwargs):
        raise RuntimeError("engine died")

    placement = types.SimpleNamespace(update_weights=update_weights)
    perf_probe.on_import(perf_probe.PLACEMENT_MODULE, placement)
    with pytest.raises(RuntimeError):
        asyncio.run(placement.update_weights(rollout_id=3))
    assert [r["rollout_id"] for r in _records(perf_dir)] == [3]


def test_rollout_tokens_count_flattened_groups(perf_dir):
    seen = []

    def log_rollout_data(
        rollout_id, args, samples, rollout_extra_metrics, rollout_time, trainer_model_id=None
    ):
        seen.append(rollout_id)

    def sample(n, mask=None):
        s = types.SimpleNamespace(response_length=n)
        s.effective_response_length = n if mask is None else mask
        return s

    metrics = types.SimpleNamespace(log_rollout_data=log_rollout_data)
    perf_probe.on_import(perf_probe.ROLLOUT_METRICS_MODULE, metrics)
    groups = [[sample(5), sample(7, 6)], [sample(3)]]
    metrics.log_rollout_data(2, None, groups, {}, 1.5)
    assert seen == [2]
    (row,) = _records(perf_dir)
    assert row["kind"] == "tokens" and row["rollout_id"] == 2
    assert (row["samples"], row["generated_tokens"], row["optimized_tokens"]) == (3, 15, 14)
    assert len(row["response_lengths"]) == 3 and sum(row["response_lengths"]) == 15
    assert row["rollout_time"] == 1.5


def test_bootstrap_installs_probe_in_a_fresh_native_interpreter(tmp_path):
    """Through ``sitecustomize``: native arm (no STRICT) + PERF_DIR, fake Miles modules."""
    fake = tmp_path / "fake"
    (fake / "miles" / "utils").mkdir(parents=True)
    (fake / "miles" / "ray" / "rollout").mkdir(parents=True)
    for pkg in ("miles", "miles/utils", "miles/ray", "miles/ray/rollout"):
        (fake / pkg / "__init__.py").write_text("")
    (fake / "miles" / "utils" / "timer.py").write_text(
        textwrap.dedent(
            """
            class Timer:
                _i = None
                def __new__(cls):
                    if cls._i is None:
                        cls._i = super().__new__(cls)
                        cls._i.event_sinks = []
                    return cls._i
            """
        )
    )
    (fake / "miles" / "ray" / "placement_group.py").write_text(
        "async def update_weights(*a, rollout_id=None, **k):\n    return rollout_id\n"
    )
    code = textwrap.dedent(
        """
        import asyncio, sys
        from miles.utils.timer import Timer
        from miles.ray.placement_group import update_weights
        Timer().event_sinks[0]("rollout", 1.0, 2.0)
        assert asyncio.run(update_weights(rollout_id=4)) == 4
        binding = "rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.binding"
        assert binding not in sys.modules
        print("ok")
        """
    )
    out_dir = tmp_path / "perf"
    base = {k: v for k, v in os.environ.items() if not k.startswith(env.PREFIX)}
    base["PYTHONPATH"] = os.pathsep.join(
        [str(env.BOOTSTRAP_DIR), str(env.RL_KERNEL_ROOT), str(fake)]
    )
    base[env.PERF_DIR] = str(out_dir)
    proc = subprocess.run(
        [sys.executable, "-c", code], env=base, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    kinds = sorted(r["kind"] for r in _records(out_dir))
    assert kinds == ["phase", "sync"]
