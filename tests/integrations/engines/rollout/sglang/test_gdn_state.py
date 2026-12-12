# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

import pytest
import torch

from rl_engine.entrypoints.sglang import register_gdn_state_plugin
from rl_engine.integrations.engines.rollout.sglang import (
    gdn_state,
    processed_length,
    set_gdn_consumers,
)
from tests.integrations.engines.rollout.sglang.test_plugin import rlk_gdn_test_fixture

pytestmark = pytest.mark.unit

_LAYER = SimpleNamespace(layer_id=4)


@pytest.fixture(autouse=True)
def reset_consumers():
    yield
    set_gdn_consumers()


class _Pool:
    def __init__(self):
        self.lookups = 0
        self.cache = SimpleNamespace(
            conv=[torch.arange(8, dtype=torch.bfloat16).view(8, 1)],
            temporal=torch.arange(10, 18, dtype=torch.float32).view(8, 1),
        )

    def mamba2_layer_cache(self, layer_id):
        self.lookups += 1
        assert gdn_state._after_layer_cache(self.cache, self, layer_id) is None
        return self.cache


def _backend(pool, slots, offsets):
    return SimpleNamespace(
        req_to_token_pool=pool,
        mis_metadata=None,
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor(slots, dtype=torch.int32),
            query_start_loc=torch.tensor(offsets, dtype=torch.int32),
            replayssm_write_pos=None,
        ),
    )


def _compute(backend, layer, _batch, output=None):
    assert backend.req_to_token_pool.mamba2_layer_cache(layer.layer_id) is (
        backend.req_to_token_pool.cache
    )
    return output


def _forward(backend, native=_compute, *, mode="decode", captured=False, output=None):
    return gdn_state._with_gdn_forward(
        mode,
        lambda: captured,
        native,
        backend,
        _LAYER,
        SimpleNamespace(logical_forward_mode=mode),
        output=output,
    )


def _state_rows(state):
    slots = state.cache_indices.tolist()
    offsets = state.query_start_loc.tolist()
    return [
        (slot, start, end, state.conv_states[slot].item(), state.ssm_states[slot].item())
        for slot, start, end in zip(slots, offsets[:-1], offsets[1:], strict=True)
        if slot > 0 and start < end
    ]


def test_disabled_entry_point_skips_integration_imports(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER", raising=False)
    # This test module has already imported the integrations during collection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from rl_engine.entrypoints.sglang import register_gdn_state_plugin\n"
            "register_gdn_state_plugin()\n"
            "assert 'rl_engine.integrations' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("enabled", [False, True], ids=["default-disabled", "enabled"])
def test_register_state_adapter_installs_native_hooks(monkeypatch, enabled):
    hooks = defaultdict(list)

    def register(target, hook, hook_type):
        assert callable(hook)
        hooks[target].append(hook_type)

    modules = {
        "disaggregation.utils": SimpleNamespace(DisaggregationMode=SimpleNamespace(NULL="none")),
        "layers.attention.linear.gdn_backend": SimpleNamespace(GDNAttnBackend=object),
        "managers.schedule_batch": SimpleNamespace(FINISH_ABORT=RuntimeError),
        "model_executor.forward_batch_info": SimpleNamespace(
            ForwardMode=SimpleNamespace(DECODE="decode", EXTEND="extend")
        ),
        "model_executor.runner_utils.capture_mode": SimpleNamespace(
            get_is_capture_mode=lambda: False
        ),
        "plugins.hook_registry": SimpleNamespace(
            HookRegistry=SimpleNamespace(register=register),
            HookType=SimpleNamespace(AFTER="after", AROUND="around"),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, f"sglang.srt.{name}", module)
    if enabled:
        monkeypatch.setenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER", "1")
    else:
        monkeypatch.delenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER", raising=False)

    register_gdn_state_plugin()

    if not enabled:
        gdn_state.register_state_adapter()  # Legacy plugin entry point.
        assert not hooks
        return

    backend = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend"
    assert hooks == {
        f"{backend}.forward_decode": ["around"],
        f"{backend}.forward_extend": ["around"],
        "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.mamba2_layer_cache": ["after"],
        "sglang.srt.managers.scheduler.Scheduler.process_batch_result": ["around"],
    }


@pytest.mark.parametrize("enabled,control", [("1", ""), ("0", "test-dir")])
def test_inactive_fixture_preserves_application_consumers(monkeypatch, enabled, control):
    monkeypatch.setenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER", enabled)
    monkeypatch.setenv("RLK_GDN_TEST_CONTROL", control)
    consumer = [].append
    set_gdn_consumers(on_state=consumer, on_processed_length=consumer)

    rlk_gdn_test_fixture.register()

    assert gdn_state._state_consumer is consumer
    assert processed_length._processed_length_consumer is consumer


def test_decode_borrows_native_tensors_and_keeps_output():
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    seen = []

    def consume(state):
        assert state.layer_id == _LAYER.layer_id
        assert state.conv_states is pool.cache.conv[0]
        assert state.ssm_states is pool.cache.temporal
        assert state.cache_indices is backend.forward_metadata.mamba_cache_indices
        assert state.query_start_loc is backend.forward_metadata.query_start_loc
        seen.extend(_state_rows(state))

    set_gdn_consumers(on_state=consume)
    output = torch.zeros(1)
    assert _forward(backend, output=output) is output
    assert pool.lookups == 1
    assert seen == [(2, 0, 1, 2, 12)]


@pytest.mark.parametrize("raises", [False, True])
def test_matching_cache_reentry_and_reread_do_not_redeliver_state(raises):
    pool = _Pool()
    seen = []

    def consume(state):
        seen.extend(_state_rows(state))
        if len(seen) == 1:
            pool.mamba2_layer_cache(state.layer_id)
        if raises:
            raise ValueError("consumer failed")

    def native(backend, layer, batch, output):
        _compute(backend, layer, batch)
        pool.cache.temporal[2] += 100
        return _compute(backend, layer, batch, output)

    set_gdn_consumers(on_state=consume)
    marker = object()
    assert _forward(_backend(pool, [2], [0, 1]), native, output=marker) is marker
    assert pool.lookups == 3
    assert seen == [(2, 0, 1, 2, 12)]


def test_state_consumer_error_preserves_native_result_and_next_delivery(caplog):
    pool = _Pool()
    calls = []
    output = object()

    def consume(state):
        calls.extend(_state_rows(state))
        if len(calls) == 1:
            raise ValueError("test state consumer failed")

    set_gdn_consumers(on_state=consume)
    assert _forward(_backend(pool, [2], [0, 1]), output=output) is output
    assert _forward(_backend(pool, [7], [0, 1]), output=output) is output

    assert calls == [(2, 0, 1, 2, 12), (7, 0, 1, 7, 17)]
    assert pool.lookups == 2
    assert "SGLang GDN state consumer failed at layer 4 (ValueError)" in caplog.text
    assert caplog.records[0].exc_info is None


def test_decode_follows_the_new_batch_order():
    pool = _Pool()
    rows = []
    set_gdn_consumers(on_state=lambda state: rows.append(_state_rows(state)))

    _forward(_backend(pool, [2, 7], [0, 1, 2]))
    _forward(_backend(pool, [7, 2], [0, 1, 2]))

    assert rows == [
        [(2, 0, 1, 2, 12), (7, 1, 2, 7, 17)],
        [(7, 0, 1, 7, 17), (2, 1, 2, 2, 12)],
    ]


def test_replayssm_decode_skips_state_delivery_and_keeps_native_output():
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    backend.forward_metadata.replayssm_write_pos = torch.zeros(1, dtype=torch.int32)
    rows = []
    set_gdn_consumers(on_state=lambda state: rows.extend(_state_rows(state)))
    output = object()

    assert _forward(backend, output=output) is output
    assert pool.lookups == 1
    assert rows == []


def test_prefill_keeps_variable_ranges_with_their_slots():
    pool = _Pool()
    rows = []
    set_gdn_consumers(on_state=lambda state: rows.append(_state_rows(state)))

    _forward(_backend(pool, [2, 7], [0, 3, 5]), mode="extend")
    _forward(_backend(pool, [7, 2], [0, 2, 5]), mode="extend")

    assert rows == [
        [(2, 0, 3, 2, 12), (7, 3, 5, 7, 17)],
        [(7, 0, 2, 7, 17), (2, 2, 5, 2, 12)],
    ]


def test_state_consumer_excludes_eager_padding_with_nonempty_input_range():
    pool = _Pool()
    rows = []
    set_gdn_consumers(on_state=lambda state: rows.extend(_state_rows(state)))

    _forward(_backend(pool, [2, 0], [0, 1, 2]))

    assert rows == [(2, 0, 1, 2, 12)]


def test_unset_state_consumer_leaves_native_forward_without_state_metadata():
    pool = _Pool()
    pool.cache = object()
    backend = SimpleNamespace(req_to_token_pool=pool)
    output = object()
    set_gdn_consumers(on_processed_length=lambda _: None)

    assert _forward(backend, output=output) is output
    assert pool.lookups == 1


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("lookup", [False, True])
def test_forward_releases_context_on_exit(raises, lookup):
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    rows = []
    contexts = []
    set_gdn_consumers(on_state=lambda state: rows.extend(_state_rows(state)))

    def native(backend, layer, batch, output):
        contexts.append(copy_context())
        if lookup:
            _compute(backend, layer, batch, output)
        if raises:
            raise RuntimeError("native forward failed")

    if raises:
        with pytest.raises(RuntimeError, match="native forward failed"):
            _forward(backend, native)
    else:
        _forward(backend, native)

    pool.mamba2_layer_cache(_LAYER.layer_id)
    contexts[0].run(pool.mamba2_layer_cache, _LAYER.layer_id)
    assert rows == ([(2, 0, 1, 2, 12)] if lookup else [])
    _forward(_backend(pool, [7], [0, 1]))
    assert rows[-1] == (7, 0, 1, 7, 17)


def test_nested_forward_shadows_and_restores_context():
    pool = _Pool()
    inner = _backend(pool, [7], [0, 1])
    outer = _backend(pool, [2], [0, 1])
    slots = []

    def consume(state):
        slots.extend(state.cache_indices.tolist())

    def failing_forward(backend, layer, batch, output):
        _compute(backend, layer, batch, output)
        raise RuntimeError("nested forward failed")

    set_gdn_consumers(on_state=consume)

    def native(backend, layer, batch, output):
        _forward(inner)
        with pytest.raises(RuntimeError, match="nested forward failed"):
            _forward(inner, failing_forward)
        _forward(inner, captured=True)
        _compute(backend, layer, batch, output)

    _forward(outer, native)
    assert slots == [7, 7, 2]


def test_only_current_pool_layer_and_thread_are_observed():
    pool = _Pool()
    other_pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    layers = []
    set_gdn_consumers(on_state=lambda state: layers.append(state.layer_id))

    def native(backend, layer, batch, output):
        other_pool.mamba2_layer_cache(layer.layer_id)
        pool.mamba2_layer_cache(layer.layer_id + 1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(pool.mamba2_layer_cache, layer.layer_id).result()
        _compute(backend, layer, batch, output)

    _forward(backend, native)
    assert layers == [_LAYER.layer_id]
