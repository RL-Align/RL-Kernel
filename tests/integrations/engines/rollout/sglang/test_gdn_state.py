# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang import (
    gdn_state,
    install_gdn_state_adapter,
    processed_length,
)
from tests.integrations.engines.rollout.sglang.test_plugin import rlk_gdn_test_fixture

pytestmark = pytest.mark.unit

_LAYER = SimpleNamespace(layer_id=4)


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
        SimpleNamespace(forward_mode=mode),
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


@pytest.fixture(autouse=True)
def reset_consumers(monkeypatch, native_hooks):
    monkeypatch.setattr(gdn_state, "_state_consumer", None)
    monkeypatch.setattr(processed_length, "_processed_length_consumer", None)


@pytest.mark.parametrize(
    "state, length", [(False, False), (True, False), (False, True), (True, True)]
)
def test_install_registers_only_requested_hooks_once(native_hooks, state, length):
    on_state = [].append if state else None
    on_length = [].append if length else None
    for _ in range(2):
        install_gdn_state_adapter(on_state=on_state, on_processed_length=on_length)
    install_gdn_state_adapter()

    expected = {}
    if state:
        backend = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend"
        expected[f"{backend}.forward_decode"] = ["around"]
        expected[f"{backend}.forward_extend"] = ["around"]
        expected["sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.mamba2_layer_cache"] = [
            "after"
        ]
    if length:
        expected["sglang.srt.managers.scheduler.Scheduler.process_batch_result"] = ["around"]
    assert {
        target: [kind for kind, _ in hooks] for target, hooks in native_hooks.items()
    } == expected
    assert gdn_state._state_consumer is on_state
    assert processed_length._processed_length_consumer is on_length


def test_install_rejects_conflicting_consumers(native_hooks):
    on_state, on_length = [].append, [].append
    install_gdn_state_adapter(on_state=on_state, on_processed_length=on_length)

    with pytest.raises(RuntimeError, match="different consumers"):
        install_gdn_state_adapter(on_state=[].append, on_processed_length=on_length)
    with pytest.raises(RuntimeError, match="different consumers"):
        install_gdn_state_adapter(on_state=on_state)

    assert sum(map(len, native_hooks.values())) == 4
    assert gdn_state._state_consumer is on_state
    assert processed_length._processed_length_consumer is on_length


@pytest.mark.parametrize("failure", ["import", "append", "prepend"])
def test_failed_install_preserves_existing_hooks_and_allows_retry(
    native_hooks, monkeypatch, failure
):
    from sglang.srt.plugins.hook_registry import HookRegistry

    on_state, on_length = [].append, [].append
    HookRegistry.register(gdn_state._LAYER_CACHE, on_state, "after")
    native_hooks[processed_length._RESULT_HANDLER] = []
    previous = {target: list(hooks) for target, hooks in native_hooks.items()}
    with monkeypatch.context() as patch:
        if failure == "import":
            patch.delattr(sys.modules["sglang.srt.managers.schedule_batch"], "FINISH_ABORT")
            error = ImportError
        else:
            register = HookRegistry.register

            def fail(target, hook, kind):
                if failure == "prepend":
                    native_hooks[target].insert(0, (kind, hook))
                else:
                    register(target, hook, kind)
                if target == processed_length._RESULT_HANDLER:
                    raise RuntimeError("registration failed")

            patch.setattr(HookRegistry, "register", fail)
            error = RuntimeError
        with pytest.raises(error):
            install_gdn_state_adapter(on_state=on_state, on_processed_length=on_length)

    assert native_hooks == previous
    assert gdn_state._state_consumer is processed_length._processed_length_consumer is None
    install_gdn_state_adapter(on_state=on_state, on_processed_length=on_length)
    assert len(native_hooks) == 4 and sum(map(len, native_hooks.values())) == 5


def test_rollback_failure_preserves_registration_error(monkeypatch, caplog):
    from sglang.srt.plugins.hook_registry import HookRegistry

    target = f"{gdn_state._GDN_BACKEND}.forward_decode"

    class Hooks(dict):
        def __setitem__(self, key, value):
            raise TypeError("cannot restore hook list")

    hooks = Hooks({target: []})

    def register(name, hook, kind):
        hooks.setdefault(name, []).append((kind, hook))
        if name == gdn_state._LAYER_CACHE:
            raise RuntimeError("registration failed")

    monkeypatch.setattr(HookRegistry, "_hooks", hooks)
    monkeypatch.setattr(HookRegistry, "register", register)
    with pytest.raises(RuntimeError, match="registration failed"):
        install_gdn_state_adapter(on_state=[].append)

    assert target in caplog.text
    assert list(hooks) == [target]
    assert gdn_state._state_consumer is None


def test_install_outside_plugin_registration_is_rejected(monkeypatch, native_hooks):
    source = sys.modules["sglang.srt.plugins.hook_registry"]._current_plugin_source
    monkeypatch.setattr(source, "get", lambda: None)
    with pytest.raises(RuntimeError, match="during SGLang plugin registration"):
        install_gdn_state_adapter(on_state=[].append)
    assert not native_hooks
    assert gdn_state._state_consumer is None


def test_inactive_fixture_leaves_application_alone(monkeypatch, native_hooks):
    monkeypatch.delenv("RLK_GDN_TEST_CONTROL", raising=False)
    rlk_gdn_test_fixture.register()
    assert not native_hooks
    assert gdn_state._state_consumer is None
    assert processed_length._processed_length_consumer is None


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("case", ["ordinary", "mode_mismatch", "mis"])
def test_registered_forward_only_delivers_ordinary_matching_mode(native_hooks, mode, case):
    seen = []
    install_gdn_state_adapter(on_state=lambda state: seen.append(state.layer_id))
    [(_, forward)] = native_hooks[f"{gdn_state._GDN_BACKEND}.forward_{mode}"]
    [(_, after_cache)] = native_hooks[gdn_state._LAYER_CACHE]
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    if case == "mis":
        backend.mis_metadata = object()
    batch = SimpleNamespace(forward_mode="mixed" if case == "mode_mismatch" else mode)
    output = object()

    def native(backend, layer, batch):
        assert after_cache(pool.cache, pool, layer.layer_id) is None
        return output

    assert forward(native, backend, _LAYER, batch) is output
    assert seen == ([_LAYER.layer_id] if case == "ordinary" else [])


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

    install_gdn_state_adapter(on_state=consume)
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

    install_gdn_state_adapter(on_state=consume)
    marker = object()
    assert _forward(_backend(pool, [2], [0, 1]), native, output=marker) is marker
    assert pool.lookups == 3
    assert seen == [(2, 0, 1, 2, 12)]


def test_failed_state_construction_consumes_the_match_once(caplog):
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    seen = []
    install_gdn_state_adapter(on_state=lambda state: seen.append(state.layer_id))

    def native(backend, layer, batch, output):
        conv = pool.cache.conv
        pool.cache.conv = []
        _compute(backend, layer, batch)
        pool.cache.conv = conv
        return _compute(backend, layer, batch, output)

    marker = object()
    assert _forward(backend, native, output=marker) is marker
    assert pool.lookups == 2
    assert seen == []
    assert "state delivery failed at layer 4 (IndexError)" in caplog.text
    _forward(backend)
    assert seen == [4]


def test_state_consumer_error_preserves_native_result_and_next_delivery(caplog):
    pool = _Pool()
    calls = []
    output = object()

    def consume(state):
        calls.extend(_state_rows(state))
        if len(calls) == 1:
            raise ValueError("test state consumer failed")

    install_gdn_state_adapter(on_state=consume)
    assert _forward(_backend(pool, [2], [0, 1]), output=output) is output
    assert _forward(_backend(pool, [7], [0, 1]), output=output) is output

    assert calls == [(2, 0, 1, 2, 12), (7, 0, 1, 7, 17)]
    assert pool.lookups == 2
    assert "SGLang GDN state delivery failed at layer 4 (ValueError)" in caplog.text
    assert caplog.records[0].exc_info is None


def test_decode_follows_the_new_batch_order():
    pool = _Pool()
    rows = []
    install_gdn_state_adapter(on_state=lambda state: rows.append(_state_rows(state)))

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
    install_gdn_state_adapter(on_state=lambda state: rows.extend(_state_rows(state)))
    output = object()

    assert _forward(backend, output=output) is output
    assert pool.lookups == 1
    assert rows == []


def test_prefill_keeps_variable_ranges_with_their_slots():
    pool = _Pool()
    rows = []
    install_gdn_state_adapter(on_state=lambda state: rows.append(_state_rows(state)))

    _forward(_backend(pool, [2, 7], [0, 3, 5]), mode="extend")
    _forward(_backend(pool, [7, 2], [0, 2, 5]), mode="extend")

    assert rows == [
        [(2, 0, 3, 2, 12), (7, 3, 5, 7, 17)],
        [(7, 0, 2, 7, 17), (2, 2, 5, 2, 12)],
    ]


def test_state_consumer_excludes_eager_padding_with_nonempty_input_range():
    pool = _Pool()
    rows = []
    install_gdn_state_adapter(on_state=lambda state: rows.extend(_state_rows(state)))

    _forward(_backend(pool, [2, 0], [0, 1, 2]))

    assert rows == [(2, 0, 1, 2, 12)]


def test_unset_state_consumer_leaves_native_forward_without_state_metadata():
    pool = _Pool()
    pool.cache = object()
    backend = SimpleNamespace(req_to_token_pool=pool)
    output = object()
    install_gdn_state_adapter(on_processed_length=lambda _: None)

    assert _forward(backend, output=output) is output
    assert pool.lookups == 1


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("lookup", [False, True])
def test_forward_releases_context_on_exit(raises, lookup):
    pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    rows = []
    contexts = []
    install_gdn_state_adapter(on_state=lambda state: rows.extend(_state_rows(state)))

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


def test_nested_forward_shadows_and_restores_context(caplog):
    pool = _Pool()
    inner = _backend(pool, [7], [0, 1])
    outer = _backend(pool, [2], [0, 1])
    slots = []

    def consume(state):
        slots.extend(state.cache_indices.tolist())

    def failing_forward(backend, layer, batch, output):
        _compute(backend, layer, batch, output)
        raise RuntimeError("nested forward failed")

    install_gdn_state_adapter(on_state=consume)

    def native(backend, layer, batch, output):
        _forward(inner)
        with pytest.raises(RuntimeError, match="nested forward failed"):
            _forward(inner, failing_forward)
        _forward(inner, captured=True)
        del inner.forward_metadata
        marker = object()
        assert _forward(inner, output=marker) is marker
        assert slots == [7, 7]
        _compute(backend, layer, batch, output)

    _forward(outer, native)
    assert slots == [7, 7, 2]
    assert "state setup failed (AttributeError)" in caplog.text


def test_only_current_pool_layer_and_thread_are_observed():
    pool = _Pool()
    other_pool = _Pool()
    backend = _backend(pool, [2], [0, 1])
    layers = []
    install_gdn_state_adapter(on_state=lambda state: layers.append(state.layer_id))

    def native(backend, layer, batch, output):
        other_pool.mamba2_layer_cache(layer.layer_id)
        pool.mamba2_layer_cache(layer.layer_id + 1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(pool.mamba2_layer_cache, layer.layer_id).result()
        _compute(backend, layer, batch, output)

    _forward(backend, native)
    assert layers == [_LAYER.layer_id]
