from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from rl_engine.integrations.engines.rollout.vllm.memory import (
    _uses_dsv4_tp_exact,
    patch_weight_pool,
)


def test_skipped_weight_pool_is_entered_and_restored():
    events = []

    @contextmanager
    def config_context():
        events.append("config-enter")
        yield
        events.append("config-exit")

    class Worker:
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))

        @contextmanager
        def _maybe_get_memory_pool_context(self, tag):
            assert tag == "weights"
            events.append("pool-enter")
            try:
                yield
            finally:
                events.append("pool-exit")

        def load_model(self, fail=False):
            with self._maybe_get_memory_pool_context(tag="weights") and config_context():
                events.append("load")
                if fail:
                    raise RuntimeError("load failed")
                return 42

    assert patch_weight_pool(Worker)
    assert not patch_weight_pool(Worker)
    assert Worker().load_model() == 42
    assert events == ["pool-enter", "config-enter", "load", "config-exit", "pool-exit"]
    events.clear()
    try:
        Worker().load_model(fail=True)
    except RuntimeError:
        pass
    assert events[-1] == "pool-exit"
    events.clear()
    Worker.vllm_config.model_config.enable_sleep_mode = False
    Worker().load_model()
    assert "pool-enter" not in events


def test_fixed_upstream_context_is_not_wrapped():
    class Worker:
        def load_model(self):
            with self._maybe_get_memory_pool_context(tag="weights"), self.config_context():
                return 42

    original = Worker.load_model
    assert not patch_weight_pool(Worker)
    assert Worker.load_model is original


def _vllm_config(*, tokens, hidden, dtype):
    import torch

    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens, max_num_seqs=128),
        model_config=SimpleNamespace(
            get_hidden_size=lambda: hidden,
            dtype=getattr(torch, dtype),
            max_model_len=32768,
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )


@pytest.mark.parametrize(
    ("tokens", "hidden", "dtype", "expected"),
    [
        # Qwen3-8B at vLLM's 8,192-token server default on 80 GB GPUs: exactly
        # the 64 MiB default arena, so the 8B pilots keep their capacity.
        (8192, 4096, "bfloat16", 64 << 20),
        # Qwen3-32B (hidden 5,120) at the same default: 80 MiB, above the default.
        (8192, 5120, "bfloat16", 80 << 20),
        (16384, 5120, "bfloat16", 160 << 20),
        (2048, 5120, "float32", 40 << 20),
        (0, 5120, "bfloat16", 0),
    ],
)
def test_tp_collective_min_bytes_covers_one_forward(tokens, hidden, dtype, expected):
    from rl_engine.integrations.engines.rollout.vllm.memory import tp_collective_min_bytes

    config = _vllm_config(tokens=tokens, hidden=hidden, dtype=dtype)
    assert tp_collective_min_bytes(config) == expected


@pytest.mark.parametrize(("world_size", "called"), [(1, False), (4, True)])
def test_prepare_worker_ipc_sizes_tp_arena_for_batched_tokens(monkeypatch, world_size, called):
    import sys
    import types

    from rl_engine.distributed.algorithms import collectives
    from rl_engine.integrations.engines.rollout.vllm.memory import prepare_worker_ipc

    group = object()
    vllm = types.ModuleType("vllm")
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(world_size=world_size, device_group=group)
    vllm.distributed = distributed
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    calls = []
    monkeypatch.setattr(
        collectives,
        "collective_for_group",
        lambda g, **kwargs: calls.append((g, kwargs)),
    )

    worker = SimpleNamespace(vllm_config=_vllm_config(tokens=8192, hidden=5120, dtype="bfloat16"))
    prepare_worker_ipc(worker)
    if called:
        assert calls == [(group, {"min_size_bytes": 80 << 20})]
    else:
        assert calls == []


def _config(architectures, model_type=None):
    hf_config = SimpleNamespace(architectures=architectures, model_type=model_type)
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))


def test_exact_tp_arena_is_sized_only_for_dsv4():
    # The DSV4 exact TP gather arena must not grow other models' resident IPC memory.
    assert _uses_dsv4_tp_exact(_config(["DeepseekV4ForCausalLM"]))
    assert _uses_dsv4_tp_exact(_config(["DeepseekV41ForCausalLM"]))
    assert not _uses_dsv4_tp_exact(_config(["Qwen3ForCausalLM"]))
    assert not _uses_dsv4_tp_exact(_config(None))
    assert not _uses_dsv4_tp_exact(SimpleNamespace())
    # Either field identifies DSV4, so the dsv4-rocm arena survives a missing one.
    assert _uses_dsv4_tp_exact(_config(None, "deepseek_v4"))
    assert _uses_dsv4_tp_exact(_config([], "deepseek_v41"))
    assert not _uses_dsv4_tp_exact(_config(["Qwen3ForCausalLM"], "qwen3"))
    assert not _uses_dsv4_tp_exact(_config(["DeepseekV3ForCausalLM"], "deepseek_v3"))
