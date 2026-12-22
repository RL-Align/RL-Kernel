# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit and CPU end-to-end tests for the AReaL numerics backend."""

from __future__ import annotations

import concurrent.futures
import inspect
import os
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.engines.train.megatron import operators as megatron_operators
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator
from rl_engine.integrations.orchestrators.areal import backend as backend_module
from rl_engine.integrations.orchestrators.areal import install as install_module
from rl_engine.integrations.orchestrators.areal.backend import (
    ArealLogpRequest,
    AReaLNumericsBackend,
    ChunkedLMHeadAdapter,
)
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_VOCAB_FIELD,
    MODE_ENV,
    MODE_FIELD,
    NUMERICS_BACKEND_NAME,
    READBACK_ENV,
    READBACK_FIELD,
    REAL_VOCAB_FIELD,
    ArealConfig,
)
from rl_engine.integrations.orchestrators.areal.install import EXPORTED_ENVIRON
from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import _provider_impl

EXPORTED = (*EXPORTED_ENVIRON, READBACK_ENV)


class _FakeChunkedOutput(NamedTuple):
    logprobs: torch.Tensor
    entropy: torch.Tensor
    vocab_min: torch.Tensor
    vocab_max: torch.Tensor
    vocab_mean: torch.Tensor
    vocab_norm: torch.Tensor


class _FakeTPGroup:
    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _FakeTPVocabLogp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_logits, target_ids, tp_group, vocab_start, real_vocab):
        local_vocab = int(local_logits.shape[1])
        local_real = max(0, min(local_vocab, real_vocab - vocab_start))
        if local_real > 0:
            z_real = local_logits[:, :local_real].float()
            local_m = z_real.max(dim=-1).values
            local_s = (z_real - local_m.unsqueeze(-1)).exp().sum(dim=-1)
        else:
            local_m = torch.full(
                (local_logits.shape[0],),
                float("-inf"),
                dtype=torch.float32,
                device=local_logits.device,
            )
            local_s = torch.zeros(
                (local_logits.shape[0],),
                dtype=torch.float32,
                device=local_logits.device,
            )

        local_idx = (target_ids - vocab_start).clamp(0, max(local_vocab - 1, 0))
        owns = (target_ids >= vocab_start) & (target_ids < vocab_start + local_vocab)
        rows = torch.arange(local_logits.shape[0], device=local_logits.device)
        target_local = torch.where(
            owns, local_logits[rows, local_idx].float(), torch.zeros_like(local_m)
        )

        world = int(tp_group.size())
        packed = torch.stack((local_m, local_s, target_local), dim=-1).contiguous()
        gathered = [torch.empty_like(packed) for _ in range(world)]
        dist.all_gather(gathered, packed, group=tp_group)
        m_all = torch.stack([shard[:, 0] for shard in gathered], dim=1)
        s_all = torch.stack([shard[:, 1] for shard in gathered], dim=1)
        max_m = m_all.max(dim=1).values
        lse = max_m + (s_all * (m_all - max_m.unsqueeze(1)).exp()).sum(dim=1).log()
        target_logit = gathered[0][:, 2].clone()
        for shard in gathered[1:]:
            target_logit = target_logit + shard[:, 2]
        logp = target_logit - lse

        ctx.save_for_backward(local_logits.clone(), target_ids, lse)
        ctx.vocab_start = vocab_start
        ctx.real_vocab = real_vocab
        ctx.mark_non_differentiable(lse)
        return logp, lse

    @staticmethod
    def backward(ctx, grad_logp, grad_lse):
        del grad_lse
        local_logits, target_ids, lse = ctx.saved_tensors
        local_vocab = int(local_logits.shape[1])
        local_real = max(0, min(local_vocab, ctx.real_vocab - ctx.vocab_start))
        grad = torch.zeros_like(local_logits, dtype=torch.float32)
        if local_real > 0 and grad_logp is not None:
            p = (local_logits[:, :local_real].float() - lse.unsqueeze(1)).exp()
            local_idx = target_ids - ctx.vocab_start
            owns = (local_idx >= 0) & (local_idx < local_real)
            onehot = torch.zeros_like(p)
            rows = torch.arange(local_logits.shape[0], device=local_logits.device)[owns]
            onehot[rows, local_idx[owns]] = 1.0
            grad[:, :local_real] = grad_logp.unsqueeze(1) * (onehot - p)
        return grad.to(local_logits.dtype), None, None, None, None


class _FakeLinearLogp:
    backend_id = "rlkernel.linear_logp.bitwise.v1"
    provenance = {"actual_backend": "rlkernel.linear_logp.bitwise.v1"}

    def from_local_logits(
        self,
        local_logits: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        tp_group=None,
        vocab_start_index: int = 0,
        global_vocab_size: int | None = None,
        real_vocab_size: int | None = None,
        return_lse: bool = False,
        **_kwargs,
    ):
        del global_vocab_size
        assert real_vocab_size is not None
        real = real_vocab_size
        if tp_group is None:
            real_logits = local_logits[:, :real].float().clone()
            lse = torch.logsumexp(real_logits, dim=-1)
            target_logit = real_logits.gather(1, target_ids.reshape(-1, 1)).squeeze(1)
            logp = target_logit - lse
        else:
            logp, lse = _FakeTPVocabLogp.apply(
                local_logits,
                target_ids,
                tp_group,
                int(vocab_start_index),
                real,
            )
        return (logp, lse) if return_lse else logp


def _make_engine(
    *,
    is_critic: bool = False,
    enable_tree_training: bool = False,
    enable_chunked_logits: bool = True,
    lm_head_loss_chunk_size: int | None = 1024,
    entropy_requires_grad: bool = False,
    enable_mtp: bool = False,
    enable_mtp_training: bool = False,
    enable_fp32_lm_head: bool = False,
    pp_size: int = 1,
    tp_size: int = 1,
    bridge_cls: str | None = "mbridge",
    bridge_type: str | None = None,
    vocab_size: int | None = 100,
    set_extra_args=None,
) -> SimpleNamespace:
    mcore_cfg = SimpleNamespace(
        enable_chunked_logits=enable_chunked_logits,
        lm_head_loss_chunk_size=lm_head_loss_chunk_size,
        entropy_requires_grad=entropy_requires_grad,
        enable_mtp=enable_mtp,
        enable_mtp_training=enable_mtp_training,
        enable_fp32_lm_head=enable_fp32_lm_head,
    )
    if bridge_type is not None:
        mcore_cfg.bridge_type = bridge_type
    bridge = SimpleNamespace(set_extra_args=set_extra_args) if set_extra_args is not None else None
    engine = SimpleNamespace(
        config=SimpleNamespace(is_critic=is_critic, megatron=mcore_cfg),
        enable_tree_training=enable_tree_training,
        parallel_strategy=SimpleNamespace(
            pipeline_parallel_size=pp_size, tensor_parallel_size=tp_size
        ),
        bridge=bridge,
        hf_config=None if vocab_size is None else SimpleNamespace(vocab_size=vocab_size),
    )
    if bridge_cls is not None:
        engine.bridge_cls = bridge_cls
    return engine


def _make_tf_config(
    *,
    sequence_parallel: bool = False,
    pipeline_model_parallel_size: int = 1,
    tensor_model_parallel_size: int = 1,
    padded_vocab_size: int | None = 128,
) -> SimpleNamespace:
    return SimpleNamespace(
        sequence_parallel=sequence_parallel,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        tensor_model_parallel_size=tensor_model_parallel_size,
        padded_vocab_size=padded_vocab_size,
    )


def _make_output_layer(
    *,
    local_vocab: int = 128,
    hidden_dim: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    ndim: int = 2,
    sequence_parallel: bool = False,
    config_sequence_parallel: bool = False,
    gather_output: bool = False,
    chunked_loss_supported: bool = True,
    defer_embedding_wgrad_compute: bool = False,
    bias: torch.Tensor | None = None,
    skip_bias_add: bool = False,
    tp_group=None,
    omit_weight: bool = False,
) -> SimpleNamespace:
    if omit_weight:
        weight = None
    elif ndim == 2:
        weight = torch.randn(local_vocab, hidden_dim, dtype=dtype)
    else:
        weight = torch.randn(local_vocab, dtype=dtype)
    return SimpleNamespace(
        weight=weight,
        bias=bias,
        skip_bias_add=skip_bias_add,
        sequence_parallel=sequence_parallel,
        gather_output=gather_output,
        chunked_loss_supported=chunked_loss_supported,
        tp_group=tp_group,
        config=SimpleNamespace(
            sequence_parallel=config_sequence_parallel,
            defer_embedding_wgrad_compute=defer_embedding_wgrad_compute,
        ),
    )


def _make_strict_integration(*, hook_attention: bool = True, hook_ffn: bool = True):
    config = ArealConfig.from_mapping({MODE_FIELD: "strict"})
    integration = MegatronIntegration(
        config.plan,
        rl_kernel_operators={
            "logp": MegatronLogpOperator(
                _provider_impl, linear_logp=cast(LinearLogpWrapper, _FakeLinearLogp())
            ),
        },
    )
    if hook_attention:
        integration.record_installed_hook("attention", "fake.attention")
    if hook_ffn:
        integration.record_installed_hook("ffn", "fake.ffn")
    return integration


def _default_areal_fn(
    output_layer,
    hidden_states,
    weight,
    labels,
    *,
    temperature: float,
    chunk_size: int,
    logit_scale: float = 1.0,
):
    del output_layer, hidden_states, weight, labels, temperature, chunk_size, logit_scale
    raise AssertionError("default_fn must not be called in strict mode")


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "areal.models.mcore.registry", None)
    watched = (MODE_ENV, *EXPORTED)
    saved = {name: os.environ.pop(name, None) for name in watched}
    clear_active_integration("megatron")
    yield
    from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime

    if megatron_runtime._PREPARED_INSTALL is not None:
        megatron_runtime._PREPARED_INSTALL.abort()
    clear_active_integration("megatron")
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_exports_and_backend_name() -> None:
    assert backend_module.NUMERICS_BACKEND_NAME == NUMERICS_BACKEND_NAME
    assert backend_module.__all__ == [
        "ArealLogpRequest",
        "AReaLNumericsBackend",
        "ChunkedLMHeadAdapter",
        "NUMERICS_BACKEND_NAME",
    ]


def test_module_imports_without_areal() -> None:
    script = (
        "import sys; "
        "sys.modules['areal'] = None; "
        "sys.modules['megatron'] = None; "
        "from rl_engine.integrations.orchestrators.areal import backend; "
        "assert backend.NUMERICS_BACKEND_NAME == 'rl_kernel'; "
        "assert 'areal' not in {k for k, v in sys.modules.items() if v is not None}"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_chunked_output_type_raises_when_areal_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "areal", None)
    monkeypatch.setitem(sys.modules, "areal.models", None)
    monkeypatch.setitem(sys.modules, "areal.models.mcore", None)
    monkeypatch.setitem(sys.modules, "areal.models.mcore.vocab_parallel_head", None)

    with pytest.raises(RuntimeError, match="ChunkedLMHeadOutput"):
        backend_module._chunked_output_type()


def test_chunked_output_type_lazily_imports_areal_type(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = ModuleType("areal.models.mcore.vocab_parallel_head")
    monkeypatch.setattr(fake_module, "ChunkedLMHeadOutput", _FakeChunkedOutput, raising=False)
    monkeypatch.setitem(sys.modules, "areal.models.mcore.vocab_parallel_head", fake_module)

    assert backend_module._chunked_output_type() is _FakeChunkedOutput


def test_configure_off_returns_exact_tf_config_untouched() -> None:
    backend = AReaLNumericsBackend({MODE_FIELD: "off"})
    engine = _make_engine(is_critic=True, enable_chunked_logits=False, pp_size=4)
    tf_config = _make_tf_config(sequence_parallel=True, pipeline_model_parallel_size=4)

    result = backend.configure(engine, tf_config)

    assert result is tf_config
    assert get_active_integration("megatron") is None
    for name in EXPORTED:
        assert name not in os.environ


def test_configure_observe_installs_native_hooks_and_returns_exact_tf_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}
    integration = _make_strict_integration()

    def fake_install(config, **kwargs):
        seen["config"] = config
        seen["kwargs"] = kwargs
        return integration

    monkeypatch.setattr(backend_module, "install_from_config", fake_install)
    backend = AReaLNumericsBackend({MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)})
    engine = _make_engine(is_critic=True, enable_chunked_logits=False)
    tf_config = _make_tf_config(sequence_parallel=True)

    result = backend.configure(engine, tf_config)

    assert result is tf_config
    assert seen["kwargs"] == {
        "args": tf_config,
        "patch_logp_output_layer": False,
        "assert_logp_hook": True,
    }


def test_configure_strict_calls_mbridge_set_extra_args_and_defers_logp_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra_calls: list[dict[str, object]] = []
    seen: dict[str, object] = {}
    integration = _make_strict_integration()

    def fake_init(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return integration

    monkeypatch.setattr(install_module, "initialize_from_environment", fake_init)
    backend = AReaLNumericsBackend({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    engine = _make_engine(
        bridge_cls="mbridge",
        set_extra_args=lambda **kwargs: extra_calls.append(kwargs),
    )
    tf_config = _make_tf_config()

    result = backend.configure(engine, tf_config)

    assert result is tf_config
    assert extra_calls == [{"sequence_parallel": False}]
    assert seen["args"] is tf_config
    assert seen["kwargs"] == {"patch_logp_output_layer": False}


def test_configure_strict_uses_rebuilt_mbridge_config(monkeypatch: pytest.MonkeyPatch) -> None:
    integration = _make_strict_integration()
    engine = _make_engine()
    original = engine.tf_config = _make_tf_config(sequence_parallel=True)
    rebuilt = _make_tf_config(sequence_parallel=False, padded_vocab_size=64)
    installed_args = []

    def set_extra_args(*, sequence_parallel: bool) -> None:
        assert sequence_parallel is False
        engine.bridge.config = rebuilt

    def install(_config, *, args, **_kwargs):
        installed_args.append(args)
        return integration

    engine.bridge = SimpleNamespace(config=original, set_extra_args=set_extra_args)
    monkeypatch.setattr(backend_module, "install_from_config", install)
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    assert backend.configure(engine, original) is rebuilt
    assert engine.tf_config is engine.bridge.config is rebuilt
    assert original.sequence_parallel is True
    assert len(installed_args) == 1 and installed_args[0] is rebuilt

    layer = _make_output_layer(local_vocab=64)
    engine.hf_config.vocab_size = 60
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)
    assert adapter.padded_vocab_size == 64


def test_configure_checks_sequence_parallel_on_rebuilt_mbridge_config() -> None:
    engine = _make_engine()
    original = _make_tf_config(sequence_parallel=False)

    def set_extra_args(**_kwargs):
        engine.bridge.config = _make_tf_config(sequence_parallel=True)

    engine.bridge = SimpleNamespace(config=original, set_extra_args=set_extra_args)
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    with pytest.raises(RuntimeError, match="sequence_parallel=True"):
        backend.configure(engine, original)


def test_configure_rejects_other_preconditions_before_touching_mbridge() -> None:
    def unexpected(**_kwargs):
        pytest.fail("mbridge config must stay untouched when a strict precondition fails")

    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    engine = _make_engine(pp_size=2, set_extra_args=unexpected)
    with pytest.raises(RuntimeError, match="pipeline"):
        backend.configure(engine, _make_tf_config(sequence_parallel=True))


def test_configure_strict_rejects_megatron_bridge_with_tp_gt_1() -> None:
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    engine = _make_engine(bridge_cls="megatron-bridge", tp_size=2)

    with pytest.raises(RuntimeError, match="megatron-bridge"):
        backend.configure(engine, _make_tf_config())

    engine_from_cfg = _make_engine(bridge_cls=None, bridge_type="megatron-bridge", tp_size=2)
    with pytest.raises(RuntimeError, match="megatron-bridge"):
        backend.configure(engine_from_cfg, _make_tf_config())


def test_configure_strict_allows_megatron_bridge_with_tp_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    tf_config = _make_tf_config()
    engine = _make_engine(bridge_cls="megatron-bridge", tp_size=1)

    assert backend.configure(engine, tf_config) is tf_config


@pytest.mark.parametrize(
    ("engine_kwargs", "tf_kwargs", "match"),
    [
        ({"is_critic": True}, {}, "critic"),
        ({"enable_tree_training": True}, {}, "tree"),
        ({"enable_chunked_logits": False}, {}, "enable_chunked_logits"),
        ({"lm_head_loss_chunk_size": 0}, {}, "lm_head_loss_chunk_size"),
        ({"lm_head_loss_chunk_size": -8}, {}, "lm_head_loss_chunk_size"),
        ({"lm_head_loss_chunk_size": None}, {}, "lm_head_loss_chunk_size"),
        ({"entropy_requires_grad": True}, {}, "entropy_requires_grad"),
        ({"enable_mtp": True}, {}, "MTP"),
        ({"enable_mtp_training": True}, {}, "MTP"),
        ({"enable_fp32_lm_head": True}, {}, "enable_fp32_lm_head"),
        ({}, {"sequence_parallel": True}, "sequence_parallel"),
        ({"pp_size": 2}, {}, "pipeline"),
        ({}, {"pipeline_model_parallel_size": 2}, "pipeline"),
    ],
)
def test_configure_strict_fail_closed_gates(
    engine_kwargs: dict, tf_kwargs: dict, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = []
    monkeypatch.setattr(
        backend_module,
        "install_from_config",
        lambda *_a, **_kw: called.append(True),
    )
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match=match):
        backend.configure(_make_engine(**engine_kwargs), _make_tf_config(**tf_kwargs))

    assert called == []
    assert get_active_integration("megatron") is None


def test_on_model_built_non_strict_accepts_models_without_validation(tmp_path: Path) -> None:
    inner = SimpleNamespace(tag="inner")
    wrapped = SimpleNamespace(module=SimpleNamespace(module=inner))
    for options in ({MODE_FIELD: "off"}, {MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)}):
        backend = AReaLNumericsBackend(options)
        backend.on_model_built(_make_engine(), [wrapped])
        assert backend._built_checked is True


def test_on_model_built_strict_unwraps_float16_and_ddp_chains() -> None:
    layer = _make_output_layer(local_vocab=64, hidden_dim=8)
    core_model = SimpleNamespace(output_layer=layer)
    ddp_model = SimpleNamespace(module=SimpleNamespace(module=core_model))
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})

    backend.on_model_built(_make_engine(), [ddp_model])
    assert backend._output_layer is layer
    assert backend._weight_shape == (64, 8)
    assert backend._built_checked is True


@pytest.mark.parametrize("with_registry", [False, True])
def test_tied_head_under_language_model_wrapper(
    with_registry: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)
    monkeypatch.setattr(
        backend_module, "strict_tp_lm_head_logits", lambda h, w, b, _group: F.linear(h, w, b)
    )
    layer = _make_output_layer(local_vocab=16, hidden_dim=8, omit_weight=True)
    shared_weight = torch.randn(16, 8, dtype=torch.bfloat16, requires_grad=True)
    gpt = SimpleNamespace(
        output_layer=layer, shared_embedding_or_output_weight=lambda: shared_weight
    )
    wrapped = SimpleNamespace(module=SimpleNamespace(language_model=gpt))
    unwrapped_models = []

    if with_registry:

        def unwrap(model):
            unwrapped_models.append(model)
            return model.module.language_model

        registry = ModuleType("areal.models.mcore.registry")
        monkeypatch.setattr(registry, "unwrap_to_gpt_model", unwrap, raising=False)
        monkeypatch.setitem(sys.modules, "areal.models.mcore.registry", registry)

    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    engine = _make_engine(vocab_size=12)
    backend.configure(engine, _make_tf_config(padded_vocab_size=16))
    backend.on_model_built(engine, [wrapped])
    assert unwrapped_models == ([wrapped] if with_registry else [])
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)

    hidden = torch.randn(2, 8, dtype=torch.bfloat16)
    labels = torch.tensor([3, 7], dtype=torch.long)
    out = adapter(layer, hidden, shared_weight, labels, temperature=1.0, chunk_size=1)
    ref = F.linear(hidden, shared_weight)[:, :12].float().log_softmax(dim=-1)
    torch.testing.assert_close(out.logprobs, ref[torch.arange(2), labels])
    out.logprobs.sum().backward()
    assert shared_weight.grad is not None


def test_on_model_built_strict_rejects_empty_models() -> None:
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="at least one built model"):
        backend.on_model_built(_make_engine(), [])


@pytest.mark.parametrize(
    ("layer_kwargs", "match"),
    [
        ({"sequence_parallel": True}, "sequence_parallel"),
        ({"config_sequence_parallel": True}, "sequence_parallel"),
        ({"gather_output": True}, "gather_output"),
        ({"chunked_loss_supported": False}, "chunked_loss_supported"),
        ({"defer_embedding_wgrad_compute": True}, "defer_embedding_wgrad_compute"),
        ({"omit_weight": True}, "tensor weight"),
        ({"ndim": 1}, "2-D"),
        ({"dtype": torch.float32}, "bfloat16"),
    ],
)
def test_on_model_built_strict_rejects_invalid_output_layer(layer_kwargs: dict, match: str) -> None:
    model = SimpleNamespace(output_layer=_make_output_layer(**layer_kwargs))
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match=match):
        backend.on_model_built(_make_engine(), [model])


def test_on_model_built_strict_rejects_missing_output_layer() -> None:
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})

    with pytest.raises(RuntimeError, match="output_layer"):
        backend.on_model_built(_make_engine(), [SimpleNamespace()])


def test_lm_head_logprobs_fn_returns_none_for_off_and_observe(tmp_path: Path) -> None:
    for options in ({MODE_FIELD: "off"}, {MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)}):
        backend = AReaLNumericsBackend(options)
        assert backend.lm_head_logprobs_fn(_make_engine(), _default_areal_fn) is None


def test_lm_head_logprobs_fn_requires_configure_and_on_model_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    with pytest.raises(RuntimeError, match="configure"):
        backend.lm_head_logprobs_fn(_make_engine(), _default_areal_fn)

    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    backend.configure(_make_engine(), _make_tf_config())
    with pytest.raises(RuntimeError, match="on_model_built"):
        backend.lm_head_logprobs_fn(_make_engine(), _default_areal_fn)


def test_lm_head_logprobs_fn_signature_and_hook_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    backend = AReaLNumericsBackend(
        {
            MODE_FIELD: "strict",
            REAL_VOCAB_FIELD: 100,
            CANONICAL_VOCAB_FIELD: 128,
        }
    )
    engine = _make_engine(vocab_size=100)
    tf_config = _make_tf_config(padded_vocab_size=128)
    layer = _make_output_layer(local_vocab=128, hidden_dim=16)

    backend.configure(engine, tf_config)
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
    fn = backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    assert isinstance(fn, ChunkedLMHeadAdapter)
    actual_params = [
        (param.name, param.kind, param.default)
        for param in inspect.signature(fn).parameters.values()
    ]
    expected_params = [
        (param.name, param.kind, param.default)
        for param in inspect.signature(_default_areal_fn).parameters.values()
    ]
    assert actual_params == expected_params
    assert (
        integration.readback()["installed_hooks"]["logp"]
        == "rl_engine.integrations.orchestrators.areal.backend:ChunkedLMHeadAdapter"
    )


def test_lm_head_logprobs_fn_fails_when_other_hooks_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    integration = _make_strict_integration(hook_attention=False, hook_ffn=True)
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    engine = _make_engine(vocab_size=100)
    tf_config = _make_tf_config(padded_vocab_size=128)
    layer = _make_output_layer(local_vocab=128, hidden_dim=16)

    backend.configure(engine, tf_config)
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])

    with pytest.raises(RuntimeError, match="selected route\\(s\\) not installed: attention"):
        backend.lm_head_logprobs_fn(engine, _default_areal_fn)


def test_lm_head_logprobs_fn_vocab_cross_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    def _setup(
        options: dict,
        engine_vocab: int | None,
        tf_padded: int | None,
        local_vocab: int = 128,
    ):
        integration = _make_strict_integration()
        monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)
        backend = AReaLNumericsBackend({MODE_FIELD: "strict", **options})
        engine = _make_engine(vocab_size=engine_vocab)
        tf_config = _make_tf_config(padded_vocab_size=tf_padded)
        layer = _make_output_layer(local_vocab=local_vocab, hidden_dim=16)
        backend.configure(engine, tf_config)
        backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
        return backend, engine

    backend, engine = _setup({REAL_VOCAB_FIELD: 100}, 101, 128)
    with pytest.raises(RuntimeError, match="rl_kernel_real_vocab_size"):
        backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    backend, engine = _setup({CANONICAL_VOCAB_FIELD: 128}, 100, 256, local_vocab=256)
    with pytest.raises(RuntimeError, match="padded_vocab_size"):
        backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    backend, engine = _setup({}, 100, 256, local_vocab=128)
    with pytest.raises(RuntimeError, match="local_vocab \\* tp_world"):
        backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    backend, engine = _setup({}, 128, 128)
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)
    assert adapter.real_vocab_size == adapter.padded_vocab_size == 128

    for real in (0, -1):
        backend, engine = _setup({}, real, 128)
        with pytest.raises(RuntimeError, match="vocab_size must be positive"):
            backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    for real, padded in ((130, 128), (100, 129)):
        backend, engine = _setup({}, real, padded, local_vocab=padded)
        with pytest.raises(ValueError, match="positive and at most the even"):
            backend.lm_head_logprobs_fn(engine, _default_areal_fn)

    # Derived padded_vocab_size when tf_config.padded_vocab_size and canonical_vocab_size are unset
    backend, engine = _setup({}, 100, None, local_vocab=128)
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)
    assert adapter.real_vocab_size == 100
    assert adapter.padded_vocab_size == 128


def test_adapter_end_to_end_multi_chunk_temperature_bias_and_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    captured_requests: list[ArealLogpRequest] = []
    integration = _make_strict_integration()
    orig_execute = integration.execute

    def spy_execute(module, native, request, *args, **kwargs):
        captured_requests.append(request)
        return orig_execute(module, native, request, *args, **kwargs)

    monkeypatch.setattr(integration, "execute", spy_execute)
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)
    monkeypatch.setattr(
        backend_module,
        "strict_tp_lm_head_logits",
        lambda hidden, weight, bias, tp_group: F.linear(hidden, weight, bias),
    )
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)
    monkeypatch.setattr(backend_module, "install_from_config", lambda *_a, **_kw: integration)

    real_vocab, padded_vocab, hidden_dim = 11, 16, 8
    bias = torch.randn(padded_vocab, dtype=torch.bfloat16)
    layer = _make_output_layer(local_vocab=padded_vocab, hidden_dim=hidden_dim, bias=bias)
    engine = _make_engine(vocab_size=real_vocab)
    tf_config = _make_tf_config(padded_vocab_size=padded_vocab)

    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    backend.configure(engine, tf_config)
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)

    hidden = torch.randn(2, 3, hidden_dim, dtype=torch.bfloat16)
    labels = torch.tensor([[0, 5, 10], [3, 1, 7]], dtype=torch.long)
    temperature = 0.7

    out = adapter(
        layer,
        hidden,
        layer.weight,
        labels,
        temperature=temperature,
        chunk_size=2,
        logit_scale=1.0,
    )

    assert isinstance(out, _FakeChunkedOutput)
    for tensor in out:
        assert tensor.shape == (6,)
        assert tensor.dtype == torch.float32

    assert len(captured_requests) == 3
    for req in captured_requests:
        assert isinstance(req, ArealLogpRequest)
        assert req.with_entropy is True
        assert req.with_entropy_grad is False
        assert req.context.reuse_local_logits is True
        assert req.metadata == {
            "complete_sampling_support": True,
            "logits_are_temperature_scaled": True,
            "tp_rank": 0,
            "tp_world_size": 1,
            "real_vocab_size": real_vocab,
            "padded_vocab_size": padded_vocab,
        }

    raw_logits = F.linear(hidden.reshape(-1, hidden_dim), layer.weight, bias)
    raw_shard = raw_logits.float()
    scaled_real = ((raw_logits.float() / temperature).to(torch.bfloat16))[:, :real_vocab].float()
    log_probs = torch.log_softmax(scaled_real, dim=-1)
    ref_logp = log_probs[torch.arange(6), labels.reshape(-1)]
    ref_entropy = -(log_probs.exp() * log_probs).sum(dim=-1)

    torch.testing.assert_close(out.logprobs, ref_logp)
    torch.testing.assert_close(out.entropy, ref_entropy)
    torch.testing.assert_close(out.vocab_min, raw_shard.min(dim=-1).values)
    torch.testing.assert_close(out.vocab_max, raw_shard.max(dim=-1).values)
    torch.testing.assert_close(out.vocab_mean, raw_shard.mean(dim=-1))
    torch.testing.assert_close(out.vocab_norm, torch.linalg.vector_norm(raw_shard, ord=2, dim=-1))

    assert integration.readback()["operators"]["logp"]["call_count"] == 3


@pytest.mark.parametrize("bias_mode", ["skip_bias_add", "te_return_bias", "empty"])
def test_adapter_drops_separate_or_empty_bias(
    monkeypatch: pytest.MonkeyPatch, bias_mode: str
) -> None:
    torch.manual_seed(11)
    integration = _make_strict_integration()
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)
    monkeypatch.setattr(
        backend_module,
        "strict_tp_lm_head_logits",
        lambda hidden, weight, bias, tp_group: F.linear(hidden, weight, bias),
    )
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)

    bias = torch.full((0 if bias_mode == "empty" else 16,), 5.0, requires_grad=True)
    layer_skip = _make_output_layer(local_vocab=16, hidden_dim=8, bias=bias)
    if bias_mode != "empty":
        setattr(layer_skip, bias_mode, True)
    layer_nobias = _make_output_layer(local_vocab=16, hidden_dim=8, bias=None, skip_bias_add=False)
    layer_nobias.weight = layer_skip.weight

    hidden = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([1, 4, 9], dtype=torch.long)
    adapter = ChunkedLMHeadAdapter(integration, real_vocab_size=12, padded_vocab_size=16)

    out_skip = adapter(layer_skip, hidden, layer_skip.weight, labels, temperature=1.0, chunk_size=4)
    out_nobias = adapter(
        layer_nobias, hidden.detach(), layer_nobias.weight, labels, temperature=1.0, chunk_size=4
    )

    for actual, expected in zip(out_skip, out_nobias, strict=True):
        torch.testing.assert_close(actual, expected)
    out_skip.logprobs.sum().backward()
    assert bias.grad is None


def test_adapter_masking_skips_all_masked_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    integration = _make_strict_integration()
    proj_calls: list[int] = []
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)

    def fake_logits(hidden, weight, bias, tp_group):
        del tp_group
        proj_calls.append(int(hidden.shape[0]))
        return F.linear(hidden, weight, bias)

    monkeypatch.setattr(backend_module, "strict_tp_lm_head_logits", fake_logits)
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)

    layer = _make_output_layer(local_vocab=16, hidden_dim=8)
    adapter = ChunkedLMHeadAdapter(integration, real_vocab_size=12, padded_vocab_size=16)

    # Chunk 0 is all -100 (zero operator calls); Chunk 1 has mixed [3, -100].
    hidden = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([-100, -100, 3, -100], dtype=torch.long)
    out = adapter(layer, hidden, layer.weight, labels, temperature=1.0, chunk_size=2)

    assert proj_calls == [1]
    assert integration.readback()["operators"]["logp"]["call_count"] == 1
    for tensor in out:
        assert torch.equal(tensor[[0, 1, 3]], torch.zeros(3, dtype=torch.float32))
    assert out.logprobs[2].item() != 0.0

    out.logprobs.sum().backward()
    assert hidden.grad is not None
    assert torch.equal(hidden.grad[[0, 1, 3]], torch.zeros(3, 8, dtype=torch.bfloat16))
    assert hidden.grad[2].abs().sum().item() > 0.0


@pytest.mark.parametrize("num_tokens", [0, 4])
def test_adapter_empty_or_all_masked_has_exact_zero_gradients(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)

    def unexpected_projection(*_args):
        pytest.fail("empty or masked tokens must not reach the projection")

    monkeypatch.setattr(backend_module, "strict_tp_lm_head_logits", unexpected_projection)
    hidden = torch.empty(num_tokens, 8, dtype=torch.bfloat16).fill_(float("nan")).requires_grad_()
    bias = torch.full((16,), float("inf"), dtype=torch.bfloat16, requires_grad=True)
    layer = _make_output_layer(local_vocab=16, hidden_dim=8, bias=bias)
    layer.weight.requires_grad_()
    labels = torch.full((num_tokens,), -100, dtype=torch.long)

    adapter = ChunkedLMHeadAdapter(integration, real_vocab_size=12, padded_vocab_size=16)
    out = adapter(layer, hidden, layer.weight, labels, temperature=1.0, chunk_size=2)
    for tensor in out:
        assert torch.equal(tensor, torch.zeros(num_tokens, dtype=torch.float32))
    assert all(not metric.requires_grad and metric.grad_fn is None for metric in out[1:])
    out.logprobs.sum().backward()
    for tensor in (hidden, layer.weight, bias):
        assert tensor.grad is not None
        assert torch.equal(tensor.grad, torch.zeros_like(tensor))
    assert "logp" not in integration.readback()["operators"]


def test_adapter_input_and_label_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    integration = _make_strict_integration()
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)
    layer = _make_output_layer(local_vocab=16, hidden_dim=8)
    adapter = ChunkedLMHeadAdapter(integration, real_vocab_size=12, padded_vocab_size=16)
    hidden = torch.randn(2, 8, dtype=torch.bfloat16)

    for bad_label in (-1, -101, 12, 15):
        with pytest.raises(ValueError, match="labels must be -100"):
            adapter(
                layer,
                hidden,
                layer.weight,
                torch.tensor([0, bad_label], dtype=torch.long),
                temperature=1.0,
                chunk_size=4,
            )

    with pytest.raises(TypeError, match="integer dtype"):
        adapter(
            layer,
            hidden,
            layer.weight,
            torch.zeros(2, dtype=torch.float32),
            temperature=1.0,
            chunk_size=2,
        )
    with pytest.raises(TypeError, match="integer dtype"):
        adapter(
            layer,
            hidden,
            layer.weight,
            torch.zeros(2, dtype=torch.bool),
            temperature=1.0,
            chunk_size=2,
        )
    for bad_temp in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="temperature"):
            adapter(
                layer,
                hidden,
                layer.weight,
                torch.zeros(2, dtype=torch.long),
                temperature=bad_temp,
                chunk_size=2,
            )
    for bad_scale in (0.0, -0.5, 0.5, 2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="logit_scale"):
            adapter(
                layer,
                hidden,
                layer.weight,
                torch.zeros(2, dtype=torch.long),
                temperature=1.0,
                chunk_size=2,
                logit_scale=bad_scale,
            )
    for bad_chunk in (0, -2, True):
        with pytest.raises(ValueError, match="chunk_size"):
            adapter(
                layer,
                hidden,
                layer.weight,
                torch.zeros(2, dtype=torch.long),
                temperature=1.0,
                chunk_size=bad_chunk,
            )
    with pytest.raises(ValueError, match="token count"):
        adapter(
            layer,
            hidden,
            layer.weight,
            torch.zeros(3, dtype=torch.long),
            temperature=1.0,
            chunk_size=2,
        )
    with pytest.raises(RuntimeError, match="sequence_parallel"):
        adapter(
            _make_output_layer(local_vocab=16, hidden_dim=8, sequence_parallel=True),
            hidden,
            layer.weight,
            torch.zeros(2, dtype=torch.long),
            temperature=1.0,
            chunk_size=2,
        )
    with pytest.raises(RuntimeError, match="gather_output"):
        adapter(
            _make_output_layer(local_vocab=16, hidden_dim=8, gather_output=True),
            hidden,
            layer.weight,
            torch.zeros(2, dtype=torch.long),
            temperature=1.0,
            chunk_size=2,
        )


@pytest.mark.parametrize(
    ("dtype", "temperature", "skip_bias_add"),
    [
        (torch.float32, 1.0, False),
        (torch.bfloat16, 0.7, False),
        (torch.bfloat16, 0.7, True),
    ],
)
def test_adapter_recomputes_one_chunk_at_a_time_and_matches_unchunked_autograd(
    dtype: torch.dtype,
    temperature: float,
    skip_bias_add: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(23)
    integration = _make_strict_integration()
    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)
    projected: list[tuple[bool, int, weakref.ReferenceType[torch.Tensor]]] = []

    def project(hidden, weight, bias, _group):
        if projected:
            assert projected[-1][2]() is None
        logits = F.linear(hidden, weight, bias)
        projected.append((torch.is_grad_enabled(), logits.shape[0], weakref.ref(logits)))
        return logits

    monkeypatch.setattr(backend_module, "strict_tp_lm_head_logits", project)

    real_vocab, padded_vocab, hidden_dim = 10, 16, 6
    labels = torch.tensor([1, -100, 9, 4, -100, -100, 0], dtype=torch.long)
    upstream = torch.tensor([0.5, 1.0, -0.3, 1.2, 2.0, -1.0, -0.8], dtype=torch.float32)
    hidden = torch.randn(labels.numel(), hidden_dim, dtype=dtype, requires_grad=True)
    weight = torch.randn(padded_vocab, hidden_dim, dtype=dtype, requires_grad=True)
    bias = torch.randn(padded_vocab, dtype=dtype, requires_grad=True)

    layer = _make_output_layer(
        local_vocab=padded_vocab, hidden_dim=hidden_dim, bias=bias, skip_bias_add=skip_bias_add
    )
    adapter = ChunkedLMHeadAdapter(
        integration, real_vocab_size=real_vocab, padded_vocab_size=padded_vocab
    )
    out = adapter(layer, hidden, weight, labels, temperature=temperature, chunk_size=2)
    assert out.logprobs.requires_grad
    assert all(not metric.requires_grad and metric.grad_fn is None for metric in out[1:])
    assert [(enabled, rows) for enabled, rows, _ in projected] == [
        (False, 1),
        (False, 2),
        (False, 1),
    ]
    assert all(ref() is None for _, _, ref in projected)
    calls = integration.readback()["operators"]["logp"]["call_count"]
    assert calls == 3

    (out.logprobs * upstream).sum().backward()
    assert [(enabled, rows) for enabled, rows, _ in projected[3:]] == [
        (True, 1),
        (True, 2),
        (True, 1),
    ]
    assert all(ref() is None for _, _, ref in projected)
    assert integration.readback()["operators"]["logp"]["call_count"] == calls

    h_ref = hidden.detach().clone().requires_grad_()
    w_ref = weight.detach().clone().requires_grad_()
    b_ref = bias.detach().clone().requires_grad_()
    active = labels != -100
    logits = F.linear(h_ref, w_ref, None if skip_bias_add else b_ref)
    if temperature != 1.0:
        logits = (logits.float() / temperature).to(torch.bfloat16)
    ref_logp = logits[active, :real_vocab].float().log_softmax(dim=-1)
    ref_selected = ref_logp.gather(1, labels[active, None]).squeeze(1)
    (ref_selected * upstream[active]).sum().backward()

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 3e-2)
    torch.testing.assert_close(out.logprobs[active], ref_selected)
    torch.testing.assert_close(hidden.grad, h_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(weight.grad, w_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bias.grad, b_ref.grad, atol=atol, rtol=rtol)
    if skip_bias_add:
        assert bias.grad is None
    assert hidden.grad is not None
    assert torch.equal(hidden.grad[~active], torch.zeros_like(hidden[~active]))


@pytest.mark.parametrize(
    ("real_vocab", "padded_vocab", "labels_list"),
    [
        (7, 8, [1, 5, -100, 6]),
        (4, 8, [0, 3, -100, 2]),  # rank 1 has local_real == 0
    ],
)
def test_adapter_two_shard_tp_local_vocab_telemetry_and_global_logp(
    real_vocab: int,
    padded_vocab: int,
    labels_list: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(31)
    hidden_dim = 6
    local_vocab = padded_vocab // 2

    full_weight = torch.randn(padded_vocab, hidden_dim, dtype=torch.bfloat16)
    full_bias = torch.randn(padded_vocab, dtype=torch.bfloat16)
    hidden = torch.randn(len(labels_list), hidden_dim, dtype=torch.bfloat16)
    labels = torch.tensor(labels_list, dtype=torch.long)

    barrier = threading.Barrier(2)
    slot_lock = threading.Lock()
    slots: list[torch.Tensor | None] = [None, None]

    def fake_all_gather(output_list, tensor, group=None):
        rank = int(group.rank())
        with slot_lock:
            slots[rank] = tensor.detach().clone()
        barrier.wait(timeout=5.0)
        for idx, out_tensor in enumerate(output_list):
            src = slots[idx]
            assert src is not None
            out_tensor.copy_(src)
        barrier.wait(timeout=5.0)

    monkeypatch.setattr(megatron_operators, "_require_nvidia_cuda", lambda *_a: None)
    monkeypatch.setattr(
        backend_module,
        "strict_tp_lm_head_logits",
        lambda h, w, b, tp_group: F.linear(h, w, b),
    )
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    def run_rank(rank: int):
        tp_group = _FakeTPGroup(rank, 2)
        w_shard = (
            full_weight[rank * local_vocab : (rank + 1) * local_vocab].clone().requires_grad_(True)
        )
        b_shard = (
            full_bias[rank * local_vocab : (rank + 1) * local_vocab].clone().requires_grad_(True)
        )
        h_rank = hidden.clone().requires_grad_(True)
        layer = _make_output_layer(
            local_vocab=local_vocab,
            hidden_dim=hidden_dim,
            bias=b_shard,
            tp_group=tp_group,
        )
        layer.weight = w_shard
        integration = _make_strict_integration()
        adapter = ChunkedLMHeadAdapter(
            integration, real_vocab_size=real_vocab, padded_vocab_size=padded_vocab
        )
        out = adapter(layer, h_rank, w_shard, labels, temperature=0.8, chunk_size=2)
        out.logprobs.sum().backward()
        return out, h_rank.grad, w_shard.grad, b_shard.grad, integration.readback()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut0 = pool.submit(run_rank, 0)
        fut1 = pool.submit(run_rank, 1)
        out0, hg0, wg0, bg0, rb0 = fut0.result(timeout=10.0)
        out1, hg1, wg1, bg1, rb1 = fut1.result(timeout=10.0)

    torch.testing.assert_close(out0.logprobs, out1.logprobs)
    torch.testing.assert_close(out0.entropy, out1.entropy)
    assert not torch.equal(out0.vocab_mean, out1.vocab_mean)

    assert rb0["operators"]["logp"]["call_count"] == 2
    assert rb1["operators"]["logp"]["call_count"] == 2

    # Compare against single-rank full-vocab reference
    h_ref = hidden.clone().requires_grad_(True)
    w_ref = full_weight.clone().requires_grad_(True)
    b_ref = full_bias.clone().requires_grad_(True)
    active = labels != -100
    raw_logits = F.linear(h_ref, w_ref, b_ref)
    scaled_real = ((raw_logits.float() / 0.8).to(torch.bfloat16))[:, :real_vocab].float()
    log_probs = torch.log_softmax(scaled_real, dim=-1)
    safe_targets = torch.where(active, labels, torch.zeros_like(labels))
    ref_logp = torch.where(
        active,
        log_probs[torch.arange(len(labels_list)), safe_targets],
        torch.zeros(len(labels_list), dtype=torch.float32),
    )
    ref_entropy = torch.where(
        active,
        -(log_probs.exp() * log_probs).sum(dim=-1),
        torch.zeros(len(labels_list), dtype=torch.float32),
    )
    ref_logp.sum().backward()

    torch.testing.assert_close(out0.logprobs, ref_logp)
    torch.testing.assert_close(out0.entropy, ref_entropy)
    for rank, out in enumerate((out0, out1)):
        start = rank * local_vocab
        shard = F.linear(
            hidden[active],
            full_weight[start : start + local_vocab],
            full_bias[start : start + local_vocab],
        ).float()
        for actual, expected in zip(
            out[2:],
            (
                shard.min(dim=-1).values,
                shard.max(dim=-1).values,
                shard.mean(dim=-1),
                (shard.square().sum(dim=-1)).sqrt(),
            ),
            strict=True,
        ):
            torch.testing.assert_close(actual[active], expected)
            assert torch.equal(actual[~active], torch.zeros_like(actual[~active]))
    torch.testing.assert_close(hg0 + hg1, h_ref.grad, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(torch.cat((wg0, wg1), dim=0), w_ref.grad, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(torch.cat((bg0, bg1), dim=0), b_ref.grad, atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("failure_phase", ["model", "readiness"])
def test_prepared_startup_rolls_back_patch_and_environment_and_can_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_phase: str
) -> None:
    from rl_engine.integrations.engines.train.megatron import runtime as runtime

    class Attention:
        def forward(self, hidden):
            return hidden

    class MLP:
        def forward(self, hidden):
            return hidden

    original_attention = Attention.forward
    original_ffn = MLP.forward
    for name in (
        "_patch_layer_alignment_diagnostics",
        "_patch_strict_rocm_rope",
        "_patch_strict_attention_projections",
        "_patch_strict_te_rms_norm",
    ):
        monkeypatch.setattr(runtime, name, lambda: None)

    def initialize(_args, **kwargs):
        return runtime.install_megatron_integration(
            backend._config.plan, attention_classes=(Attention,), ffn_classes=(MLP,), **kwargs
        )

    monkeypatch.setattr(install_module, "initialize_from_environment", initialize)
    monkeypatch.setenv("RL_KERNEL_FFN_CASE", "before")
    backend = AReaLNumericsBackend({MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})
    engine = _make_engine(vocab_size=100)
    config = _make_tf_config(padded_vocab_size=128)
    backend.configure(engine, config)
    assert Attention.forward is not original_attention and MLP.forward is not original_ffn
    assert runtime._INSTALL_TRANSACTION.get() is None
    assert get_active_integration("megatron") is None
    assert not list(tmp_path.glob("*.json"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(lambda: runtime._INSTALL_LOCK.acquire(timeout=2)).result()
        pool.submit(runtime._INSTALL_LOCK.release).result()
    with pytest.raises(RuntimeError, match="already in progress"):
        with runtime.megatron_install_transaction():
            pass

    if failure_phase == "model":
        with pytest.raises(RuntimeError, match="at least one built model"):
            backend.on_model_built(engine, [])
    else:
        backend.on_model_built(
            engine,
            [SimpleNamespace(output_layer=_make_output_layer(local_vocab=128, hidden_dim=16))],
        )
        integration = backend._integration
        original_check = backend_module.assert_installation_ready
        monkeypatch.setattr(
            backend_module,
            "assert_installation_ready",
            lambda *_: (_ for _ in ()).throw(RuntimeError("readiness failed")),
        )
        with pytest.raises(RuntimeError, match="readiness failed"):
            backend.lm_head_logprobs_fn(engine, _default_areal_fn)
        assert "logp" not in integration.readback()["installed_hooks"]
        monkeypatch.setattr(backend_module, "assert_installation_ready", original_check)
    assert Attention.forward is original_attention and MLP.forward is original_ffn
    assert os.environ["RL_KERNEL_FFN_CASE"] == "before"
    assert runtime._PREPARED_INSTALL is None
    assert get_active_integration("megatron") is None
    assert not list(tmp_path.glob("*.json"))

    backend.configure(engine, config)
    backend.on_model_built(
        engine, [SimpleNamespace(output_layer=_make_output_layer(local_vocab=128, hidden_dim=16))]
    )
    assert not list(tmp_path.glob("*.json"))
    assert isinstance(backend.lm_head_logprobs_fn(engine, _default_areal_fn), ChunkedLMHeadAdapter)
    assert get_active_integration("megatron") is not None
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("extra_args", [{}, {"sequence_parallel": True}])
def test_readiness_failure_restores_engine_and_bridge(monkeypatch, extra_args):
    engine = _make_engine()
    original = engine.tf_config = _make_tf_config(sequence_parallel=True)
    rebuilt = _make_tf_config(sequence_parallel=False)

    def set_extra_args(*, sequence_parallel):
        engine.bridge.extra_args["sequence_parallel"] = sequence_parallel
        engine.bridge.sequence_parallel = sequence_parallel
        engine.bridge.config = rebuilt

    engine.bridge = SimpleNamespace(
        config=original,
        sequence_parallel=True,
        set_extra_args=set_extra_args,
        extra_args=dict(extra_args),
    )
    monkeypatch.setattr(
        backend_module, "install_from_config", lambda *args, **kwargs: _make_strict_integration()
    )
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    backend.configure(engine, original)
    assert engine.tf_config is rebuilt
    with pytest.raises(RuntimeError, match="at least one"):
        backend.on_model_built(engine, [])
    assert engine.tf_config is original
    assert engine.bridge.extra_args == extra_args
    assert engine.bridge.config is original
    assert engine.bridge.sequence_parallel is True
    assert original.sequence_parallel is True


def test_readiness_failure_removes_later_tf_config_if_originally_absent(monkeypatch):
    engine = _make_engine()
    if hasattr(engine, "tf_config"):
        del engine.tf_config
    original = _make_tf_config()
    monkeypatch.setattr(
        backend_module, "install_from_config", lambda *args, **kwargs: _make_strict_integration()
    )
    backend = AReaLNumericsBackend({MODE_FIELD: "strict"})
    backend.configure(engine, original)
    engine.tf_config = original
    with pytest.raises(RuntimeError, match="at least one"):
        backend.on_model_built(engine, [])
    assert not hasattr(engine, "tf_config")
