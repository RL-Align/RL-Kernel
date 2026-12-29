# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Install Qwen3 Q/K RMSNorm and RoPE on the vLLM Attention route."""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

from rl_engine.integrations.engines.rollout.vllm import ascend_attention, ascend_block_norm
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.runtime.plan import IntegrationPlan


def _stub_qwen3(monkeypatch):
    class Qwen3Attention:
        def __init__(self):
            self.bound = False

    modules = {
        "vllm": NS(),
        "vllm.model_executor": NS(),
        "vllm.model_executor.models": NS(),
        "vllm.model_executor.models.qwen3": NS(Qwen3Attention=Qwen3Attention),
    }
    for path, module in modules.items():
        monkeypatch.setitem(sys.modules, path, module)
    return Qwen3Attention


def test_attention_rollout_binds_qk_without_attention_kernel(monkeypatch):
    Qwen3Attention = _stub_qwen3(monkeypatch)
    bound = []
    published = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime, "set_active_integration", lambda *args: published.append(args)
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk.bind_rollout_qk",
        lambda layer: bound.append(layer),
    )
    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/R")
    )
    layer = Qwen3Attention()

    assert published
    assert layer.bound is False
    assert bound == [layer]
    assert integration.readback()["installed_hooks"]["attention"] == (
        "Qwen3Attention.q_norm,k_norm,rotary_emb"
    )


def test_attention_production_does_not_bind_qk(monkeypatch):
    Qwen3Attention = _stub_qwen3(monkeypatch)
    bound = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk.bind_rollout_qk",
        lambda layer: bound.append(layer),
    )

    vllm_runtime.install_vllm_integration(IntegrationPlan.from_case_ids(attention="P/P"))
    Qwen3Attention()
    assert bound == []


def test_failed_later_hook_restores_qk_init(monkeypatch):
    Qwen3Attention = _stub_qwen3(monkeypatch)
    original = Qwen3Attention.__init__

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: pytest.fail())
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_qk.bind_rollout_qk",
        lambda layer: None,
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("ffn hook failed")

    monkeypatch.setattr(ascend_attention, "install_ascend_attention", lambda *_: lambda: None)
    monkeypatch.setattr(ascend_block_norm, "install_ascend_block_norm", lambda *_: lambda: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", fail)
    with pytest.raises(RuntimeError, match="ffn hook failed"):
        vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R")
        )
    assert Qwen3Attention.__init__ is original
    assert not hasattr(Qwen3Attention, "_rl_kernel_ascend_qk_original_init")
