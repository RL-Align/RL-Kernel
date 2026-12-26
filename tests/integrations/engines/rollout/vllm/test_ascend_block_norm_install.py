# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Install Qwen3 decoder block norms on the vLLM Attention and FFN routes."""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.runtime.plan import IntegrationPlan


def _stub_qwen3(monkeypatch):
    class Qwen3Model:
        def __init__(self):
            self.layers = []
            self.norm = NS()

    modules = {
        "vllm": NS(),
        "vllm.model_executor": NS(),
        "vllm.model_executor.models": NS(),
        "vllm.model_executor.models.qwen3": NS(Qwen3Model=Qwen3Model),
    }
    for path, module in modules.items():
        monkeypatch.setitem(sys.modules, path, module)
    return Qwen3Model


def test_attention_and_ffn_bind_block_norms(monkeypatch):
    Qwen3Model = _stub_qwen3(monkeypatch)
    bound = []
    published = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(
        vllm_runtime, "set_active_integration", lambda *args: published.append(args)
    )
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm.bind_rollout",
        lambda model: bound.append(model),
    )

    integration = vllm_runtime.install_vllm_integration(
        IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R")
    )
    model = Qwen3Model()

    assert published
    assert bound == [model]
    assert integration.readback()["installed_hooks"]["attention"] == (
        "Qwen3Model.ascend_block_norm"
    )


def test_ffn_only_does_not_bind_block_norms(monkeypatch):
    Qwen3Model = _stub_qwen3(monkeypatch)
    bound = []

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", lambda *_: None)
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm.bind_rollout",
        lambda model: bound.append(model),
    )

    vllm_runtime.install_vllm_integration(IntegrationPlan.from_case_ids(ffn="P/R"))
    Qwen3Model()
    assert bound == []
    assert Qwen3Model.__init__ is not None


def test_failed_later_hook_restores_block_norm_init(monkeypatch):
    Qwen3Model = _stub_qwen3(monkeypatch)
    original = Qwen3Model.__init__

    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda *_: None)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", lambda *_: pytest.fail())
    monkeypatch.setattr(
        "rl_engine.integrations.engines.rollout.vllm.ascend_block_norm.bind_rollout",
        lambda model: None,
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("ffn hook failed")

    monkeypatch.setattr(vllm_runtime, "_patch_qwen_ffn", fail)
    with pytest.raises(RuntimeError, match="ffn hook failed"):
        vllm_runtime.install_vllm_integration(
            IntegrationPlan.from_case_ids(attention="P/R", ffn="P/R")
        )
    assert Qwen3Model.__init__ is original
