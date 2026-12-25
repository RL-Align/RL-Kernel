# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check installer rollback and the readback left by normal process exit."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.common.state import get_active_integration
from rl_engine.runtime.plan import IntegrationPlan


def test_vllm_install_rollback_before_worker_activation(monkeypatch, tmp_path):
    from rl_engine.integrations.common import state
    from rl_engine.integrations.engines.rollout.vllm import runtime

    monkeypatch.setattr(state, "_ACTIVE", {})
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    monkeypatch.setattr(runtime, "_allow_vllm_parameters_on_eager_fast_path", lambda: False)
    target = SimpleNamespace(forward=object())
    original = target.forward
    attempts = []

    def install(integration):
        assert get_active_integration("vllm") is None
        runtime.set_patch_attribute(target, "forward", integration)
        integration.record_installed_hook("ffn", "test.forward")
        attempts.append(integration)
        if len(attempts) == 1:
            raise RuntimeError("injected patch failure")

    monkeypatch.setattr(runtime, "_install_vllm_patches", install)
    plan = IntegrationPlan.from_groups("G2")
    with pytest.raises(RuntimeError, match="injected patch failure"):
        runtime.install_vllm_integration(plan)
    assert target.forward is original
    assert get_active_integration("vllm") is None
    assert not list(tmp_path.iterdir())

    active = runtime.install_vllm_integration(plan)
    try:
        assert target.forward is active is get_active_integration("vllm")
        assert not list(tmp_path.iterdir())
        active.activate_persistence()
        (path,) = tmp_path.glob("vllm-rollout-*.json")
        assert json.loads(path.read_text())["installed_hooks"]["ffn"] == "test.forward"
    finally:
        active.disarm()


def _retry_megatron():
    from megatron.core.transformer.transformer_layer import TransformerLayer

    from rl_engine.integrations.engines.train.megatron import runtime

    original = TransformerLayer.forward
    sys.modules["megatron.core.transformer.linear_cross_entropy"] = None
    classes = {"attention_classes": (), "ffn_classes": ()}
    with pytest.raises(ModuleNotFoundError, match="linear_cross_entropy"):
        runtime.install_megatron_integration(IntegrationPlan.from_groups("G4"), **classes)
    assert get_active_integration("megatron") is None
    assert TransformerLayer.forward is original
    assert not hasattr(TransformerLayer, runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER)
    assert not list(Path(os.environ["RL_KERNEL_READBACK_DIR"]).iterdir())
    return runtime.install_megatron_integration(IntegrationPlan.from_groups("G1"), **classes)


def _retry_vllm(group):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    from vllm.v1.sample.ops import topk_topp_sampler
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.engines.rollout.vllm import runtime

    original_layer = Qwen3DecoderLayer.forward
    original_capture = topk_topp_sampler.apply_top_k_top_p
    original_head = ParallelLMHead.__init__
    original_loader = VocabParallelEmbedding.weight_loader
    original_logits = Qwen3ForCausalLM.compute_logits
    original_sampler = Sampler.forward

    def assert_rolled_back():
        assert get_active_integration("vllm") is None
        assert Qwen3DecoderLayer.forward is original_layer
        assert not hasattr(Qwen3DecoderLayer, runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER)
        assert topk_topp_sampler.apply_top_k_top_p is original_capture
        assert ParallelLMHead.__init__ is original_head
        assert not hasattr(ParallelLMHead, runtime._PATCH_MARKER)
        assert VocabParallelEmbedding.weight_loader is original_loader
        assert Qwen3ForCausalLM.compute_logits is original_logits
        assert Sampler.forward is original_sampler
        assert not list(Path(os.environ["RL_KERNEL_READBACK_DIR"]).iterdir())

    os.environ["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] = "256"
    os.environ["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] = "128"
    with pytest.raises(RuntimeError, match="invalid strict rollout vocab contract"):
        runtime.install_vllm_integration(IntegrationPlan.from_groups("G4"))
    assert_rolled_back()

    os.environ["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] = "512"
    backend = AttentionBackendEnum.FLASH_ATTN
    previous_path = "test.previous.AttentionBackend"
    register_backend(backend, previous_path)
    original_backend = runtime._RLK_ATTENTION_BACKEND
    patch_sampler = runtime._patch_sampler

    def fail_after_sampler(*args, **kwargs):
        patch_sampler(*args, **kwargs)
        assert get_active_integration("vllm") is None
        assert Sampler.forward is not original_sampler
        assert backend.get_path() != previous_path
        raise RuntimeError("injected failure after backend registration")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime, "_patch_sampler", fail_after_sampler)
        with pytest.raises(RuntimeError, match="injected failure after backend registration"):
            runtime.install_vllm_integration(IntegrationPlan.from_groups("G3,G4"))
    assert_rolled_back()
    assert backend.get_path() == previous_path
    assert runtime._RLK_ATTENTION_BACKEND is original_backend
    assert not hasattr(runtime, "RlKernelAttentionBackend")
    backend.clear_override()

    integration = runtime.install_vllm_integration(IntegrationPlan.from_groups(group))
    # Only the worker that loads a model publishes rollout evidence.
    assert not list(Path(os.environ["RL_KERNEL_READBACK_DIR"]).iterdir())
    integration.activate_persistence()
    if group == "G4":
        assert ParallelLMHead.__init__ is not original_head
        assert getattr(ParallelLMHead, runtime._PATCH_MARKER) is original_head
        assert VocabParallelEmbedding.weight_loader is not original_loader
        assert Qwen3ForCausalLM.compute_logits is not original_logits
        assert Sampler.forward is not original_sampler
    return integration


@pytest.mark.parametrize(
    ("framework", "group"), [("megatron", "G1"), ("vllm", "G1"), ("vllm", "G4")]
)
def test_readback_on_exit_after_install_rollback(tmp_path, framework, group):
    if importlib.util.find_spec(framework) is None:
        pytest.skip(f"real installer subprocess requires {framework}")
    child = subprocess.run(
        [sys.executable, "-m", __name__, framework, group],
        env={
            **os.environ,
            "RL_KERNEL_READBACK_DIR": str(tmp_path),
            "RL_KERNEL_LAYER_ALIGNMENT_DIAGNOSTICS": "1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    target = "training" if framework == "megatron" else "rollout"
    (path,) = tmp_path.glob(f"{framework}-{target}-*.json")
    readback = json.loads(path.read_text())
    assert readback["plan"] == IntegrationPlan.from_groups(group).to_dict()
    expected_paths = ("rmsnorm", "rope") if group == "G1" else ("lm_head", "selected_logp")
    for subpath in expected_paths:
        assert readback["groups"][group]["subpaths"][subpath]["installed_hooks"]


if __name__ == "__main__":
    framework, group = sys.argv[1:]
    # Its atexit callback runs after the later successful installation's callback.
    standalone = FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=IntegrationPlan.from_mode("off"),
        rl_kernel_operators={},
    )
    with pytest.MonkeyPatch.context() as patch:
        if framework == "vllm" and not torch.cuda.is_available():
            from rl_engine.integrations.engines.rollout.vllm import runtime
            from rl_engine.ops.gemm import det_gemm

            # The CPU test exercises the real hooks without loading the CUDA extension.
            patch.setattr(runtime, "_install_flash_attn_ops_compatibility", lambda: None)
            patch.setattr(
                det_gemm, "DetGemmOp", lambda: SimpleNamespace(linear=torch.nn.functional.linear)
            )
        installed = _retry_megatron() if framework == "megatron" else _retry_vllm(group)
    assert get_active_integration(framework) is installed
