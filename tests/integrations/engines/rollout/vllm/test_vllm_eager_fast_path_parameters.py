# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM's parameter classes keep the strict ops' eager fast path, and only after a check."""

from __future__ import annotations

import pytest
import torch

import rl_engine.backends.cuda.ffn.ffn as cuda_ffn
import rl_engine.integrations.engines.rollout.vllm.runtime as vllm_runtime
from rl_engine.reference.norm import rms_norm
from rl_engine.utils import eager_dispatch


@pytest.fixture
def parameter():
    # Imported here, not at collection: other tests check that importing the
    # integration modules does not pull vLLM in.
    return pytest.importorskip("vllm.model_executor.parameter")


@pytest.fixture
def fresh_transparent_registry(monkeypatch):
    monkeypatch.setattr(eager_dispatch, "_TRANSPARENT_ROOTS", [])
    monkeypatch.setattr(
        eager_dispatch, "_TYPE_ALLOWED", {torch.Tensor: True, torch.nn.Parameter: True}
    )


def _vllm_weight(cls, value):
    # Skips vLLM's __init__ (it needs a tensor-parallel group); the class and
    # its __torch_function__ are what the fast-path guard looks at.
    return torch.Tensor._make_subclass(cls, value, False)


def test_vllm_parameters_are_registered_only_after_the_forwarding_check(
    fresh_transparent_registry, parameter
):
    weight = _vllm_weight(parameter.ModelWeightParameter, torch.ones(4, 4))
    with torch.inference_mode():
        assert not eager_dispatch.direct_call_allowed(weight)
    assert vllm_runtime._allow_vllm_parameters_on_eager_fast_path()
    assert eager_dispatch._TRANSPARENT_ROOTS == [parameter.BasevLLMParameter]
    with torch.inference_mode():
        for cls in (
            parameter.ModelWeightParameter,
            parameter.PackedColumnParameter,
            parameter.RowvLLMParameter,
        ):
            assert eager_dispatch.direct_call_allowed(_vllm_weight(cls, torch.ones(4, 4)))


def test_packed_ffn_with_vllm_weights_runs_the_body(
    fresh_transparent_registry, parameter, monkeypatch
):
    assert vllm_runtime._allow_vllm_parameters_on_eager_fast_path()
    calls = []
    monkeypatch.setattr(
        cuda_ffn, "_qwen3_ffn_packed_inference_impl", lambda *a: calls.append("body")
    )
    monkeypatch.setattr(cuda_ffn, "_qwen3_ffn_packed_inference_op", lambda *a: calls.append("op"))
    hidden = torch.ones(2, 4)
    gate_up = _vllm_weight(parameter.ModelWeightParameter, torch.ones(8, 4))
    down = _vllm_weight(parameter.ModelWeightParameter, torch.ones(4, 4))
    with torch.inference_mode():
        cuda_ffn._qwen3_ffn_packed_inference(hidden, gate_up, down)
    cuda_ffn._qwen3_ffn_packed_inference(hidden, gate_up, down)
    assert calls == ["body", "op"]


def test_vllm_weight_matches_the_op_bitwise(fresh_transparent_registry, parameter):
    assert vllm_runtime._allow_vllm_parameters_on_eager_fast_path()
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(5, 64, generator=generator).to(torch.bfloat16)
    plain = torch.randn(64, generator=generator).to(torch.bfloat16)
    weight = _vllm_weight(parameter.ModelWeightParameter, plain.clone())
    with torch.inference_mode():
        fast = rms_norm.strict_rms_norm(x, weight, eps=1e-6)
        via_op = torch.ops.rl_kernel.strict_rms_norm(x, weight, 1e-6)
        via_op_plain = torch.ops.rl_kernel.strict_rms_norm(x, plain, 1e-6)
    assert type(fast) is type(via_op) is type(via_op_plain) is torch.Tensor
    assert torch.equal(fast, via_op) and torch.equal(fast, via_op_plain)
