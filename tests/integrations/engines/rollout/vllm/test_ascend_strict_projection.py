# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Attention projections must bind the class the engine dispatches.

vLLM calls ``layer.quant_method.apply``. vLLM-Ascend installs OOT linear
layers whose ``quant_method`` is ``AscendUnquantizedLinearMethod``, and that
subclass overrides ``apply``, so patching only the upstream base class leaves
QKV / o_proj on the native Ascend GEMM while provenance still reports
RL-Kernel det_gemm. These tests pin the resolution and the fail-closed check.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.runtime import _patch_qwen3_strict_model

NATIVE_BASE_VALUE = -1.0
NATIVE_ASCEND_VALUE = -2.0


def _base_method_cls():
    """Fresh stand-in for vLLM's ``UnquantizedLinearMethod``."""

    class UnquantizedLinearMethod:
        def apply(self, layer, x, bias=None):
            del bias
            return x.new_full((*x.shape[:-1], layer.weight.shape[0]), NATIVE_BASE_VALUE)

    return UnquantizedLinearMethod


def _ascend_method_cls(base_cls):
    """Fresh stand-in for ``AscendUnquantizedLinearMethod``; overrides ``apply``."""

    class AscendUnquantizedLinearMethod(base_cls):
        def apply(self, layer, x, bias=None):
            del bias
            return x.new_full((*x.shape[:-1], layer.weight.shape[0]), NATIVE_ASCEND_VALUE)

    return AscendUnquantizedLinearMethod


def _rms_norm_cls():
    class RMSNorm:
        def __init__(self):
            self.variance_size_override = None
            self.has_weight = True
            self.hidden_size = 2
            self.weight = torch.tensor([1.5, 0.5])
            self.variance_epsilon = 1e-6

        def forward_cuda(self, x, residual=None):
            del residual
            return x

        def forward_native(self, x, residual=None):
            del residual
            return x

    return RMSNorm


def _layer_cls():
    class LinearLayer:
        def __init__(self, method):
            self.weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            self.quant_method = method

    return LinearLayer


def _attention_cls(layer_cls, method_cls):
    class Attention:
        def __init__(self):
            self.qkv_proj = layer_cls(method_cls())
            self.o_proj = layer_cls(method_cls())

    return Attention


def _install_fake_upstream_linear(monkeypatch, method_cls):
    module = types.ModuleType("vllm.model_executor.layers.linear")
    module.UnquantizedLinearMethod = method_cls
    module.RowParallelLinear = object
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", module)


def _install_fake_vllm_ascend(monkeypatch, method_cls):
    module = types.ModuleType("vllm_ascend.ops.linear")
    module.AscendUnquantizedLinearMethod = method_cls
    package = types.ModuleType("vllm_ascend.ops")
    package.linear = module
    root = types.ModuleType("vllm_ascend")
    root.ops = package
    monkeypatch.setitem(sys.modules, "vllm_ascend", root)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.linear", module)


def test_resolve_linear_method_cls_prefers_ascend_oot_class(monkeypatch):
    base = _base_method_cls()
    ascend = _ascend_method_cls(base)
    _install_fake_upstream_linear(monkeypatch, base)
    _install_fake_vllm_ascend(monkeypatch, ascend)
    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "npu")

    assert vllm_runtime._resolve_linear_method_cls() is ascend


def test_resolve_linear_method_cls_keeps_upstream_off_npu(monkeypatch):
    base = _base_method_cls()
    ascend = _ascend_method_cls(base)
    _install_fake_upstream_linear(monkeypatch, base)
    _install_fake_vllm_ascend(monkeypatch, ascend)
    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "cuda")
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: False)

    assert vllm_runtime._resolve_linear_method_cls() is base


def test_resolve_linear_method_cls_falls_back_without_vllm_ascend(monkeypatch):
    base = _base_method_cls()
    _install_fake_upstream_linear(monkeypatch, base)
    # Importing vllm_ascend.ops.linear raises ImportError when the entry is None.
    monkeypatch.setitem(sys.modules, "vllm_ascend", None)
    monkeypatch.setattr(vllm_runtime, "_rollout_platform", lambda: "npu")

    assert vllm_runtime._resolve_linear_method_cls() is base


def test_marked_layers_route_the_ascend_method_into_det_gemm():
    base = _base_method_cls()
    ascend = _ascend_method_cls(base)
    layer_cls = _layer_cls()
    attention_cls = _attention_cls(layer_cls, ascend)

    _patch_qwen3_strict_model(
        rms_norm_cls=_rms_norm_cls(),
        linear_method_cls=ascend,
        attention_cls=attention_cls,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
    )

    attention = attention_cls()
    value = torch.tensor([[1.0, 2.0]])

    # Marked projection runs the RL-Kernel deterministic GEMM.
    assert torch.equal(
        attention.qkv_proj.quant_method.apply(attention.qkv_proj, value),
        torch.tensor([[1.0, 2.0, 3.0]]),
    )
    # An unmarked layer keeps the engine's own Ascend implementation, proving
    # the wrapper delegates to the subclass rather than the upstream base.
    assert torch.equal(
        ascend().apply(layer_cls(ascend()), value),
        torch.full((1, 3), NATIVE_ASCEND_VALUE),
    )


def test_patching_only_the_base_class_is_detected_as_unbound():
    """The pre-fix behavior must now fail closed instead of running native."""

    base = _base_method_cls()
    ascend = _ascend_method_cls(base)
    layer_cls = _layer_cls()
    # Layers dispatch the Ascend subclass while the patch targets the base.
    attention_cls = _attention_cls(layer_cls, ascend)

    _patch_qwen3_strict_model(
        rms_norm_cls=_rms_norm_cls(),
        linear_method_cls=base,
        attention_cls=attention_cls,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
    )

    with pytest.raises(RuntimeError, match="did not bind the RL-Kernel"):
        attention_cls()


def test_layers_without_quant_method_are_not_rejected():
    """Only a live ``quant_method`` can be verified; absent means test double.

    Every real vLLM ``LinearBase`` sets ``quant_method``, so the check must
    not reject the in-repo harnesses that drive the patched ``apply``
    directly.
    """

    base = _base_method_cls()

    class BareLayer:
        def __init__(self):
            self.weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    class Attention:
        def __init__(self):
            self.qkv_proj = BareLayer()
            self.o_proj = BareLayer()

    _patch_qwen3_strict_model(
        rms_norm_cls=_rms_norm_cls(),
        linear_method_cls=base,
        attention_cls=Attention,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
    )

    attention = Attention()
    value = torch.tensor([[1.0, 2.0]])
    assert torch.equal(
        base().apply(attention.qkv_proj, value),
        torch.tensor([[1.0, 2.0, 3.0]]),
    )
