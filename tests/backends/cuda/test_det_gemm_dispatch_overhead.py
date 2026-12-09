# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the per-call dispatch path of the strict GEMM wrapper."""

import pytest
import torch

import rl_engine.backends.cuda.gemm.det_gemm as det_gemm


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setattr(det_gemm, "_REQUESTED_BACKEND_CACHE", {})
    monkeypatch.setattr(det_gemm, "_ROUTE_REPORTED", False)


def test_backend_follows_env_changes_after_caching(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    assert det_gemm.det_gemm_backend() == "sm90"
    assert det_gemm.det_gemm_backend() == "sm90"
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt")
    assert det_gemm.det_gemm_backend() == "cublaslt_nosplitk"
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", " CUBLASLT_NOSPLITK ")
    assert det_gemm.det_gemm_backend() == "cublaslt_nosplitk"
    assert det_gemm.det_gemm_backend_id() == "rlkernel.det_gemm.cublaslt_nosplitk.v1"


def test_invalid_backend_raises_every_time(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "split_k")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="RL_KERNEL_DET_GEMM_BACKEND must be"):
            det_gemm.det_gemm_backend()
    assert "split_k" not in det_gemm._REQUESTED_BACKEND_CACHE


def test_route_reported_once_then_skips_env_reads(monkeypatch, capsys):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("RL_KERNEL_ROUTE_REPORT", raising=False)
    det_gemm._report_strict_route_once()
    det_gemm._report_strict_route_once()
    lines = [line for line in capsys.readouterr().out.splitlines() if "module=gemm" in line]
    assert len(lines) == 1
    assert "actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false" in lines[0]

    def fail() -> bool:
        raise AssertionError("route report env read after the route was reported")

    monkeypatch.setattr(det_gemm, "route_report_enabled", fail)
    det_gemm._report_strict_route_once()


class _FakeExtension:
    def __init__(self):
        self.calls = []

    def det_gemm_cublaslt_cached_mm(self, mat1, mat2, out):
        self.calls.append((tuple(mat1.shape), tuple(mat2.shape)))
        result = torch.mm(mat1, mat2)
        if out is not None:
            out.copy_(result)
            return out
        return result


@pytest.mark.parametrize("value, expected", [("1", True), ("on", True), ("0", False), ("", False)])
def test_lt_cache_is_opt_in(monkeypatch, value, expected):
    monkeypatch.setattr(det_gemm, "_C", _FakeExtension())
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", value)
    assert det_gemm.det_gemm_lt_cache_enabled() is expected


def test_lt_cache_needs_the_compiled_op(monkeypatch):
    monkeypatch.setattr(det_gemm, "_C", object())
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", "1")
    assert det_gemm.det_gemm_lt_cache_enabled() is False


def test_cublaslt_mm_uses_cached_op_only_without_autograd(monkeypatch):
    fake = _FakeExtension()
    monkeypatch.setattr(det_gemm, "_C", fake)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", "1")
    a = torch.randn(3, 8)
    weight = torch.randn(5, 8)
    expected = torch.mm(a, weight.t())

    assert torch.equal(det_gemm._cublaslt_mm(a, weight.t()), expected)
    assert len(fake.calls) == 1
    out = torch.empty(3, 5)
    assert det_gemm._cublaslt_mm(a, weight.t(), out) is out
    assert len(fake.calls) == 2

    # A tensor that needs a gradient keeps torch.mm so autograd still sees the op.
    weight_grad = weight.clone().requires_grad_(True)
    result = det_gemm._cublaslt_mm(a, weight_grad.t())
    assert result.grad_fn is not None
    assert len(fake.calls) == 2
    with torch.no_grad():
        det_gemm._cublaslt_mm(a, weight_grad.t())
    assert len(fake.calls) == 3

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", "0")
    det_gemm._cublaslt_mm(a, weight.t())
    assert len(fake.calls) == 3


def test_forward_and_gradients_route_through_cached_op(monkeypatch):
    fake = _FakeExtension()
    monkeypatch.setattr(det_gemm, "_C", fake)
    monkeypatch.setattr(det_gemm, "_CUBLASLT_CONFIGURED", True)
    monkeypatch.setattr(det_gemm, "_ROUTE_REPORTED", True)
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", "1")
    x = torch.randn(4, 8)
    weight = torch.randn(6, 8)
    grad_out = torch.randn(4, 6)

    y = det_gemm.det_gemm_linear(x, weight)
    dx = det_gemm.det_gemm_linear_input_gradient(grad_out, weight)
    dw = det_gemm.det_gemm_linear_weight_gradient(x, grad_out)

    assert torch.equal(y, torch.mm(x, weight.t()))
    assert torch.equal(dx, torch.mm(grad_out, weight))
    assert torch.equal(dw, torch.mm(grad_out.t(), x))
    assert fake.calls == [((4, 8), (8, 6)), ((4, 6), (6, 8)), ((6, 4), (4, 8))]
