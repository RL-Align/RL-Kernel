# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict GEMM setup and Triton primitives shared by BAGEL operators."""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm

pytestmark = pytest.mark.unit


class _MatmulFlags:
    """Model PyTorch's tuple setter and boolean getters, without an FP16 Split-K getter."""

    def __init__(self):
        self.allow_bf16_reduced_precision_reduction_split_k = True
        self.writes = []

    def __setattr__(self, name, value):
        if name in {
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_reduced_precision_reduction",
        }:
            self.writes.append((name, value))
            value, split_k = value
            if name.startswith("allow_bf16"):
                self.allow_bf16_reduced_precision_reduction_split_k = split_k
        super().__setattr__(name, value)


@pytest.fixture
def device(monkeypatch):
    state = SimpleNamespace(pid=100, index=0)

    @contextmanager
    def use_device(target):
        previous = state.index
        state.index = target if isinstance(target, int) else target.index
        try:
            yield
        finally:
            state.index = previous

    monkeypatch.setattr(gemm, "os", SimpleNamespace(getpid=lambda: state.pid, getenv=os.getenv))
    monkeypatch.setattr(torch.cuda, "device", use_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state.index)
    monkeypatch.setattr(gemm, "_INITIALIZED", set())
    monkeypatch.setattr(gemm, "DetGemmOp", Mock())
    monkeypatch.setattr(
        gemm,
        "_C",
        SimpleNamespace(
            det_gemm_fwd=object,
            det_gemm_fwd_rhs_transposed=object,
            det_gemm_db_transposed=object,
        ),
    )
    return state


def test_setup_reused_only_for_same_process_device_and_backend(device, monkeypatch):
    gemm.configure_strict_backend("sm90")
    gemm.configure_strict_backend("sm90")
    gemm.DetGemmOp.assert_called_once()
    device.index = 1
    gemm.configure_strict_backend("sm90")
    device.index = 0
    gemm.configure_strict_backend("sm90")
    assert gemm.DetGemmOp.call_count == 2
    device.pid += 1
    gemm.configure_strict_backend("sm90")
    assert gemm.DetGemmOp.call_count == 3
    flags = _MatmulFlags()
    monkeypatch.setattr(torch.backends.cuda, "matmul", flags)
    gemm.configure_strict_backend("cublaslt_nosplitk")
    assert gemm.DetGemmOp.call_count == 4
    assert flags.allow_bf16_reduced_precision_reduction_split_k is False
    assert flags.writes == [
        ("allow_bf16_reduced_precision_reduction", (False, False)),
        ("allow_fp16_reduced_precision_reduction", (False, False)),
    ]
    gemm.configure_strict_backend("cublaslt_nosplitk")
    assert len(flags.writes) == 2
    flags.allow_bf16_reduced_precision_reduction_split_k = True
    gemm.configure_strict_backend("cublaslt_nosplitk")
    assert flags.allow_bf16_reduced_precision_reduction_split_k is False
    assert len(flags.writes) == 4


def test_setup_uses_target_device_and_restores_current_device(device):
    initialized = []
    gemm.DetGemmOp.side_effect = lambda: initialized.append(torch.cuda.current_device())
    for index in (1, 1, 0, 1):
        gemm.configure_strict_backend("sm90", device=torch.device("cuda", index))
        assert device.index == 0
    assert initialized == [1, 0]


def test_failed_setup_retried_and_new_symbol_checked_on_hit(device):
    required = ("reduce_rows_fp32_left_fold",)
    with pytest.raises(RuntimeError, match=required[0]):
        gemm.configure_strict_backend("sm90", required_symbols=required)
    gemm._C.reduce_rows_fp32_left_fold = object
    gemm.configure_strict_backend("sm90", required_symbols=required)
    assert gemm.DetGemmOp.call_count == 2
    with pytest.raises(RuntimeError, match="swiglu_packed_forward"):
        gemm.configure_strict_backend("sm90", required_symbols=("swiglu_packed_forward",))
    assert gemm.DetGemmOp.call_count == 2


def test_auto_resolution_tracks_device_workspace_and_pins(device, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "auto")
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "auto")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    resolver = Mock(return_value="cublaslt_nosplitk")
    monkeypatch.setattr(gemm, "det_gemm_backend", resolver)
    gemm._hopper_auto_backend.cache_clear()
    try:
        assert gemm.bagel_gemm_backend() == "cublaslt_nosplitk"
        assert gemm.bagel_gemm_backend(torch.device("cuda:0")) == "cublaslt_nosplitk"
        resolver.assert_called_once()
        device.index = 1
        assert gemm.bagel_gemm_backend() == "cublaslt_nosplitk"
        assert resolver.call_count == 2
        monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "0")
        resolver.return_value = "sm90"
        assert gemm.bagel_gemm_backend() == "sm90"
        monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
        assert gemm.bagel_gemm_backend() == "sm90"
        assert resolver.call_count == 4
        monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "cublaslt")
        with pytest.raises(RuntimeError, match="conflicts"):
            gemm.bagel_gemm_backend()
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt")
        assert gemm.bagel_gemm_backend() == "cublaslt_nosplitk"
    finally:
        gemm._hopper_auto_backend.cache_clear()


@pytest.mark.parametrize("pin", ["auto", "triton"])
def test_triton_capability_guard_and_non_hopper_selection(monkeypatch, pin):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "auto")
    monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", pin)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    with pytest.raises(RuntimeError, match="SM80"):
        gemm.bagel_gemm_backend()
    for major in (8, 10):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_, cc=major: (cc, 0))
        assert gemm.bagel_gemm_backend() == "triton"


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_triton_gemm_rejects_non_bf16_operands(dtype):
    good = torch.ones(2, 2, dtype=torch.bfloat16)
    for a, b in ((good.to(dtype), good), (good, good.to(dtype))):
        with pytest.raises(TypeError, match="BF16"):
            gemm._triton_bf16_mm(a, b)


@pytest.mark.cuda_only
@pytest.mark.skipif(
    not gemm._TRITON_AVAILABLE
    or not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="requires Triton on NVIDIA CUDA SM80+",
)
def test_triton_strided_gemm_and_ordered_reduction_with_tail_tiles():
    rng = torch.Generator(device="cuda").manual_seed(943)
    a = torch.randint(-4, 5, (35, 67), device="cuda", generator=rng).bfloat16().t()
    b = torch.randint(-4, 5, (69, 35), device="cuda", generator=rng).bfloat16().t()
    expected = (a.double() @ b.double()).bfloat16()
    torch.testing.assert_close(gemm._triton_bf16_mm(a, b), expected, atol=0, rtol=0)

    # The low-order term disappears only if the first two rows are added first.
    rows = torch.tensor([2**25, 1, -(2**25), 3], device="cuda", dtype=torch.bfloat16)
    x = rows.repeat(259, 1).t()
    x[-1] = torch.arange(259, device="cuda")
    actual = gemm._triton_reduce_rows_fp32_left_fold(x)
    torch.testing.assert_close(actual, x[-1].float(), atol=0, rtol=0)
