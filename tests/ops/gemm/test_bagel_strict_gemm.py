# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cache boundaries for the strict GEMM setup shared by BAGEL operators."""

import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.backends.cuda.gemm import bagel_strict_gemm as gemm

pytestmark = pytest.mark.unit


@pytest.fixture
def device(monkeypatch):
    state = SimpleNamespace(pid=100, index=0)
    monkeypatch.setattr(gemm, "os", SimpleNamespace(getpid=lambda: state.pid, getenv=os.getenv))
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
    flags = SimpleNamespace(allow_bf16_reduced_precision_reduction_split_k=False)
    monkeypatch.setattr(torch.backends.cuda, "matmul", flags)
    gemm.configure_strict_backend("cublaslt_nosplitk")
    assert gemm.DetGemmOp.call_count == 4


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
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    resolver = Mock(wraps=gemm.det_gemm_backend)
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
        assert gemm.bagel_gemm_backend() == "sm90"
        monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
        assert gemm.bagel_gemm_backend() == "sm90"
        monkeypatch.setenv("RL_KERNEL_BAGEL_GEMM_BACKEND", "cublaslt")
        with pytest.raises(RuntimeError, match="conflicts"):
            gemm.bagel_gemm_backend()
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt")
        assert gemm.bagel_gemm_backend() == "cublaslt_nosplitk"
    finally:
        gemm._hopper_auto_backend.cache_clear()
