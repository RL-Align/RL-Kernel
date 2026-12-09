# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the per-call dispatch path of the strict GEMM wrapper."""

import pytest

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
