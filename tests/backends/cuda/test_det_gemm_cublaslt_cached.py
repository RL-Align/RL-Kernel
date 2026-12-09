# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU parity: the cached-algorithm cuBLASLt op gives torch.mm's bits under cuBLASLt."""

import pytest
import torch

from rl_engine.backends.extension import _C

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or _C is None or not hasattr(_C, "det_gemm_cublaslt_cached"),
    reason="needs CUDA and an extension built with det_gemm_cublaslt.cpp",
)


@pytest.fixture(autouse=True)
def _cublaslt_preference():
    previous = torch.backends.cuda.preferred_blas_library()
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    _C.det_gemm_cublaslt_cache_clear()
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
    torch.backends.cuda.preferred_blas_library(previous)


def _operands(m: int, n: int, k: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=gen).bfloat16().cuda()
    weight = torch.randn(n, k, generator=gen).bfloat16().cuda()
    return a, weight


@pytest.mark.parametrize(
    "m, n, k",
    [
        (1, 1536, 2048),
        (4, 1536, 2048),
        (37, 2048, 768),
        (256, 2048, 768),
        (2048, 1536, 2048),
        (3, 24, 40),
    ],
)
def test_bits_match_torch_mm(m, n, k):
    a, weight = _operands(m, n, k)
    expected = torch.mm(a, weight.t())
    for _ in range(2):  # first call builds the plan, second reuses it
        got = _C.det_gemm_cublaslt_cached(a, weight)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    plans, heuristics, hits = _C.det_gemm_cublaslt_cache_stats()
    assert plans == 1 and heuristics == 1 and hits == 1


def test_misaligned_operands_get_their_own_plan():
    big, weight = _operands(65, 1536, 2048)
    flat = big.flatten()
    # An offset of 1 element (2 bytes) changes the operand alignment class.
    a = flat[2048 + 1 : 2048 + 1 + 8 * 2048].view(8, 2048)
    assert a.data_ptr() % 4 == 2
    expected = torch.mm(a, weight.t())
    got = _C.det_gemm_cublaslt_cached(a, weight)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    aligned = _C.det_gemm_cublaslt_cached(big[:8], weight)
    assert torch.equal(aligned.view(torch.int16), torch.mm(big[:8], weight.t()).view(torch.int16))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 2


def test_out_argument_and_fallbacks():
    a, weight = _operands(16, 512, 256)
    out = torch.empty(16, 512, dtype=torch.bfloat16, device="cuda")
    assert _C.det_gemm_cublaslt_cached(a, weight, out).data_ptr() == out.data_ptr()
    assert torch.equal(out, torch.mm(a, weight.t()))
    # Fallbacks to at::mm: N == 1, K == 1, non-contiguous weight, FP32.
    for lhs, rhs in (
        (a, weight[:1]),
        (a[:, :1].contiguous(), weight[:, :1].contiguous()),
        (a, weight.t().contiguous().t()),
        (a.float(), weight.float()),
    ):
        assert torch.equal(_C.det_gemm_cublaslt_cached(lhs, rhs), torch.mm(lhs, rhs.t()))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 1


@pytest.mark.parametrize("allow_split_k", [True, False])
def test_reduction_settings_follow_torch(allow_split_k):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, allow_split_k)
    for m in (1, 5, 300):
        a, weight = _operands(m, 1024, 2048, seed=m)
        expected = torch.mm(a, weight.t())
        got = _C.det_gemm_cublaslt_cached(a, weight)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
