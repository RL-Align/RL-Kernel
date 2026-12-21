# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gemma 4 block and final RMSNorm on the shared ``rms_norm`` operators.

HF ``Gemma4RMSNorm`` multiplies the normalized row by the weight in fp32 and rounds once.
vLLM's ``native`` ``rms_norm`` rounds the normalized row first and multiplies in the weight
dtype, which changes about one bf16 element in four. The reference and both GPU kernels
are held to the ``Gemma4RMSNorm`` order at ``hidden = 5376``.
"""

import argparse

import pytest
import torch

from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.norm.rmsnorm import (
    _TRITON_AVAILABLE,
    rmsnorm_triton_backward_rows,
    rmsnorm_triton_forward_with_rstd,
)
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp
from rl_engine.validation.operators.op_checks import run_operator_suite
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case

_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_HIDDEN = 5376
_EPS = 1e-6

_KERNELS = {
    "cuda": lambda x, weight: _C.rmsnorm_forward(x, weight, _EPS),
    "triton": lambda x, weight: rmsnorm_triton_forward_with_rstd(x, weight, _EPS),
}


def _rand_weight(*, dtype, device="cpu"):
    generator = torch.Generator().manual_seed(415)
    weight = 1.0 + 0.2 * torch.randn(_HIDDEN, generator=generator)
    return weight.to(device=device, dtype=dtype)


def _exactly_summable_rows(rows, *, dtype, device="cpu"):
    """Multiples of 1/16 up to 3: every partial sum of squares is exact in fp32, so the
    order of the reduction cannot change the result."""
    generator = torch.Generator().manual_seed(417)
    x = torch.randint(-48, 49, (rows, _HIDDEN), generator=generator) / 16
    return x.to(device=device, dtype=dtype)


def _hf_forward(x, weight):
    """The ``Gemma4RMSNorm`` expression, kept literal."""
    x32 = x.float()
    normed = x32 * torch.pow(x32.pow(2).mean(-1, keepdim=True) + _EPS, -0.5)
    return (normed * weight.float()).type_as(x)


def _assert_bitwise_equal(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _vllm_native_forward(x, weight):
    """vLLM's ``native`` ``rms_norm``. Its ``vllm_c`` and batch-invariant kernels round
    once, as ``Gemma4RMSNorm`` does."""
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + _EPS)
    return (normed.to(weight.dtype) * weight).to(x.dtype)


# --------------------------------------------------------------------------- #
# PyTorch reference (CPU)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", _DTYPES)
def test_native_forward_matches_hf_bitwise(dtype):
    x = _exactly_summable_rows(32, dtype=dtype)
    weight = _rand_weight(dtype=dtype)
    out = NativeRMSNormOp().forward(x, weight, eps=_EPS)
    _assert_bitwise_equal(out, _hf_forward(x, weight))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_forward_differs_from_vllm_native_order(dtype):
    x = _exactly_summable_rows(32, dtype=dtype)
    weight = _rand_weight(dtype=dtype)
    out = NativeRMSNormOp().forward(x, weight, eps=_EPS)
    assert not torch.equal(out, _vllm_native_forward(x, weight))


# --------------------------------------------------------------------------- #
# CUDA and Triton kernels (CUDA / ROCm)
# --------------------------------------------------------------------------- #
@pytest.fixture(params=["cuda", "triton"])
def candidate(request):
    if not torch.cuda.is_available():
        pytest.skip("A CUDA or ROCm GPU is required")
    if request.param == "cuda" and not hasattr(_C, "rmsnorm_forward"):
        pytest.skip("CUDA RMSNorm extension is not built")
    if request.param == "triton" and not _TRITON_AVAILABLE:
        pytest.skip("Triton is not installed")
    return request.param


@pytest.mark.parametrize("dtype", _DTYPES)
def test_kernel_forward_matches_hf_arithmetic(candidate, dtype):
    x = _exactly_summable_rows(64, dtype=dtype, device="cuda")
    weight = _rand_weight(dtype=dtype, device="cuda")
    out, rstd = _KERNELS[candidate](x, weight)

    x32 = x.float()
    # A tensor divisor: PyTorch on CUDA turns a Python scalar into a reciprocal multiply.
    mean_square = x32.square().sum(-1) / torch.tensor(float(_HIDDEN), device="cuda")
    _assert_bitwise_equal(rstd, torch.rsqrt(mean_square + _EPS))
    _assert_bitwise_equal(out, (x32 * rstd.unsqueeze(-1) * weight.float()).to(dtype))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_kernel_candidate_in_existing_accuracy_harness(candidate, dtype):
    args = argparse.Namespace(
        op="rms_norm",
        candidate=candidate,
        arch_key=None,
        batch=2,
        seq=16,
        normalized_dim=_HIDDEN,
        eps=_EPS,
        seed=415,
        input_mode="random",
    )
    case = make_operator_case(args, dtype, torch.device("cuda"))
    assert case.inputs["x"].shape == (2, 16, _HIDDEN)
    report = run_operator_suite(
        "rms_norm", candidates=[make_candidate(args)], cases=[case], check_grad=True
    )
    assert report.passed


_BACKWARD_ENTRIES = {
    "cuda": (
        lambda dy, x, weight, rstd: _C.rmsnorm_backward_dx(dy, x, weight, rstd),
        lambda dy, x, weight, rstd: _C.rmsnorm_backward_dw(
            dy, x, rstd, torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        ),
    ),
    "triton": (rmsnorm_triton_backward_rows,),
}


def test_kernel_rejects_more_than_int32_elements(candidate):
    # The kernels compute row offsets in int32, so every forward and backward entry refuses.
    rows = torch.iinfo(torch.int32).max // _HIDDEN + 1
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < 1.5 * 2 * rows * _HIDDEN * 2:
        pytest.skip("needs ~13 GB of free GPU memory for two 4.3 GB bf16 inputs")
    x = torch.empty((rows, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    dy = torch.empty_like(x)
    weight = torch.ones(_HIDDEN, device="cuda", dtype=torch.bfloat16)
    rstd = torch.empty(rows, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="32-bit row offsets"):
        _KERNELS[candidate](x, weight)
    for backward in _BACKWARD_ENTRIES[candidate]:
        with pytest.raises(RuntimeError, match="32-bit row offsets"):
            backward(dy, x, weight, rstd)
