# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared fixtures and comparisons for the mlp_up_gemm_gelu test suites."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager

import torch

from rl_engine.reference.gemm.mlp_up_gemm_gelu import (
    gelu_tanh_fp32,
    mlp_up_gemm_gelu_reference_forward,
    mlp_up_gemm_gelu_reference_pre,
)

BF16_ULP = 2.0**-8
BIT_EXACT_MAX_K = 128
DECLARED_MIN_IDENTICAL_FRACTION = 0.99
DECLARED_MAX_ULPS = 8.0
GATE_MIN_IDENTICAL_FRACTION = 0.99
GATE_MAX_ULPS = 2.0
GELU_MAX_ULPS = 2.0
FP32_MAX_ULPS = 64.0

MODEL_K = 3072
MODEL_N = 12288
REF_TOKENS = (4096, 6889, 6032)
ANCHOR_TOKENS = 256

IMG_MLP_UP_SHAPE = (REF_TOKENS[0], MODEL_K, MODEL_N)
TXT_MLP_UP_SHAPE = (ANCHOR_TOKENS, MODEL_K, MODEL_N)
SMALL = (64, MODEL_K, MODEL_N)
SHORT_K = (64, 96, MODEL_N)
GATE_SHAPE = (ANCHOR_TOKENS, MODEL_K, MODEL_N)
BACKWARD_GATE_SHAPE = (32, MODEL_K, MODEL_N)

BACKEND_ENV = "RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND"
TREE_CONTRACT = "mlp-up-gemm-gelu-tree"
MMA_CONTRACT = "mlp-up-gemm-gelu-mma"
TREE_REFERENCE_ROWS = 16
_REFERENCE_CACHE: dict = {}


def _inputs(shape, dtype=torch.bfloat16, seed=0):
    """Model-like CUDA operands with token-independent seeded slices."""

    rows, k_dim, n_dim = shape
    x = torch.randn(rows, k_dim, generator=torch.Generator().manual_seed(seed))
    weight = torch.randn(n_dim, k_dim, generator=torch.Generator().manual_seed(seed + 1))
    bias = torch.randn(n_dim, generator=torch.Generator().manual_seed(seed + 2))
    return (
        x.to(dtype).cuda(),
        (weight / (k_dim**0.5)).to(dtype).cuda(),
        (bias / (k_dim**0.5)).to(dtype).cuda(),
    )


def _saturating_inputs(shape, seed=0):
    """Operands whose pre-activation saturates the GELU tanh."""

    rows, k_dim, n_dim = shape
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, k_dim, generator=gen)
    weight = torch.randn(n_dim, k_dim, generator=gen) / (k_dim**0.5) * 16.0
    bias = torch.randn(n_dim, generator=gen) / (k_dim**0.5) * 16.0
    return (
        x.to(torch.bfloat16).cuda(),
        weight.to(torch.bfloat16).cuda(),
        bias.to(torch.bfloat16).cuda(),
    )


@contextmanager
def _reference_threads():
    """Run the fp32 CPU reference with a single intra-op thread."""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _run_reference(fn, *args, **kwargs):
    with _reference_threads():
        return fn(*args, **kwargs)


def _reference_forward(x, weight, bias):
    return _run_reference(
        mlp_up_gemm_gelu_reference_forward,
        x.float().cpu(),
        weight.float().cpu(),
        bias.float().cpu(),
    )


_reference = _reference_forward


def _reference_pre(x, weight, bias):
    return _run_reference(
        mlp_up_gemm_gelu_reference_pre,
        x.float().cpu(),
        weight.float().cpu(),
        bias.float().cpu(),
    )


def _reference_rows(shape, kind, rows):
    """Cached fp32 CPU reference for the bounded slice of ``shape``."""

    k_dim, n_dim = shape[1], shape[2]
    rows = min(rows, shape[0])
    key = (kind, k_dim, n_dim, rows)
    pre_key = ("pre", k_dim, n_dim, rows)
    if key not in _REFERENCE_CACHE:
        if pre_key not in _REFERENCE_CACHE:
            x, weight, bias = _inputs(shape)
            _REFERENCE_CACHE[pre_key] = (
                _run_reference(
                    mlp_up_gemm_gelu_reference_pre,
                    x[:rows].float().cpu(),
                    weight.float().cpu(),
                    bias.float().cpu(),
                ),
            )
        (pre,) = _REFERENCE_CACHE[pre_key]
        if kind == "forward":
            with _reference_threads():
                pre = gelu_tanh_fp32(pre)
        _REFERENCE_CACHE[key] = (pre,)
    return _REFERENCE_CACHE[key]


def _grad_of(shape, rows=None, seed=11):
    rows = shape[0] if rows is None else rows
    gen = torch.Generator().manual_seed(seed)
    return (
        (torch.randn(rows, shape[2], generator=gen) / (shape[2] ** 0.5)).to(torch.bfloat16).cuda()
    )


def _deviation(got, ref):
    ref_bf16 = ref.to(torch.bfloat16)
    got_f, ref_f = got.detach().float().cpu(), ref_bf16.float().cpu()
    identical = float((got_f == ref_f).float().mean())
    ulp = BF16_ULP * ref.float().abs().max().clamp_min(1e-12)
    worst = float((got_f - ref_f).abs().max() / ulp)
    return identical, worst


def _gate_deviation(got, ref):
    got_f, ref_f = got.detach().float().cpu(), ref.to(torch.bfloat16).float().cpu()
    identical = float((got_f == ref_f).float().mean())
    ulp = BF16_ULP * ref_f.abs().max().clamp_min(1e-12)
    worst = float((got_f - ref_f).abs().max() / ulp)
    return identical, worst


def _fp32_ulp_of_max_magnitude(t: torch.Tensor) -> float:
    return 2.0 ** (math.floor(math.log2(float(t.float().abs().max().clamp_min(1e-30)))) - 23)


def _ulp_of_max_magnitude(t: torch.Tensor) -> float:
    return 2.0 ** (math.floor(math.log2(float(t.float().abs().max()))) - 7)


def _pre_deviation(got: torch.Tensor, ref: torch.Tensor):
    got_c, ref_c = got.detach().float().cpu(), ref.detach().float().cpu()
    identical = float((got_c == ref_c).float().mean())
    worst = float((got_c.double() - ref_c.double()).abs().max() / _fp32_ulp_of_max_magnitude(ref_c))
    return identical, worst


def _byte_mismatches(got, want):
    a = got.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    b = want.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    assert a.shape == b.shape, f"shape mismatch: {got.shape} vs {want.shape}"
    return int((a != b).sum())


def _assert_identical_tolerance(got, ref, label):
    identical, worst = _deviation(got, ref)
    assert identical >= DECLARED_MIN_IDENTICAL_FRACTION, f"{label}: identical={identical}"
    assert worst <= DECLARED_MAX_ULPS, f"{label}: worst={worst:.4f} bf16-ulps"
    return identical, worst


def _assert_same_bytes(actual, expected, label):
    assert actual.shape == expected.shape, f"{label}: {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: {actual.dtype} vs {expected.dtype}"
    assert actual.is_contiguous() and expected.is_contiguous()
    assert torch.equal(
        actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)
    ), f"{label}: raw bytes differ"


def _grads(op, x, weight, bias, grad):
    x = x.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    bias = bias.detach().clone().requires_grad_(True)
    op(x, weight, bias=bias).backward(grad)
    return x.grad, weight.grad, bias.grad


@contextmanager
def pinned_backend(name):
    previous = os.environ.get(BACKEND_ENV)
    os.environ[BACKEND_ENV] = name
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(BACKEND_ENV, None)
        else:
            os.environ[BACKEND_ENV] = previous
