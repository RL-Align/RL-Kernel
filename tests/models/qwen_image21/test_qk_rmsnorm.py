# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 Q/K RMSNorm: two roundings, gradients and layout invariance."""

import pytest
import torch

import rl_engine.models.qwen_image21.qk_rmsnorm as qk_rmsnorm_module
from rl_engine.backends.shared.triton.norm.rmsnorm import _TRITON_AVAILABLE
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.qwen_image21.qk_rmsnorm import (
    BACKEND_ID,
    BACKWARD_KERNEL_ID,
    EPS,
    FORWARD_KERNEL_ID,
    HEAD_WIDTH,
    OPERATOR_NAME,
    qk_rmsnorm,
    qk_rmsnorm_readback,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.validation.common.batch_invariance import bits_equal

needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and _TRITON_AVAILABLE),
    reason="needs a CUDA GPU and Triton",
)


def assert_tier(actual, expected, judgment):
    tier = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    torch.testing.assert_close(actual.double(), expected.double(), atol=tier.atol, rtol=tier.rtol)


def reference(x, weight, eps=EPS):
    """FP64 with the same two rounding points as the model."""
    normed = x.double() * (x.double().square().mean(-1, keepdim=True) + eps).rsqrt()
    normed = normed.to(torch.bfloat16).double()
    return normed * weight.double()


def make_inputs(shape, *, seed=7):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=generator)
    weight = torch.rand(HEAD_WIDTH, generator=generator) + 0.5
    return x.bfloat16().cuda(), weight.bfloat16().cuda()


def run(x, weight, grad, *, eps=EPS):
    x = x.clone().requires_grad_()
    weight = weight.clone().requires_grad_()
    y = qk_rmsnorm(x, weight, eps=eps)
    y.backward(grad)
    return y.detach(), x.grad, weight.grad


@needs_gpu
@pytest.mark.parametrize("shape", [(2, 3, 4, HEAD_WIDTH), (5, HEAD_WIDTH)])
def test_output_and_gradients(shape):
    x, weight = make_inputs(shape)
    x *= torch.logspace(-3, 0, x.numel() // HEAD_WIDTH, device="cuda", dtype=x.dtype).view(
        *x.shape[:-1], 1
    )
    grad = torch.randn_like(x)
    actual = run(x, weight, grad)
    expected = reference(x, weight)
    assert actual[0].dtype == torch.bfloat16
    assert actual[1].dtype == torch.bfloat16
    assert actual[2].dtype == torch.bfloat16
    assert_tier(actual[0], expected, "forward_accuracy")
    assert (actual[0] != expected.bfloat16()).double().mean() <= 0.01

    # Autograd through the FP64 reference gives the same two-rounding gradients.
    xr = x.double().requires_grad_()
    wr = weight.double().requires_grad_()
    nr = xr * (xr.square().mean(-1, keepdim=True) + EPS).rsqrt()
    nr = nr.to(torch.bfloat16).double()
    yr = nr * wr
    yr.to(torch.bfloat16).double().backward(grad.double())
    assert_tier(actual[1], xr.grad.to(torch.bfloat16), "gradient_accuracy")
    assert_tier(actual[2], wr.grad.to(torch.bfloat16), "gradient_accuracy")


@needs_gpu
def test_batch_and_token_invariance():
    x, weight = make_inputs((2, 3, 4, HEAD_WIDTH))
    grad = torch.randn_like(x)
    output, dx, dw = run(x, weight, grad)
    for rows in (0, slice(0, 1), slice(1, 2)):
        part = run(x[rows], weight, grad[rows])
        assert bits_equal(part[0], output[rows])
        assert bits_equal(part[1], dx[rows])
    sample = run(x[:1], weight, grad[:1])
    flat = x[:1].reshape(12, HEAD_WIDTH)
    flat_out = run(flat, weight, grad[:1].reshape(12, HEAD_WIDTH))
    assert bits_equal(flat_out[0], sample[0].reshape(12, HEAD_WIDTH))
    assert bits_equal(flat_out[1], sample[1].reshape(12, HEAD_WIDTH))
    assert bits_equal(flat_out[2], sample[2])


@needs_gpu
def test_frozen_weight():
    x, weight = make_inputs((2, 4, HEAD_WIDTH))
    grad = torch.randn_like(x)
    dx = run(x, weight, grad)[1]
    x = x.clone().requires_grad_()
    qk_rmsnorm(x, weight).backward(grad)
    assert bits_equal(x.grad, dx)


@needs_gpu
def test_backward_runtime_uses_qk_rmsnorm_operator_name():
    reset_backward_runtime()
    x, weight = make_inputs((2, 3, 4, HEAD_WIDTH))
    x.requires_grad_()
    weight.requires_grad_()
    y = qk_rmsnorm(x, weight)
    y.backward(torch.randn_like(y))
    snapshot = snapshot_backward_runtime()
    assert OPERATOR_NAME in snapshot
    assert "rms_norm" not in snapshot
    assert snapshot[OPERATOR_NAME]["kernel_ids"] == [
        "rl_engine.backends.shared.triton.norm.rmsnorm._rmsnorm_bwd_dx_kernel",
        "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32",
    ]
    assert snapshot[OPERATOR_NAME]["kernel_id"] == BACKWARD_KERNEL_ID


@pytest.mark.parametrize(
    ("x", "weight", "exc"),
    [
        (
            torch.randn(2, 64, dtype=torch.bfloat16),
            torch.ones(64, dtype=torch.bfloat16),
            ValueError,
        ),
        (
            torch.randn(2, 128, dtype=torch.bfloat16),
            torch.ones(64, dtype=torch.bfloat16),
            ValueError,
        ),
        (
            torch.randn(2, 128, dtype=torch.float32),
            torch.ones(128, dtype=torch.bfloat16),
            TypeError,
        ),
        (
            torch.randn(2, 128, dtype=torch.bfloat16),
            torch.ones(128, dtype=torch.float32),
            TypeError,
        ),
    ],
)
def test_rejects_invalid_inputs(x, weight, exc):
    with pytest.raises(exc):
        qk_rmsnorm(x, weight)


def test_rejects_non_positive_epsilon():
    x = torch.randn(2, HEAD_WIDTH, dtype=torch.bfloat16)
    weight = torch.ones(HEAD_WIDTH, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="eps"):
        qk_rmsnorm(x, weight, eps=0.0)


def test_requires_cuda():
    x = torch.randn(2, HEAD_WIDTH, dtype=torch.bfloat16)
    weight = torch.ones(HEAD_WIDTH, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="CUDA"):
        qk_rmsnorm(x, weight)


def test_readback_metadata_provider():
    x = torch.randn(2, 3, 4, HEAD_WIDTH, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    info = qk_rmsnorm_readback(x, output=output)
    for key in (
        "operator",
        "kernel",
        "dtype",
        "shape",
        "architecture",
        "topology",
        "compiled",
        "prefix_cache",
        "fallback",
        "requested_backend",
        "actual_backend",
        "input_dtype",
        "output_dtype",
        "backward_kernel_id",
    ):
        assert key in info
    assert info["operator"] == OPERATOR_NAME
    assert info["kernel"] == FORWARD_KERNEL_ID
    kernel_parts = info["kernel"].split("+")
    assert len(kernel_parts) == 2
    assert kernel_parts[0].endswith("._rmsnorm_fwd_kernel")
    assert kernel_parts[1].endswith("._WeightProduct")
    assert info["backward_kernel_id"] == BACKWARD_KERNEL_ID
    assert info["dtype"] == "float32"
    assert info["input_dtype"] == "bfloat16"
    assert info["output_dtype"] == "bfloat16"
    assert info["shape"] == (HEAD_WIDTH,)
    assert info["output_shape"] == tuple(output.shape)
    assert info["architecture"] == "cpu"
    assert info["requested_architecture"] == "cuda"
    assert info["actual_architecture"] == "cpu"
    assert info["fallback"] is True
    assert info["actual_backend"] is None
    assert "CUDA" in info["fallback_reason"]
    assert info["topology"] == "per_head_two_bf16_roundings"
    mismatched = qk_rmsnorm_readback(x, requested_backend="cpu")
    assert mismatched["fallback"] is True
    assert mismatched["actual_backend"] is None
    assert mismatched["requested_architecture"] == "cpu"
    assert "not a CUDA/Triton backend" in mismatched["fallback_reason"]
    meta_info = qk_rmsnorm_readback(x.to("meta"))
    assert meta_info["actual_architecture"] == "meta"
    assert meta_info["architecture"] == "meta"
    assert meta_info["fallback"] is True
    assert meta_info["actual_backend"] is None
    assert "CUDA tensors, got meta" in meta_info["fallback_reason"]


@needs_gpu
def test_readback_metadata_requires_device_and_triton(monkeypatch):
    x, weight = make_inputs((2, 3, HEAD_WIDTH))
    output = qk_rmsnorm(x, weight)
    info = qk_rmsnorm_readback(x, output=output)
    assert info["architecture"] == "cuda"
    assert info["requested_architecture"] == "cuda"
    assert info["actual_architecture"] == "cuda"
    assert info["actual_backend"] == BACKEND_ID
    assert info["fallback"] is False
    assert info["fallback_reason"] is None
    mismatched = qk_rmsnorm_readback(x, output=output, requested_backend="cpu")
    assert mismatched["fallback"] is True
    assert mismatched["actual_backend"] is None
    assert "not a CUDA/Triton backend" in mismatched["fallback_reason"]
    monkeypatch.setattr(qk_rmsnorm_module, "_TRITON_AVAILABLE", False)
    unavailable = qk_rmsnorm_readback(x, output=output)
    assert unavailable["fallback"] is True
    assert unavailable["actual_backend"] is None
    assert unavailable["fallback_reason"] == "qk_rmsnorm requires Triton"
