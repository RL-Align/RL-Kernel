# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical FP32 linear: optional bias, a caller's matmul for every product, provenance."""

import pytest
import torch

from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32


def _keys(rows, device):
    return torch.stack(
        (torch.zeros(rows, dtype=torch.int64, device=device), torch.arange(rows, device=device)),
        dim=1,
    )


@pytest.mark.parametrize("batch", [(8,), (2, 4)], ids=["rows", "batched"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_canonical_linear_bias_and_legacy_call(with_bias, batch):
    torch.manual_seed(420)
    x = torch.randn(*batch, 3, requires_grad=True)
    weight = torch.randn(5, 3, requires_grad=True)
    bias = torch.randn(5, requires_grad=True) if with_bias else None
    grad = torch.randn(*batch, 5)
    with canonical_backward_session() as session:
        y = canonical_linear_fp32(
            x, weight, _keys(8, "cpu"), parameter_id="weight", family="pytorch", bias=bias
        )
        y.backward(grad)
        session.validate_complete()
    torch.testing.assert_close(y, torch.nn.functional.linear(x, weight, bias))
    torch.testing.assert_close(x.grad, grad @ weight)
    torch.testing.assert_close(weight.grad, grad.reshape(8, 5).t() @ x.reshape(8, 3))
    if with_bias:
        torch.testing.assert_close(bias.grad, grad.reshape(8, 5).sum(0))


@pytest.mark.parametrize("shape", [(1,), (4,), (1, 5), ()])
def test_canonical_linear_rejects_a_bias_of_another_shape(shape):
    """A caller's matmul may read one bias value per output column, so none is broadcast."""

    def gemm(a, b, *, bias=None):
        raise AssertionError("the product must not start")

    with pytest.raises(ValueError, match="bias must have shape"):
        canonical_linear_fp32(
            torch.randn(8, 3),
            torch.randn(5, 3),
            None,
            parameter_id="weight",
            family="triton",
            bias=torch.randn(shape),
            matmul_op=gemm,
        )


def test_gemm_operands_are_checked_before_a_launch():
    from rl_engine.backends.shared.triton.gemm import det_gemm

    a, b = torch.ones(64, 128), torch.ones(32, 64)
    for gemm in (det_gemm._triton_gemm_fp32, det_gemm._triton_chunked_gemm_fp32):
        with pytest.raises(ValueError, match="K mismatch"):
            gemm(a, b)
        with pytest.raises(ValueError, match="2-D"):
            gemm(a[0], b)
        with pytest.raises(RuntimeError, match="one accelerator device"):
            gemm(a[:, :32], b)


@pytest.mark.parametrize("with_bias", [False, True])
def test_canonical_linear_custom_matmul_covers_all_vjps(with_bias, monkeypatch):
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

    torch.manual_seed(424)
    x = torch.randn(7, 3, requires_grad=True)
    weight = torch.randn(5, 3, requires_grad=True)
    bias = torch.randn(5, requires_grad=True) if with_bias else None
    grad = torch.randn(7, 5)
    calls, registrations = [], []
    original_register = CanonicalBackwardSession.register

    def register(self, parameter_id, keys, **kwargs):
        registrations.append(parameter_id)
        return original_register(self, parameter_id, keys, **kwargs)

    def gemm(a, b, *, bias=None):
        calls.append((a.shape, b.shape, a.stride(0), bias is not None))
        value = a @ b
        return value if bias is None else value + bias

    def two_argument_gemm(a, b):
        return gemm(a, b)

    matmul_op = gemm if with_bias else two_argument_gemm
    monkeypatch.setattr(CanonicalBackwardSession, "register", register)
    reset_backward_runtime()
    try:
        with canonical_backward_session() as session:
            y = canonical_linear_fp32(
                x,
                weight,
                _keys(7, "cpu"),
                parameter_id="weight",
                family="pytorch",
                bias=bias,
                matmul_op=matmul_op,
            )
            y.backward(grad)
            session.validate_complete()
        torch.testing.assert_close(y, torch.nn.functional.linear(x, weight, bias))
        torch.testing.assert_close(x.grad, grad @ weight.detach())
        torch.testing.assert_close(weight.grad, grad.t() @ x.detach())
        expected_shapes = [((7, 3), (3, 5)), ((7, 5), (5, 3)), ((5, 7), (7, 3))]
        if with_bias:
            torch.testing.assert_close(bias.grad, grad.sum(0))
            expected_shapes.append(((1, 7), (7, 5)))
        assert [(a, b) for a, b, _, _ in calls] == expected_shapes
        assert calls[0][3] == with_bias
        assert all(not call[3] for call in calls[1:])
        assert calls[2][2] == 1
        assert registrations == (["weight", "weight.bias"] if with_bias else ["weight"])
        provenance = snapshot_backward_runtime()["det_gemm"]
        assert provenance["kernel_id"] == f"{matmul_op.__module__}.{matmul_op.__qualname__}"
        assert provenance["family"] == "pytorch"
    finally:
        reset_backward_runtime()


def test_canonical_linear_default_triton_retains_existing_dispatch(monkeypatch):
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )
    from rl_engine.ops.gemm import canonical_linear

    calls = []

    def existing_gemm(a, b, *, output_dtype):
        assert output_dtype == torch.float32
        calls.append((a.shape, b.shape))
        return a @ b

    monkeypatch.setattr(canonical_linear, "_triton_gemm", existing_gemm)
    x = torch.randn(7, 3, requires_grad=True)
    weight = torch.randn(5, 3, requires_grad=True)
    grad = torch.randn(7, 5)
    reset_backward_runtime()
    try:
        with canonical_backward_session() as session:
            output = canonical_linear_fp32(
                x, weight, _keys(7, "cpu"), parameter_id="weight", family="triton"
            )
            output.backward(grad)
            session.validate_complete()
        torch.testing.assert_close(output, x @ weight.t())
        torch.testing.assert_close(x.grad, grad @ weight.detach())
        torch.testing.assert_close(weight.grad, grad.t() @ x.detach())
        assert calls == [((7, 3), (3, 5)), ((7, 5), (5, 3)), ((5, 7), (7, 3))]
        assert snapshot_backward_runtime()["det_gemm"]["kernel_id"] == (
            "rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm"
        )
    finally:
        reset_backward_runtime()
