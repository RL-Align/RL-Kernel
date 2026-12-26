# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.backends.extension import sm100_build
from rl_engine.reference.logprob.softcap_linear_logp import (
    CANONICAL_VOCAB_TILE,
    SoftcapLinearLogpOp,
    merge_softcap_tile_partials,
    softcap_linear_logp,
    softcap_linear_logp_reference,
    softcap_linear_logp_tile_partials,
    softcap_transform,
)
from tests.helpers.strict_build import strict_major

MULT = 0.19611613513818404
CAP = 20.0
SMALL_ATOL = 1e-5
GRAD_ATOL = 1e-5
BF16_GRAD_ATOL = 1e-2
GRAD_RMS = 0.02


def _model_bf16_epilogue(x, cap=CAP, multiplier=MULT):
    # Pinned Transformers 856157a2: each separate result is stored in BF16.
    x = x.to(torch.bfloat16)
    x = x * multiplier
    x = x / cap
    x = torch.tanh(x)
    return x * cap


def test_bf16_softcap_preserves_model_rounding_and_gradient():
    x = torch.linspace(-800, 800, 257).bfloat16().requires_grad_()
    grad = torch.linspace(-1, 1, 257).bfloat16()
    actual = softcap_transform(x, CAP, MULT)
    expected = _model_bf16_epilogue(x)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
    actual_grad = torch.autograd.grad(actual, x, grad)[0]
    expected_grad = torch.autograd.grad(expected, x, grad)[0]
    assert torch.equal(actual_grad, expected_grad)


def test_bf16_projection_and_each_epilogue_boundary_are_observable():
    gen = torch.Generator().manual_seed(558)
    h = torch.randn(7, 32, generator=gen).bfloat16()
    w = torch.randn(37, 32, generator=gen).bfloat16()
    target = torch.tensor([0, 3, 7, 11, 19, 29, 36])
    projected = h.double() @ w.double().T
    z = _model_bf16_epilogue(projected).float()
    expected = torch.log_softmax(z, -1).gather(1, target[:, None]).squeeze(1)
    actual = softcap_linear_logp_reference(h, w, target, cap=CAP, multiplier=MULT)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    full_precision = CAP * torch.tanh(projected * MULT / CAP)
    wrong = torch.log_softmax(full_precision.float(), -1).gather(1, target[:, None]).squeeze(1)
    assert (expected - wrong).abs().max() > 1e-3


@pytest.mark.parametrize("omit", range(5))
def test_no_bf16_forward_store_can_be_removed(omit):
    gen = torch.Generator().manual_seed(558)
    projection = torch.randn(4096, generator=gen) * 20

    def staged(skip):
        value = projection
        operations = (
            lambda x: x,
            lambda x: x * MULT,
            lambda x: x / CAP,
            torch.tanh,
            lambda x: x * CAP,
        )
        for index, operation in enumerate(operations):
            value = operation(value)
            if index != skip:
                value = value.bfloat16().float()
        return value

    expected = staged(None)
    assert not torch.equal(staged(omit), expected)
    actual = softcap_transform(projection.bfloat16(), CAP, MULT).float()
    assert torch.equal(actual, expected)


def test_bf16_backward_uses_saved_rounded_tanh():
    h = torch.tensor([[20.0]], dtype=torch.bfloat16)
    w = torch.tensor([[14.0], [15.0], [16.0]], dtype=torch.bfloat16)
    target = torch.tensor([2])
    upstream = torch.ones(1)
    actual = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        h,
        w,
        target,
        None,
        upstream,
    )
    expected = _fp64_vjp(h, w, target, None, upstream)
    assert torch.equal(actual[1], expected[1].bfloat16())
    assert torch.equal(actual[2], expected[2].bfloat16())


def test_bf16_backward_inside_inference_mode():
    h, w, target, _ = _case(2, 8, 23, dtype=torch.bfloat16)
    h.requires_grad_(True)
    w.requires_grad_(True)
    first = softcap_linear_logp(h, w, target, cap=CAP, multiplier=MULT)
    expected = torch.autograd.grad(first, (h, w), torch.ones_like(first))
    second = softcap_linear_logp(h, w, target, cap=CAP, multiplier=MULT)
    with torch.inference_mode():
        actual = torch.autograd.grad(second, (h, w), torch.ones_like(second))
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def _case(n=17, d=33, v=97, seed=0, dtype=torch.float32, bias=False, scale_w=0.05):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n, d, generator=gen, dtype=torch.float32)
    weight = torch.randn(v, d, generator=gen, dtype=torch.float32) * scale_w
    target = torch.randint(0, v, (n,), generator=gen)
    b = torch.randn(v, generator=gen, dtype=torch.float32) * 0.05 if bias else None
    return hidden.to(dtype), weight.to(dtype), target, (None if b is None else b.to(dtype))


def _fp64_forward(hidden, weight, target, bias, cap=CAP, multiplier=MULT, bf16_semantics=False):
    x = hidden.double() @ weight.double().t()
    if bias is not None:
        x = x + bias.double()
    if bf16_semantics or hidden.dtype == torch.bfloat16:
        z = _model_bf16_epilogue(x, cap, multiplier).double()
    else:
        z = cap * torch.tanh((multiplier * x) / cap)
    target_col = target.long().reshape(-1, 1)
    selected = z.gather(1, target_col).squeeze(1)
    if z.size(1) == 1:
        return selected * 0
    others = z.scatter(1, target_col, float("-inf"))
    log_odds = torch.logsumexp(others, dim=-1) - selected
    return -torch.logaddexp(torch.zeros_like(log_odds), log_odds)


def _fp64_vjp(hidden, weight, target, bias, grad, cap=CAP, multiplier=MULT):
    h = hidden.detach().double().requires_grad_(True)
    w = weight.detach().double().requires_grad_(True)
    b = bias.detach().double().requires_grad_(True) if bias is not None else None
    out = _fp64_forward(
        h, w, target, b, cap, multiplier, bf16_semantics=hidden.dtype == torch.bfloat16
    )
    out.backward(grad.double())
    return out.detach(), h.grad.detach(), w.grad.detach(), (None if b is None else b.grad.detach())


def _max_abs(a, b):
    return (a.detach().double() - b.detach().double()).abs().max().item()


def _normalized_rms(a, b):
    delta = a.detach().double() - b.detach().double()
    return (
        delta.square().mean().sqrt() / b.detach().double().square().mean().sqrt().clamp_min(1e-12)
    ).item()


def _vjp(op, hidden, weight, target, bias, grad):
    h = hidden.detach().clone().requires_grad_(True)
    w = weight.detach().clone().requires_grad_(True)
    b = bias.detach().clone().requires_grad_(True) if bias is not None else None
    out = op(h, w, target, b)
    torch.autograd.backward(out, grad)
    return out.detach(), h.grad.detach(), w.grad.detach(), (None if b is None else b.grad.detach())


@pytest.mark.parametrize(
    "n,d,v,seed",
    [
        (1, 33, 97, 101),
        (17, 33, 97, 102),
        (33, 64, 129, 103),
        (2, 33, 33768, 104),
    ],
)
def test_reference_matches_independent_fp64(n, d, v, seed):
    hidden, weight, target, bias = _case(n, d, v, seed)
    got = softcap_linear_logp_reference(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
    want = _fp64_forward(hidden, weight, target, bias)
    assert _max_abs(got, want) <= SMALL_ATOL


@pytest.mark.parametrize("tiled", [False, True], ids=["full-logits", "tile-merge"])
def test_high_probability_reference_keeps_small_gradients(tiled):
    hidden = torch.tensor([[1.0]], dtype=torch.bfloat16, requires_grad=True)
    weight = torch.tensor([[92.0], [-41.0]], dtype=torch.bfloat16, requires_grad=True)
    target = torch.tensor([0])
    expected, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, None, torch.ones(1))
    if tiled:
        partials = softcap_linear_logp_tile_partials(
            hidden, weight, target, cap=CAP, multiplier=MULT
        )
        actual, _ = merge_softcap_tile_partials(*partials)
    else:
        actual = softcap_linear_logp_reference(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert expected.item() < 0
    torch.testing.assert_close(actual.double(), expected, atol=0, rtol=2e-6)
    dh, dw = torch.autograd.grad(actual.sum(), (hidden, weight))
    assert _normalized_rms(dh, rdh) <= GRAD_RMS
    assert _normalized_rms(dw, rdw) <= GRAD_RMS


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_fp64_dtype_path(dtype):
    hidden, weight, target, bias = _case(9, 17, 53, 105, dtype=dtype, bias=True)
    got = softcap_linear_logp_reference(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
    want = _fp64_forward(hidden, weight, target, bias)
    atol = 1e-12 if dtype == torch.float64 else SMALL_ATOL
    assert _max_abs(got, want) <= atol


@pytest.mark.parametrize("cap", [1e-50, 1e40, 30.0, 1e15, math.nextafter(CAP, math.inf)])
def test_rejects_non_muse_softcap(cap):
    hidden, weight, target, _ = _case(2, 8, 23)
    for op in (softcap_linear_logp, softcap_linear_logp_reference):
        with pytest.raises(ValueError, match="Muse.*softcap.*20"):
            op(hidden, weight, target, cap=cap, multiplier=MULT)


def test_rejects_boolean_targets():
    hidden, weight, _, _ = _case(2, 8, 23)
    with pytest.raises(TypeError, match="integer"):
        softcap_linear_logp(hidden, weight, torch.tensor([False, True]), cap=CAP, multiplier=MULT)


@pytest.mark.parametrize("parameter", ["cap", "multiplier"])
def test_scalar_parameters_are_not_differentiable(parameter):
    hidden, weight, target, _ = _case(2, 8, 23)
    kwargs = {"cap": CAP, "multiplier": MULT}
    kwargs[parameter] = torch.tensor(kwargs[parameter], requires_grad=True)
    with pytest.raises(ValueError, match="gradient|differentiable"):
        softcap_linear_logp(hidden, weight, target, **kwargs)


def test_first_order_autograd_only():
    hidden, weight, target, _ = _case(2, 8, 23)
    hidden.requires_grad_(True)
    out = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    grad = torch.autograd.grad(out.sum(), hidden, create_graph=True)[0]
    with pytest.raises(RuntimeError):
        torch.autograd.grad(grad.sum(), hidden)


@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_reference_does_not_change_global_precision(monkeypatch, precision):
    from rl_engine.reference.logprob.softcap_linear_logp import _fixed_matmul

    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: precision)
    monkeypatch.setattr(
        torch, "set_float32_matmul_precision", lambda _: pytest.fail("global write")
    )
    cuda = torch.device("cuda")
    if precision != "highest":
        with pytest.raises(RuntimeError, match="highest"), _fixed_matmul(cuda, torch.float32):
            pytest.fail("reduced precision was accepted")
    else:
        with _fixed_matmul(cuda, torch.float32):
            pass
    for device, dtype in [(cuda, torch.float64), (torch.device("cpu"), torch.float32)]:
        with _fixed_matmul(device, dtype):
            pass


def test_meta_softcap_and_unregistered_autocast(monkeypatch):
    from rl_engine.reference.logprob.softcap_linear_logp import _disable_autocast, _fixed_matmul

    meta = torch.empty(2, 3, device="meta")
    with _fixed_matmul(meta.device, meta.dtype):
        result = softcap_transform(meta, CAP, MULT)
    assert result.device == meta.device and result.shape == meta.shape

    def unavailable(device_type):
        assert device_type == "musa"
        raise RuntimeError("unregistered device")

    monkeypatch.setattr(torch.amp, "is_autocast_available", unavailable)
    with _disable_autocast("musa"):
        pass


@pytest.mark.parametrize("name", ["cap", "multiplier"])
@pytest.mark.parametrize(
    "value", [True, torch.tensor(True), "20", b"20", torch.tensor(20 + 0j), torch.tensor(1 + 2j)]
)
def test_rejects_non_real_scalar_inputs(name, value):
    h, w, t, _ = _case(2, 8, 23)
    kwargs = {"cap": CAP, "multiplier": MULT, name: value}
    with pytest.raises(TypeError, match="real numeric scalar"):
        softcap_linear_logp(h, w, t, **kwargs)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_rejects_float8_inputs(dtype):
    h, w, t, b = _case(2, 8, 23, bias=True)
    for x, weight, bias in (
        (h.to(dtype), w.to(dtype), b),
        (h, w.to(dtype), b),
        (h, w, b.to(dtype)),
    ):
        with pytest.raises(TypeError, match="unsupported"):
            softcap_linear_logp(x, weight, t, bias, cap=CAP, multiplier=MULT)


def test_bf16_bias_gradient_matches_reference():
    h, w, t, b = _case(3, 8, 13, bias=True, dtype=torch.bfloat16)
    b = b.to(torch.bfloat16).requires_grad_()
    actual = softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT)
    expected = softcap_linear_logp_reference(h, w, t, b, cap=CAP, multiplier=MULT)
    torch.testing.assert_close(actual, expected)
    (got,) = torch.autograd.grad(actual.sum(), b)
    (want,) = torch.autograd.grad(expected.sum(), b)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_saturated_tanh_gradient_and_output_dtype(dtype):
    h = torch.tensor([[1.0]], dtype=dtype, requires_grad=True)
    w = torch.tensor([[867.0], [0.0]], dtype=dtype, requires_grad=True)
    ids = torch.tensor([1])
    expected = softcap_linear_logp_reference(h, w, ids, cap=CAP, multiplier=MULT)
    actual = SoftcapLinearLogpOp()(h, w, ids, cap=CAP, multiplier=MULT)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float())
    for got, want in zip(
        torch.autograd.grad(actual.sum(), (h, w)),
        torch.autograd.grad(expected.sum(), (h, w)),
        strict=True,
    ):
        torch.testing.assert_close(
            got,
            want,
            atol=0 if dtype == torch.float32 else 1e-13,
            rtol=1e-6 if dtype == torch.float32 else 1e-12,
        )


def test_fp64_gradient_keeps_internal_normalization_precision():
    h, w, t, b = _case(4, 8, 11, dtype=torch.float64, bias=True)
    for x in (h, w, b):
        x.requires_grad_()
    outputs = [
        op(h, w, t, b, cap=CAP, multiplier=MULT)
        for op in (softcap_linear_logp, softcap_linear_logp_reference)
    ]
    assert outputs[0].dtype == torch.float32
    grads = [torch.autograd.grad(out.sum(), (h, w, b)) for out in outputs]
    for got, want in zip(*grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize(
    "needs_grad",
    [(True, False, False), (False, True, False), (False, False, True), (True, True, True)],
)
def test_optional_gradients_and_noncontiguous_inputs(needs_grad):
    h, w, t, b = _case(6, 16, 23, bias=True)
    inputs = [h[:, ::2], w[:, ::2], b]
    inputs = [
        x.detach().requires_grad_(needed) for x, needed in zip(inputs, needs_grad, strict=True)
    ]
    h, w, b = inputs
    out = softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT)
    reference = softcap_linear_logp_reference(h, w, t, b, cap=CAP, multiplier=MULT)
    wanted = [x for x in inputs if x.requires_grad]
    actual_grads = torch.autograd.grad(out.sum(), wanted)
    expected_grads = torch.autograd.grad(reference.sum(), wanted)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_model_facing_registry_name():
    from rl_engine.runtime.registry import KernelRegistry

    registry = KernelRegistry()
    op = registry.get_op("lm_head_softcap_logprob", device="cpu")
    assert isinstance(op, SoftcapLinearLogpOp)
    hidden, weight, target, _ = _case(2, 8, 23)
    got = op(hidden, weight, target, cap=CAP, multiplier=MULT)
    want = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert torch.equal(got, want)


def test_registry_falls_back_when_cuda_extension_lacks_triton(monkeypatch):
    import sys

    from rl_engine.backends.cuda.logprob import softcap_linear_logp as cuda_backend
    from rl_engine.runtime.registry import KernelRegistry, OpBackend

    registry = KernelRegistry()
    # Model an SM90 extension on a system where the shared backward cannot load.
    monkeypatch.setattr(cuda_backend, "_cuda_available", lambda: True)
    monkeypatch.setitem(sys.modules, "triton", None)
    triton = OpBackend.TRITON_SOFTCAP_LINEAR_LOGP
    monkeypatch.setitem(sys.modules, triton.value.rsplit(".", 1)[0], None)
    cuda = OpBackend.CUDA_FUSED_SOFTCAP_LINEAR_LOGP_SM90
    monkeypatch.setitem(
        registry._priority_map["cuda"],
        "lm_head_softcap_logprob",
        [cuda, triton, OpBackend.PYTORCH_SOFTCAP_LINEAR_LOGP],
    )
    with pytest.raises(RuntimeError, match="Triton.*backward"):
        cuda_backend.CudaSoftcapLinearLogpOp()

    op = registry.get_op("lm_head_softcap_logprob", device="cuda")
    assert isinstance(op, SoftcapLinearLogpOp)


def test_multidim_leading_shape():
    hidden, weight, target, _ = _case(12, 8, 23, 112)
    hidden3 = hidden.reshape(3, 4, -1)
    target3 = target.reshape(3, 4)
    got = softcap_linear_logp(hidden3, weight, target3, cap=CAP, multiplier=MULT)
    want = softcap_linear_logp_reference(hidden3, weight, target3, cap=CAP, multiplier=MULT)
    assert got.shape == (3, 4)
    assert _max_abs(got, want) <= SMALL_ATOL


def test_tile_partials_and_merge_match_reference():
    hidden, weight, target, bias = _case(11, 33, 1025, 106, bias=True)
    part_max, part_sum, part_zt = softcap_linear_logp_tile_partials(
        hidden, weight, target, bias, cap=CAP, multiplier=MULT
    )
    assert part_max.shape == ((1025 + CANONICAL_VOCAB_TILE - 1) // CANONICAL_VOCAB_TILE, 11)
    got, lse = merge_softcap_tile_partials(part_max, part_sum, part_zt)
    want = softcap_linear_logp_reference(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
    assert _max_abs(got, want) <= SMALL_ATOL
    assert torch.isfinite(lse).all()


def test_chunked_forward_and_gradient_match_fp64():
    hidden, weight, target, bias = _case(17, 33, 97, 107, bias=True)
    grad = torch.linspace(-1.0, 1.0, hidden.size(0))
    out, dh, dw, db = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        grad,
    )
    ref, rdh, rdw, rdb = _fp64_vjp(hidden, weight, target, bias, grad)
    assert _max_abs(out, ref) <= SMALL_ATOL
    assert _max_abs(dh, rdh) <= GRAD_ATOL
    assert _max_abs(dw, rdw) <= GRAD_ATOL
    assert _max_abs(db, rdb) <= GRAD_ATOL


def test_chunked_path_crosses_vocab_and_row_tiles():
    hidden, weight, target, bias = _case(2, 33, 33768, 108)
    grad = torch.linspace(-1.0, 1.0, hidden.size(0))
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        grad,
    )
    ref, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, bias, grad)
    assert _max_abs(out, ref) <= SMALL_ATOL
    assert _max_abs(dh, rdh) <= GRAD_ATOL
    assert _max_abs(dw, rdw) <= GRAD_ATOL

    hidden, weight, target, bias = _case(257, 8, 17, 109)
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        torch.ones(257),
    )
    ref, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, bias, torch.ones(257))
    assert _max_abs(out, ref) <= SMALL_ATOL
    assert _max_abs(dh, rdh) <= GRAD_ATOL
    assert _max_abs(dw, rdw) <= GRAD_ATOL


def test_batch_and_position_invariance():
    hidden, weight, target, bias = _case(22, 33, 129, 110)
    n_main, row = 17, 5
    hidden_main, target_main = hidden[:n_main], target[:n_main]
    grad_full = torch.zeros(n_main)
    grad_full[row] = 1.0
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden_main,
        weight,
        target_main,
        bias,
        grad_full,
    )
    out_alone, dh_alone, dw_alone, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden_main[row : row + 1],
        weight,
        target_main[row : row + 1],
        bias,
        torch.ones(1),
    )
    assert torch.equal(out[row], out_alone[0])
    assert torch.equal(dh[row], dh_alone[0])
    assert torch.equal(dw, dw_alone)
    assert torch.equal(out[row].view(torch.int32), out_alone[0].view(torch.int32))

    perm = torch.cat([torch.arange(row), torch.arange(row + 1, n_main), torch.tensor([row])])
    grad_moved = torch.zeros(n_main)
    grad_moved[-1] = 1.0
    out_moved, dh_moved, dw_moved, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden_main[perm],
        weight,
        target_main[perm],
        bias,
        grad_moved,
    )
    assert torch.equal(out[row], out_moved[-1])
    assert torch.equal(dh[row], dh_moved[-1])
    assert torch.equal(dw, dw_moved)

    out_big, dh_big, dw_big, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        torch.cat([grad_full, torch.zeros(hidden.size(0) - n_main)]),
    )
    assert torch.equal(out[row], out_big[row])
    assert torch.equal(dh[row], dh_big[row])
    assert torch.equal(dw, dw_big)


def test_repeated_execution_is_bitwise_stable():
    hidden, weight, target, bias = _case(8, 17, 53, 113, bias=True)
    grad = torch.linspace(-1.0, 1.0, 8)
    first = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        grad,
    )
    second = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        grad,
    )
    for lhs, rhs in zip(first, second, strict=True):
        if lhs is not None:
            assert torch.equal(lhs, rhs)
            assert torch.equal(lhs.view(torch.int32), rhs.view(torch.int32))


def test_bf16_small_case():
    hidden, weight, target, bias = _case(17, 33, 97, 111, dtype=torch.bfloat16)
    grad = torch.linspace(-1.0, 1.0, hidden.size(0))
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        grad,
    )
    ref, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, bias, grad)
    assert out.dtype == torch.float32
    assert dh.dtype == torch.bfloat16 and dw.dtype == torch.bfloat16
    assert _max_abs(out, ref) <= SMALL_ATOL
    assert _normalized_rms(dh, rdh) <= GRAD_RMS
    assert _normalized_rms(dw, rdw) <= GRAD_RMS
    assert _max_abs(dh, rdh) <= BF16_GRAD_ATOL
    assert _max_abs(dw, rdw) <= BF16_GRAD_ATOL


def test_wrong_formula_is_rejected():
    hidden, weight, target, _ = _case(17, 33, 97, 201, scale_w=0.5)
    hidden = hidden * 3.0
    out = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    x = hidden.double() @ weight.double().t()
    correct = CAP * torch.tanh((MULT * x) / CAP)
    wrong = MULT * (CAP * torch.tanh(x / CAP))
    rows = torch.arange(target.numel())
    wrong_logp = wrong[rows, target] - torch.logsumexp(wrong, dim=-1)
    correct_logp = correct[rows, target] - torch.logsumexp(correct, dim=-1)
    assert _max_abs(correct_logp, wrong_logp) > 1e-2
    assert _max_abs(out, wrong_logp) > 1e-2
    assert _max_abs(out, correct_logp) <= 1e-2


def test_wrong_backward_chain_factor_is_rejected():
    hidden, weight, target, _ = _case(17, 33, 97, 202, scale_w=0.5)
    hidden = hidden * 3.0
    grad = torch.ones(17)
    out, dh, _, _ = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        None,
        grad,
    )
    lse = torch.logsumexp(
        CAP * torch.tanh((MULT * (hidden.double() @ weight.double().t())) / CAP), dim=-1
    )
    z = CAP * torch.tanh((MULT * (hidden.double() @ weight.double().t())) / CAP)
    dz = -torch.exp(z - lse.unsqueeze(1))
    dz[torch.arange(17), target] += 1.0
    dz = dz * grad.double().unsqueeze(1)
    wrong_dx = dz * MULT
    wrong_dh = wrong_dx @ weight.double()
    assert _max_abs(dh, wrong_dh) > 1e-2
    assert _max_abs(out, _fp64_forward(hidden, weight, target, None)) <= SMALL_ATOL


def test_validation_fail_closed():
    hidden, weight, target, bias = _case(4, 8, 97, 301, bias=True)
    with pytest.raises(ValueError, match="target_ids out of range"):
        softcap_linear_logp(hidden, weight, torch.full((4,), -100), cap=CAP, multiplier=MULT)
    with pytest.raises(ValueError, match="target_ids out of range"):
        softcap_linear_logp(hidden, weight, torch.full((4,), 97), cap=CAP, multiplier=MULT)
    for bad_cap in (0.0, -20.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="Muse.*softcap.*20"):
            softcap_linear_logp(hidden, weight, target, cap=bad_cap, multiplier=MULT)
    with pytest.raises(ValueError, match="hidden dtype"):
        softcap_linear_logp(hidden.double(), weight, target, cap=CAP, multiplier=MULT)
    with pytest.raises(ValueError, match="hidden dim"):
        softcap_linear_logp(hidden, weight[:, :4], target, cap=CAP, multiplier=MULT)
    with pytest.raises(ValueError, match="bias"):
        softcap_linear_logp(hidden, weight, target, bias[:3], cap=CAP, multiplier=MULT)
    softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)


def test_registry_cpu_entry():
    from rl_engine.runtime.registry import kernel_registry

    op = kernel_registry.get_op("softcap_linear_logp", device="cpu")
    assert isinstance(op, SoftcapLinearLogpOp)
    hidden, weight, target, _ = _case(5, 8, 23, 302)
    got = op(hidden, weight, target, cap=CAP, multiplier=MULT)
    want = softcap_linear_logp_reference(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert _max_abs(got, want) <= SMALL_ATOL


def test_engineering_forward_batch_invariance_bf16_seed24():
    gen = torch.Generator().manual_seed(24)
    hidden = torch.randn(33, 33, generator=gen).bfloat16()
    weight = (torch.randn(129, 33, generator=gen) * 0.5).bfloat16()
    target = torch.randint(129, (33,), generator=gen)
    full = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    alone = softcap_linear_logp(hidden[:1], weight, target[:1], cap=CAP, multiplier=MULT)
    assert torch.equal(full[0], alone[0])
    assert torch.equal(full[0].view(torch.int32), alone[0].view(torch.int32))

    grad = torch.zeros(33)
    grad[0] = 1.0
    whole = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        None,
        grad,
    )
    single = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden[:1],
        weight,
        target[:1],
        None,
        torch.ones(1),
    )
    perm = torch.cat([torch.arange(1, 33), torch.tensor([0])])
    moved_grad = torch.zeros(33)
    moved_grad[-1] = 1.0
    moved = _vjp(
        lambda h, w, t, b: softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden[perm],
        weight,
        target[perm],
        None,
        moved_grad,
    )
    assert torch.equal(whole[0][0], single[0][0])
    assert torch.equal(whole[1][0], single[1][0])
    assert torch.equal(whole[2], single[2])
    assert torch.equal(whole[0][0], moved[0][-1])
    assert torch.equal(whole[1][0], moved[1][-1])
    assert torch.equal(whole[2], moved[2])


def test_ambient_autocast_does_not_change_fixed_path():
    gen = torch.Generator().manual_seed(2)
    hidden = torch.randn(17, 33, generator=gen)
    weight = torch.randn(97, 33, generator=gen)
    target = torch.randint(97, (17,), generator=gen)
    plain = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp = softcap_linear_logp(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert torch.equal(plain, amp)
    plain_ref = softcap_linear_logp_reference(hidden, weight, target, cap=CAP, multiplier=MULT)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp_ref = softcap_linear_logp_reference(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert torch.equal(plain_ref, amp_ref)
    plain_parts = softcap_linear_logp_tile_partials(
        hidden, weight, target, cap=CAP, multiplier=MULT
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        amp_parts = softcap_linear_logp_tile_partials(
            hidden, weight, target, cap=CAP, multiplier=MULT
        )
    assert all(torch.equal(a, b) for a, b in zip(plain_parts, amp_parts, strict=True))

    def grads(use_autocast):
        h = hidden.clone().requires_grad_(True)
        w = weight.clone().requires_grad_(True)
        context = (
            torch.autocast("cpu", dtype=torch.bfloat16)
            if use_autocast
            else torch.autocast("cpu", enabled=False)
        )
        with context:
            out = softcap_linear_logp(h, w, target, cap=CAP, multiplier=MULT).sum()
        out.backward()
        return h.grad.detach(), w.grad.detach()

    plain_dh, plain_dw = grads(False)
    amp_dh, amp_dw = grads(True)
    assert torch.equal(plain_dh, amp_dh)
    assert torch.equal(plain_dw, amp_dw)


def test_empty_batch_backward_is_zero():
    previous_det = torch.are_deterministic_algorithms_enabled()
    previous_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        hidden = torch.empty(0, 8, requires_grad=True)
        weight = torch.randn(97, 8, requires_grad=True)
        bias = torch.randn(97, requires_grad=True)
        target = torch.empty(0, dtype=torch.long)
        out = softcap_linear_logp(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
        out.sum().backward()
        assert torch.equal(weight.grad, torch.zeros_like(weight))
        assert torch.equal(bias.grad, torch.zeros_like(bias))
        assert weight.grad.shape == weight.shape
        assert bias.grad.shape == bias.shape
    finally:
        torch.use_deterministic_algorithms(previous_det)
        torch.utils.deterministic.fill_uninitialized_memory = previous_fill


class _RejectFullFP32Weight(TorchDispatchMode):
    def __init__(self, weight):
        super().__init__()
        self.weight_shape = weight.shape

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if isinstance(result, torch.Tensor) and result.shape == self.weight_shape:
            assert result.dtype != torch.float32, f"{func} created a full FP32 weight tensor"
        return result


@pytest.mark.parametrize("op", [softcap_linear_logp, softcap_linear_logp_reference])
@pytest.mark.parametrize("train_weight", [False, True])
def test_empty_bf16_batch_avoids_full_fp32_weight(op, train_weight):
    hidden = torch.empty(2, 0, 64, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(129, 64, dtype=torch.bfloat16, requires_grad=train_weight)
    bias = torch.randn(129, dtype=torch.bfloat16, requires_grad=True)
    target = torch.empty(2, 0, dtype=torch.long)

    with _RejectFullFP32Weight(weight):
        out = op(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
        out.sum().backward()
    assert out.shape == target.shape and out.dtype == torch.float32
    assert hidden.grad.shape == hidden.shape and hidden.grad.dtype == hidden.dtype
    assert torch.equal(bias.grad, torch.zeros_like(bias))
    if train_weight:
        assert torch.equal(weight.grad, torch.zeros_like(weight))
    else:
        assert weight.grad is None


def test_cuda_fast_math_guard(monkeypatch):
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import _reject_fast_math

    _reject_fast_math()
    monkeypatch.setenv("KERNEL_ALIGN_USE_FAST_MATH", "1")
    with pytest.raises(RuntimeError, match="FAST_MATH|fast-math"):
        _reject_fast_math()


def test_triton_source_uses_libdevice_math():
    repo = Path(__file__).resolve().parents[3]
    source = (repo / "rl_engine/backends/shared/triton/logprob/softcap_linear_logp.py").read_text()
    assert "tl.math.tanh" not in source
    assert "libdevice" in source
    assert "tl.exp(" not in source
    assert "tl.log(" not in source


requires_triton_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="Triton/CUDA softcap parity requires a CUDA device",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_triton_cuda)])
def test_partials_and_autograd_reject_out_of_range_targets(device):
    hidden, weight, _, _ = _case(2, 32, 23, dtype=torch.bfloat16)
    hidden, weight = hidden.to(device), weight.to(device)
    if device == "cuda":
        from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
            TritonSoftcapLinearLogpOp,
            triton_softcap_linear_logp_partials,
        )

        entries = (TritonSoftcapLinearLogpOp(), triton_softcap_linear_logp_partials)
    else:
        entries = (SoftcapLinearLogpOp(), softcap_linear_logp_tile_partials)
    for dtype, invalid_id in ((torch.int32, -1), (torch.int32, 23), (torch.int64, 2**32)):
        target = torch.tensor([0, 0, invalid_id, 0], dtype=dtype, device=device)[::2]
        for entry in entries:
            with pytest.raises(ValueError, match="target_ids out of range"):
                entry(hidden, weight, target, cap=CAP, multiplier=MULT)


SOFTCAP_KERNEL = "softcap_linear_logp_sm100" if sm100_build() else "fused_softcap_linear_logp_sm90"


def _softcap_cuda_available():
    if not strict_major():
        return False
    try:
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import _cuda_available

        return _cuda_available() and importlib.util.find_spec("triton") is not None
    except Exception:
        return False


requires_strict_cuda = pytest.mark.skipif(
    not _softcap_cuda_available(),
    reason="CUDA softcap kernel requires an SM90 or SM100 device and its extension build",
)


@pytest.fixture(autouse=True)
def _sm100_kernels(monkeypatch):
    """An SM100 build has the Muse overlay's kernels only (no reference path to fall back to)."""

    if sm100_build():
        from rl_engine.ops import muse_overlay

        monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")


def _refused_on_sm100(call):
    """Out of the SM100 kernels' scope: the call must raise there (True); elsewhere it runs."""

    if not sm100_build():
        return False
    with pytest.raises(RuntimeError, match="refusing any other path"):
        call()
    return True


@pytest.fixture(
    params=[
        pytest.param((64, 4, 63), id="ordinary"),
        pytest.param((128, 55, 0), id="single-tile"),
        pytest.param((202048, 65, 0), id="full-vocab-first"),
        pytest.param((202048, 65, 202047), id="full-vocab-last"),
        pytest.param((202048, 95, 0), id="full-vocab-near-one"),
    ]
)
def target_probability_case(request):
    return request.param


def _check_concentrated_target(op, device, case, *, compare_op=None):
    vocab, magnitude, token = case
    hidden = torch.zeros((1, 32), device=device, dtype=torch.bfloat16)
    hidden[0, 0] = 1
    weight = torch.zeros((vocab, 32), device=device, dtype=torch.bfloat16)
    weight[:, 0] = -magnitude
    weight[token, 0] = magnitude
    target = torch.tensor([token], device=device)
    upstream = torch.ones(1, device=device)
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: op(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        None,
        upstream,
    )
    expected, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, None, upstream)
    assert _max_abs(out, expected) <= 2e-3
    torch.testing.assert_close(out.double(), expected, atol=0, rtol=0.002)
    # The target still has a positive gradient even when its FP32 probability rounds to one.
    assert rdw[token, 0].item() > 0
    assert _normalized_rms(dw[token], rdw[token]) <= GRAD_RMS
    assert _normalized_rms(dw, rdw) <= GRAD_RMS
    assert _normalized_rms(dh, rdh) <= GRAD_RMS
    if compare_op is not None:
        other = _vjp(
            lambda h, w, t, b: compare_op(h, w, t, b, cap=CAP, multiplier=MULT),
            hidden,
            weight,
            target,
            None,
            upstream,
        )
        for actual, counterpart in zip((out, dh, dw), other[:3], strict=True):
            assert torch.equal(
                actual.contiguous().view(torch.uint8), counterpart.contiguous().view(torch.uint8)
            )


def test_pytorch_concentrated_target_gradient(target_probability_case):
    _check_concentrated_target(softcap_linear_logp, "cpu", target_probability_case)


@requires_triton_cuda
def test_triton_concentrated_target_gradient(target_probability_case):
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        triton_softcap_linear_logp,
    )

    _check_concentrated_target(triton_softcap_linear_logp, "cuda", target_probability_case)


@requires_strict_cuda
def test_cuda_concentrated_target_gradient(target_probability_case):
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        triton_softcap_linear_logp,
    )

    _check_concentrated_target(
        CudaSoftcapLinearLogpOp(),
        "cuda",
        target_probability_case,
        compare_op=triton_softcap_linear_logp,
    )


@requires_triton_cuda
@pytest.mark.parametrize("n,d,v", [(17, 33, 97), (1, 32, 1), (65, 96, 257), (3, 6656, 513)])
def test_triton_forward_matches_fp64_and_backward(n, d, v):
    triton = pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    assert triton is not None
    hidden, weight, target, _ = _case(n, d, v, 401, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    grad = torch.linspace(-1.0, 1.0, n, device="cuda")
    op = TritonSoftcapLinearLogpOp()
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: op(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        None,
        grad,
    )
    ref, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, None, grad)
    assert _max_abs(out, ref) <= 2e-2
    assert _normalized_rms(dh, rdh) <= GRAD_RMS
    assert _normalized_rms(dw, rdw) <= GRAD_RMS


@requires_strict_cuda
def test_cuda_forward_matches_reference():
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import (
        CudaSoftcapLinearLogpOp,
        _cuda_available,
    )

    if not _cuda_available():
        pytest.skip("softcap CUDA symbol missing from the extension build")
    hidden, weight, target, _ = _case(17, 64, 97, 402, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    op = CudaSoftcapLinearLogpOp()
    out = op(hidden, weight, target, cap=CAP, multiplier=MULT)
    ref = _fp64_forward(hidden, weight, target, None)
    assert out.dtype == torch.float32
    assert _max_abs(out, ref) <= 2e-2

    grad = torch.linspace(-1.0, 1.0, 17, device="cuda")
    out, dh, dw, _ = _vjp(
        lambda h, w, t, b: op(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        None,
        grad,
    )
    _ref, rdh, rdw, _ = _fp64_vjp(hidden, weight, target, None, grad)
    assert _max_abs(out, _ref) <= 2e-2
    assert _normalized_rms(dh, rdh) <= GRAD_RMS
    assert _normalized_rms(dw, rdw) <= GRAD_RMS


@requires_strict_cuda
def test_cuda_rejects_ragged_d():
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

    hidden, weight, target, _ = _case(17, 33, 97, 405, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    op = CudaSoftcapLinearLogpOp()
    with pytest.raises(RuntimeError, match="multiple of 32"):
        op(hidden, weight, target, cap=CAP, multiplier=MULT)


@requires_strict_cuda
def test_cuda_non_default_stream_ordering():
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

    hidden, weight, target, _ = _case(17, 64, 129, 406, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    op = CudaSoftcapLinearLogpOp()

    base_h = hidden.detach().clone().requires_grad_(True)
    base_w = weight.detach().clone().requires_grad_(True)
    base = op(base_h, base_w, target, cap=CAP, multiplier=MULT)
    base.sum().backward()
    base_dh, base_dw = base_h.grad.detach(), base_w.grad.detach()

    stream_h = hidden.detach().clone().requires_grad_(True)
    stream_w = weight.detach().clone().requires_grad_(True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = op(stream_h, stream_w, target, cap=CAP, multiplier=MULT)
        out.sum().backward()
    stream.synchronize()
    torch.cuda.synchronize()
    assert torch.equal(out.detach(), base.detach())
    assert torch.equal(stream_h.grad, base_dh)
    assert torch.equal(stream_w.grad, base_dw)


@requires_triton_cuda
def test_triton_jit_smoke():
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    hidden, weight, target, _ = _case(1, 32, 128, 407, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    out = TritonSoftcapLinearLogpOp()(hidden, weight, target, cap=CAP, multiplier=MULT)
    assert out.shape == (1,)
    assert torch.isfinite(out).all()


@requires_strict_cuda
@pytest.mark.parametrize(
    "n,d,v", [(1, 32, 1), (5, 64, 63), (33, 96, 129), (65, 128, 257), (3, 6656, 513)]
)
@pytest.mark.parametrize("with_bias", [False, True])
def test_cuda_triton_strict_equal_and_batch_invariance(n, d, v, with_bias):
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import (
        CudaSoftcapLinearLogpOp,
        cuda_softcap_linear_logp_forward,
    )
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
        triton_merge_softcap_partials,
        triton_softcap_linear_logp_partials,
    )

    hidden, weight, target, bias = _case(n, d, v, 403, dtype=torch.bfloat16, bias=with_bias)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    bias = bias.float().cuda() if bias is not None else None
    cuda_op = CudaSoftcapLinearLogpOp()
    if with_bias and _refused_on_sm100(
        lambda: cuda_op(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
    ):
        return
    triton_op = TritonSoftcapLinearLogpOp()
    cuda_logp, cuda_lse = cuda_softcap_linear_logp_forward(
        hidden, weight, target, bias, cap=CAP, multiplier=MULT
    )
    triton_logp = triton_op(hidden, weight, target, bias, cap=CAP, multiplier=MULT)
    tparts = triton_softcap_linear_logp_partials(
        hidden, weight, target, bias, cap=CAP, multiplier=MULT
    )
    triton_logp2, triton_lse = triton_merge_softcap_partials(*tparts)
    assert torch.equal(triton_logp.view(torch.int32), triton_logp2.view(torch.int32))
    assert torch.equal(cuda_logp.view(torch.int32), triton_logp.view(torch.int32))
    assert torch.equal(cuda_lse.view(torch.int32), triton_lse.view(torch.int32))

    upstream = torch.linspace(-1, 1, n, device="cuda")
    c_vjp = _vjp(
        lambda h, w, t, b: cuda_op(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        upstream,
    )
    t_vjp = _vjp(
        lambda h, w, t, b: triton_op(h, w, t, b, cap=CAP, multiplier=MULT),
        hidden,
        weight,
        target,
        bias,
        upstream,
    )
    reference = _fp64_vjp(hidden, weight, target, bias, upstream)
    for actual, other, expected in zip(c_vjp, t_vjp, reference, strict=True):
        if actual is None:
            assert other is None and expected is None
            continue
        assert torch.equal(
            actual.contiguous().view(torch.uint8), other.contiguous().view(torch.uint8)
        )
        assert _normalized_rms(actual, expected) <= GRAD_RMS

    row = n // 2
    alone = cuda_op(
        hidden[row : row + 1], weight, target[row : row + 1], bias, cap=CAP, multiplier=MULT
    )
    assert torch.equal(cuda_logp[row], alone[0])
    assert torch.equal(
        cuda_lse[row],
        cuda_softcap_linear_logp_forward(
            hidden[row : row + 1], weight, target[row : row + 1], bias, cap=CAP, multiplier=MULT
        )[1][0],
    )


def _check_backward_reprojection_on_cancellation(op, backward_module, device, monkeypatch):
    # K=0,32,48 contribute 2**29, -2**29, 8. Rounding the second block
    # before the cancellation loses the 8. The control rows project to 0 and 8.
    h = torch.zeros((3, 64), device=device, dtype=torch.bfloat16)
    h[0, [0, 32, 48]] = 1
    h[2, 48] = 1
    w = h.new_zeros(2, 64)
    w[0, 0], w[0, 32], w[0, 48] = 2**29, -(2**29), 8
    target = torch.zeros(3, device=device, dtype=torch.long)
    h.requires_grad_()
    logp = op(h, w, target, cap=CAP, multiplier=MULT)
    assert logp[1].item() < logp[2].item()
    controls = (logp[0] == logp[1:]).nonzero().flatten()
    assert controls.numel() == 1, "forward did not match either cancellation control"
    control = 1 + controls.item()

    projections = []
    transform = backward_module.softcap_transform

    def capture_projection(projected, cap, multiplier):
        projections.append(projected.detach())
        return transform(projected, cap, multiplier)

    monkeypatch.setattr(backward_module, "softcap_transform", capture_projection)
    (dh,) = torch.autograd.grad(logp.sum(), h)
    (projected,) = projections
    assert projected.dtype == torch.bfloat16
    assert projected[1:3, 0].tolist() == [0.0, 8.0]
    assert torch.equal(projected[0], projected[control]), "backward recomputed a different logit"
    assert torch.equal(dh[0], dh[control])


def test_reference_backward_reprojection_on_cancellation(monkeypatch):
    import importlib

    reference = importlib.import_module("rl_engine.reference.logprob.softcap_linear_logp")
    _check_backward_reprojection_on_cancellation(softcap_linear_logp, reference, "cpu", monkeypatch)


@requires_triton_cuda
def test_triton_backward_reprojection_matches_forward_on_cancellation(monkeypatch):
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.logprob import softcap_backward
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    _check_backward_reprojection_on_cancellation(
        TritonSoftcapLinearLogpOp(), softcap_backward, "cuda", monkeypatch
    )


@requires_strict_cuda
@pytest.mark.skipif(sm100_build(), reason="spies on the reference backward, which SM100 never runs")
def test_cuda_backward_reprojection_matches_forward_on_cancellation(monkeypatch):
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp
    from rl_engine.backends.shared.triton.logprob import softcap_backward

    _check_backward_reprojection_on_cancellation(
        CudaSoftcapLinearLogpOp(), softcap_backward, "cuda", monkeypatch
    )


@requires_strict_cuda
def test_cuda_binding_rejects_invalid_scalars():
    from rl_engine.backends.extension import _C

    h, w, t, _ = _case(1, 32, 2, dtype=torch.bfloat16)
    h, w, t = h.cuda(), w.cuda(), t.cuda()
    kernel = getattr(_C, SOFTCAP_KERNEL)
    with pytest.raises(RuntimeError, match="Muse.*softcap.*20"):
        kernel(h, w, t, None, MULT, 30.0)
    for multiplier in (1e300, -1e300, float("nan")):
        with pytest.raises(RuntimeError, match="output multiplier"):
            kernel(h, w, t, None, multiplier, CAP)


@requires_strict_cuda
def test_cuda_binding_rejects_target_before_int32_narrowing():
    from rl_engine.backends.extension import _C

    hidden, weight, target, _ = _case(1, 32, 128, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    target.fill_(2**32)
    kernel = getattr(_C, SOFTCAP_KERNEL)
    with pytest.raises(RuntimeError, match="out of range"):
        kernel(hidden, weight, target, None, MULT, CAP)
    with pytest.raises(RuntimeError, match="int32 (or|/) int64"):
        kernel(hidden, weight, target.float(), None, MULT, CAP)


@requires_strict_cuda
def test_cuda_wrapper_preserves_target_range_error():
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

    hidden, weight, _, _ = _case(2, 32, 128, dtype=torch.bfloat16)
    hidden, weight = hidden.cuda(), weight.cuda()
    op = CudaSoftcapLinearLogpOp()
    for dtype, invalid_id in ((torch.int32, -100), (torch.int32, 128), (torch.int64, 2**32)):
        target = torch.tensor([0, 0, invalid_id, 0], dtype=dtype, device="cuda")[::2]
        with pytest.raises(ValueError, match="target_ids out of range:.*Mask or filter padding"):
            op(hidden, weight, target, cap=CAP, multiplier=MULT)


@requires_strict_cuda
def test_cuda_accepts_contiguous_unaligned_views():
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

    h, w, t, _ = _case(2, 32, 129, dtype=torch.bfloat16)
    h, w, t = h.cuda(), w.cuda(), t.cuda()
    shifted_h = torch.empty(h.numel() + 1, device="cuda", dtype=h.dtype)[1:].view_as(h)
    shifted_w = torch.empty(w.numel() + 1, device="cuda", dtype=w.dtype)[1:].view_as(w)
    shifted_h.copy_(h)
    shifted_w.copy_(w)
    op = CudaSoftcapLinearLogpOp()
    assert torch.equal(
        op(h, w, t, cap=CAP, multiplier=MULT), op(shifted_h, shifted_w, t, cap=CAP, multiplier=MULT)
    )

    def gradients(x, weight):
        x.requires_grad_()
        weight.requires_grad_()
        return torch.autograd.grad(op(x, weight, t, cap=CAP, multiplier=MULT).sum(), (x, weight))

    for got, want in zip(gradients(shifted_h, shifted_w), gradients(h, w), strict=True):
        assert torch.equal(got, want)


@requires_triton_cuda
def test_triton_batch_invariance():
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    hidden, weight, target, _ = _case(33, 64, 129, 404, dtype=torch.bfloat16)
    hidden, weight, target = hidden.cuda(), weight.cuda(), target.cuda()
    op = TritonSoftcapLinearLogpOp()
    full = op(hidden, weight, target, cap=CAP, multiplier=MULT)
    row = 10
    alone = op(hidden[row : row + 1], weight, target[row : row + 1], cap=CAP, multiplier=MULT)
    assert torch.equal(full[row], alone[0])
    perm = torch.arange(33, device="cuda")
    perm[0], perm[row] = row, 0
    moved = op(hidden[perm], weight, target[perm], cap=CAP, multiplier=MULT)
    assert torch.equal(full[row], moved[0])


def _assert_backward_batch_position_invariance(op, device, d, v, with_bias):
    hidden, weight, target, bias = _case(257, d, v, 501, dtype=torch.bfloat16, bias=with_bias)
    hidden, weight, target = hidden.to(device), weight.to(device), target.to(device)
    bias = bias.float().to(device) if bias is not None else None

    def run(n, row):
        # Move logical row 0 across the forward's 32/64 and backward's 256-row boundaries.
        order = torch.cat(
            (torch.arange(1, row + 1), torch.tensor([0]), torch.arange(row + 1, n))
        ).to(device)
        upstream = torch.zeros(n, device=device)
        upstream[row] = -0.75
        return _vjp(op, hidden[order], weight, target[order], bias, upstream)

    single = run(1, 0)
    for label, value in zip(("logp", "dhidden", "dweight", "dbias"), single, strict=True):
        if value is not None:
            assert torch.isfinite(value).all(), label
            assert torch.count_nonzero(value) > 0, f"vacuous {label} check"

    def equal_bits(actual, expected, label):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, label
        assert torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        ), label

    for n, row in ((33, 31), (33, 32), (65, 63), (65, 64), (257, 255), (257, 256)):
        result = run(n, row)
        equal_bits(result[0][row : row + 1], single[0], f"logp N={n} row={row}")
        equal_bits(result[1][row : row + 1], single[1], f"dhidden N={n} row={row}")
        equal_bits(result[2], single[2], f"dweight N={n} row={row}")
        if with_bias:
            equal_bits(result[3], single[3], f"dbias N={n} row={row}")
        else:
            assert result[3] is None
        inactive = torch.cat((result[1][:row], result[1][row + 1 :]))
        assert torch.isfinite(inactive).all() and torch.count_nonzero(inactive) == 0

    repeated = run(257, 256)
    for label, actual, expected in zip(
        ("logp", "dhidden", "dweight", "dbias"), repeated, result, strict=True
    ):
        if actual is not None:
            equal_bits(actual, expected, f"repeated {label}")


def test_backward_invariance_assertions_on_cpu():
    def call(h, w, t, b):
        return softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT)

    _assert_backward_batch_position_invariance(call, "cpu", 32, 129, True)


def test_backward_invariance_assertions_reject_changed_weight_gradient():
    def faulty(h, w, t, b):
        if h.size(0) > 1:
            w.register_hook(lambda grad: grad * 2)
        return softcap_linear_logp(h, w, t, b, cap=CAP, multiplier=MULT)

    with pytest.raises(AssertionError, match="dweight"):
        _assert_backward_batch_position_invariance(faulty, "cpu", 32, 129, True)


@requires_triton_cuda
@pytest.mark.parametrize("d,v", [(64, 257), (6656, 129)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_triton_backward_batch_position_invariance(d, v, with_bias):
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    op = TritonSoftcapLinearLogpOp()
    _assert_backward_batch_position_invariance(
        lambda h, w, t, b: op(h, w, t, b, cap=CAP, multiplier=MULT),
        "cuda",
        d,
        v,
        with_bias,
    )


@requires_strict_cuda
@pytest.mark.parametrize("d,v", [(64, 257), (6656, 129)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_cuda_backward_batch_position_invariance(d, v, with_bias):
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

    op = CudaSoftcapLinearLogpOp()
    if with_bias and sm100_build():
        pytest.skip("an SM100 build refuses a bias")
    _assert_backward_batch_position_invariance(
        lambda h, w, t, b: op(h, w, t, b, cap=CAP, multiplier=MULT),
        "cuda",
        d,
        v,
        with_bias,
    )


class _CountWeightCopies(TorchDispatchMode):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.clone.default and args[0].data_ptr() == self.weight.data_ptr():
            self.count += 1
        return func(*args, **(kwargs or {}))


@requires_triton_cuda
def test_triton_autocast_noncontiguous_and_empty_backward():
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )

    ops = [TritonSoftcapLinearLogpOp()]
    if _softcap_cuda_available() and not sm100_build():  # SM100 refuses the bias below
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import CudaSoftcapLinearLogpOp

        ops.append(CudaSoftcapLinearLogpOp())
    h, w, t, b = _case(6, 64, 129, bias=True, dtype=torch.bfloat16)
    h, w, t, b = h.cuda()[:, ::2], w.cuda()[:, ::2], t.cuda(), b.float().cuda()
    grad = torch.linspace(-1, 1, 6, device="cuda")
    for op in ops:

        def call(h, w, t, b, op=op):
            return op(h, w, t, b, cap=CAP, multiplier=MULT)

        plain = _vjp(call, h, w, t, b, grad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            amp = _vjp(call, h, w, t, b, grad)
        for actual, expected in zip(plain, amp, strict=True):
            assert torch.equal(actual, expected)
        assert torch.equal(call(h, w, t, b), plain[0])
        with _CountWeightCopies(w) as copies:
            assert call(h[:0], w, t[:0], b).shape == (0,)
        assert copies.count == 0
        with _RejectFullFP32Weight(w):
            empty = _vjp(call, h[:0], w, t[:0], b, grad[:0])
        assert empty[0].numel() == 0 and empty[1].shape == h[:0].shape
        assert torch.count_nonzero(empty[2]) == 0
        assert torch.count_nonzero(empty[3]) == 0


@requires_triton_cuda
@pytest.mark.parametrize(
    "needs", [(True, True, True), (True, False, False), (False, True, False), (False, False, True)]
)
def test_gpu_shared_backward_crosses_row_and_vocab_tiles(needs):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import (
        bf16_softcap_linear_logp_backward,
    )

    # Exercise two row blocks and two vocabulary tiles with nonzero upstreams.
    h, w, t, b = _case(257, 32, 16385, 719, dtype=torch.bfloat16, bias=True)
    h, w, t, b = h.cuda(), w.cuda(), t.cuda(), b.float().cuda()
    g = torch.linspace(-0.75, 0.5, h.size(0), device="cuda")
    ref = _fp64_vjp(h, w, t, b, g)
    x = h.double() @ w.double().t() + b.double()
    z = _model_bf16_epilogue(x, CAP, MULT).float()
    lse = torch.logsumexp(z, dim=-1)
    kwargs = dict(
        selected_logp=torch.log_softmax(z, dim=-1).gather(1, t[:, None]).squeeze(1),
        cap=CAP,
        multiplier=MULT,
        lead_shape=(h.size(0),),
        hidden_dtype=h.dtype,
        weight_dtype=w.dtype,
        bias_dtype=b.dtype,
        compute_grad_hidden=needs[0],
        compute_grad_weight=needs[1],
        compute_grad_bias=needs[2],
    )
    got = bf16_softcap_linear_logp_backward(g, h, w, t, b, lse, **kwargs)
    for actual, expected, needed in zip(got, ref[1:], needs, strict=True):
        if needed:
            assert torch.isfinite(actual).all()
            assert _normalized_rms(actual, expected) <= GRAD_RMS
        else:
            assert actual is None
    with torch.inference_mode():
        repeated = bf16_softcap_linear_logp_backward(g, h, w, t, b, lse, **kwargs)
    for actual, expected in zip(repeated, got, strict=True):
        if expected is not None:
            assert torch.equal(actual, expected)


@requires_strict_cuda
def test_cuda_rejects_missing_backward_backend(monkeypatch):
    import importlib.util

    from rl_engine.backends.cuda.logprob.softcap_linear_logp import _check_cuda_inputs

    h = torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(2, 32, device="cuda", dtype=torch.bfloat16)
    t = torch.zeros(1, device="cuda", dtype=torch.long)
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "triton" else original(name, *a, **kw),
    )
    with pytest.raises(RuntimeError, match="Triton.*backward"):
        _check_cuda_inputs(h, w, t)


@requires_triton_cuda
def test_triton_launches_on_input_device(monkeypatch):
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.logprob import softcap_backward
    from rl_engine.backends.shared.triton.logprob import softcap_linear_logp as forward

    original = torch.cuda.current_device()
    device = torch.device("cuda", (original + 1) % torch.cuda.device_count())

    launched = set()
    active_devices = []

    class TrackDevice(torch.cuda.device):
        def __enter__(self):
            result = super().__enter__()
            active_devices.append(self.idx)
            return result

        def __exit__(self, *args):
            active_devices.pop()
            return super().__exit__(*args)

    monkeypatch.setattr(torch.cuda, "device", TrackDevice)

    def check_device(kernel):
        run = kernel.run

        def launch(*args, **kwargs):
            assert active_devices and active_devices[-1] == device.index
            assert torch.cuda.current_device() == device.index
            launched.add(kernel)
            return run(*args, **kwargs)

        return launch

    # Check the launch itself: peer access can hide a launch on the wrong GPU.
    kernels = (
        forward._softcap_partial_kernel,
        forward._softcap_merge_kernel,
        softcap_backward._det_gemm_fp32_kernel,
    )
    for kernel in kernels:
        monkeypatch.setattr(kernel, "run", check_device(kernel))

    h, w, t, _ = _case(3, 32, 64, dtype=torch.bfloat16)
    h, w, t = h.to(device), w.to(device), t.to(device)
    partials = forward.triton_softcap_linear_logp_partials(h, w, t, cap=CAP, multiplier=MULT)
    logp, lse = forward.triton_merge_softcap_partials(*partials)
    dh, dw, _ = softcap_backward.bf16_softcap_linear_logp_backward(
        torch.ones_like(logp),
        h,
        w,
        t,
        None,
        lse,
        selected_logp=logp,
        cap=CAP,
        multiplier=MULT,
        lead_shape=h.shape[:-1],
        hidden_dtype=h.dtype,
        weight_dtype=w.dtype,
        bias_dtype=None,
    )
    assert launched == set(kernels)
    assert torch.cuda.current_device() == original
    assert all(torch.isfinite(x).all() for x in (logp, dh, dw))


@requires_triton_cuda
def test_gpu_model_facing_registry_entry():
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.logprob.softcap_linear_logp import (
        RegisteredCudaSoftcapLinearLogpOp,
        _cuda_available,
    )
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        TritonSoftcapLinearLogpOp,
    )
    from rl_engine.runtime.registry import kernel_registry

    h, w, t, _ = _case(3, 64, 129, 501, dtype=torch.bfloat16)
    h, w, t = h.cuda(), w.cuda(), t.cuda()
    op = kernel_registry.get_op("lm_head_softcap_logprob", device=h.device)
    use_cuda_entry = (
        _cuda_available()
        and torch.version.hip is None
        and any(
            torch.cuda.get_device_capability(i)[0] == 9 for i in range(torch.cuda.device_count())
        )
    )
    expected_backend = (
        RegisteredCudaSoftcapLinearLogpOp if use_cuda_entry else TritonSoftcapLinearLogpOp
    )
    assert isinstance(op, expected_backend)
    assert kernel_registry.get_op("softcap_linear_logp", device=h.device) is op
    got = op(h, w, t, cap=CAP, multiplier=MULT)
    expected = _fp64_forward(h, w, t, None)
    torch.testing.assert_close(got, expected.float(), atol=2e-2, rtol=0)


@pytest.mark.parametrize(
    "devices,fast_math", [((8, 9), False), ((9, 8), False), ((8, 8), False), ((9, 9), True)]
)
def test_registry_routes_visible_cuda_devices(monkeypatch, devices, fast_math):
    import importlib
    import sys
    from types import SimpleNamespace

    from rl_engine.backends import extension
    from rl_engine.backends.cuda.logprob import softcap_linear_logp as cuda_backend

    registry_module = importlib.import_module("rl_engine.runtime.registry")
    monkeypatch.setenv("KERNEL_ALIGN_USE_FAST_MATH", "1" if fast_math else "0")

    def capability(device=None):
        index = device.index if isinstance(device, torch.device) else device
        return devices[index or 0], 0

    monkeypatch.setattr(registry_module, "device_ctx", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(extension, "_C", SimpleNamespace(fused_softcap_linear_logp_sm90=True))
    monkeypatch.setattr(extension, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    # The registry skips hardware priorities when torch reports no CUDA device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_backend, "_cuda_available", lambda: True)
    monkeypatch.setattr(cuda_backend, "_require_triton_backward", lambda: None)
    monkeypatch.setattr(cuda_backend.CudaSoftcapLinearLogpOp, "apply", lambda *a, **kw: "cuda")

    class TritonStub:
        def __call__(self, *args, **kwargs):
            return "triton"

    monkeypatch.setitem(
        sys.modules,
        "rl_engine.backends.shared.triton.logprob.softcap_linear_logp",
        SimpleNamespace(
            TritonSoftcapLinearLogpOp=TritonStub, triton_softcap_linear_logp=TritonStub()
        ),
    )
    registry = registry_module.KernelRegistry()
    for index, major in enumerate(devices):
        device = torch.device("cuda", index)
        op = registry.get_op("lm_head_softcap_logprob", device=device)
        if fast_math or 9 not in devices:
            assert isinstance(op, TritonStub)
        hidden = SimpleNamespace(is_cuda=True, device=device)
        assert op(hidden, None, None, cap=CAP, multiplier=MULT) == (
            "cuda" if major == 9 and not fast_math else "triton"
        )


@pytest.mark.parametrize("n, expected_copies", [(0, 0), (2, 1)])
def test_cuda_wrapper_copies_strided_weight_once(monkeypatch, n, expected_copies):
    from types import SimpleNamespace

    from rl_engine.backends.cuda.logprob import softcap_linear_logp as cuda_backend

    weight = torch.zeros(32, 64, dtype=torch.bfloat16).t()

    monkeypatch.setattr(cuda_backend, "sm100_build", lambda: False)
    monkeypatch.delenv("RL_KERNEL_MUSE_OVERLAY", raising=False)

    def kernel(h, w, *args):
        assert w.shape == weight.shape and (not n or w.is_contiguous())
        return torch.zeros(n), torch.zeros(n)

    monkeypatch.setattr(cuda_backend, "_C", SimpleNamespace(fused_softcap_linear_logp_sm90=kernel))
    monkeypatch.setattr(cuda_backend, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(cuda_backend, "_check_cuda_inputs", lambda *args: None)
    monkeypatch.setattr(cuda_backend, "_require_triton_backward", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    with _CountWeightCopies(weight) as copies:
        out = cuda_backend.CudaSoftcapLinearLogpOp()(
            weight.new_zeros((n, 32)),
            weight,
            torch.zeros(n, dtype=torch.int64),
            cap=CAP,
            multiplier=MULT,
        )
    assert copies.count == expected_copies
    assert out.shape == (n,)


@requires_triton_cuda
def test_triton_shared_backward_direct_empty_and_mismatched_rows():
    from rl_engine.backends.shared.triton.logprob.softcap_backward import (
        bf16_softcap_linear_logp_backward,
    )

    h, w, t, b = _case(0, 32, 17, dtype=torch.bfloat16, bias=True)
    h, w, t, b = h.cuda(), w.cuda(), t.cuda(), b.cuda()
    empty = h.new_empty(0, dtype=torch.float32)
    kwargs = dict(
        selected_logp=empty,
        cap=CAP,
        multiplier=MULT,
        lead_shape=(0,),
        hidden_dtype=h.dtype,
        weight_dtype=w.dtype,
        bias_dtype=b.dtype,
    )
    dh, dw, db = bf16_softcap_linear_logp_backward(empty, h, w, t, b, empty, **kwargs)
    assert (
        dh.shape == h.shape
        and torch.equal(dw, torch.zeros_like(w))
        and torch.equal(db, torch.zeros_like(b))
    )
    for key in ("grad_logp", "lse", "selected_logp"):
        args = dict(grad_logp=empty, hidden=h, weight=w, target=t, bias=b, lse=empty, **kwargs)
        args[key] = h.new_ones(1)
        with pytest.raises(ValueError, match="one value per row"):
            bf16_softcap_linear_logp_backward(**args)
