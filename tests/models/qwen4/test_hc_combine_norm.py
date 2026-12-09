# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.backends.shared.triton.norm.rmsnorm import _TRITON_AVAILABLE
from rl_engine.models.qwen4 import hc
from rl_engine.models.qwen4.hc import hc_combine_norm
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from tests.helpers.qwen4_hc_golden import hc_golden, residual_fma_golden

# QW4-12 local FP64-oracle tolerances from the pre-qualification matrix.
# The H2048 gate allows BF16 rounding error and FP32 reduction error on both providers.
_H2048_RTOL = 8e-3
_H2048_ACCURACY = {"rtol": _H2048_RTOL, "atol": 1e-4}
_SMALL_NORM_ACCURACY = {"rtol": 4e-3, "atol": 0}
_SMALL_VJP_ACCURACY = {"rtol": 1e-6, "atol": 1e-7}
_H2048_ROUNDED_NORM_ACCURACY = {"rtol": _H2048_RTOL, "atol": 0}
_H2048_CAST_VJP_ACCURACY = {"rtol": _H2048_RTOL, "atol": 1e-6}

requires_hc_triton = pytest.mark.skipif(
    not (
        _TRITON_AVAILABLE
        and torch.cuda.is_available()
        and (torch.version.hip is not None or torch.cuda.get_device_capability()[0] >= 8)
    ),
    reason="requires Triton on CUDA SM80+ or ROCm",
)
hc_providers = pytest.mark.parametrize(
    ("device", "provider"),
    [
        pytest.param("cpu", "unfused", id="cpu"),
        pytest.param("cuda", "unfused", marks=requires_hc_triton, id="gpu-unfused"),
        pytest.param("cuda", "fused", marks=requires_hc_triton, id="gpu-fused"),
    ],
)


def test_fused_provider_requires_a_gpu():
    residual = torch.zeros((1, 4, 2048), dtype=torch.bfloat16)
    weight = torch.zeros((4, 2048))
    with pytest.raises(ValueError, match="fused HC requires CUDA or ROCm"):
        hc_combine_norm(residual, None, None, weight, provider="fused")


@requires_hc_triton
def test_hc_launches_distinct_injection_paths(monkeypatch):
    from rl_engine.backends.shared.triton.model_specific.qwen4 import hc as triton_hc

    launches = []

    class RecordLaunch:
        def __init__(self, kernel, name):
            self.kernel = kernel
            self.name = name

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def run(*args, **kwargs):
                launches.append((self.name, args[-1] if self.name == "combine_norm" else None))
                return launch(*args, **kwargs)

            return run

    monkeypatch.setattr(
        triton_hc, "_hc_update_kernel", RecordLaunch(triton_hc._hc_update_kernel, "update")
    )
    monkeypatch.setattr(
        triton_hc,
        "_hc_combine_norm_kernel",
        RecordLaunch(triton_hc._hc_combine_norm_kernel, "combine_norm"),
    )
    residual = torch.ones((1, 4, 2048), dtype=torch.bfloat16, device="cuda")
    pending = torch.ones((1, 2048), dtype=torch.bfloat16, device="cuda")
    alpha = torch.ones((1, 4), device="cuda")
    weight = torch.zeros((4, 2048), device="cuda")

    hc_combine_norm(residual, pending, alpha, weight, provider="unfused")
    assert launches == [("update", None), ("combine_norm", False)]
    launches.clear()

    hc_combine_norm(residual, pending, alpha, weight, provider="fused")
    assert launches == [("combine_norm", True)]


@requires_hc_triton
@pytest.mark.parametrize("provider", ["unfused", "fused"])
def test_hc_vjp_reuses_forward_reduction(provider, monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(923)
    residual = torch.randn((1, 4, 2048), generator=generator, device="cuda").bfloat16()
    pending = residual[:, 0].contiguous()
    alpha = torch.ones((1, 4), device="cuda", requires_grad=True)
    weight = torch.zeros((4, 2048), device="cuda")
    _, normalized = hc_combine_norm(residual, pending, alpha, weight, provider=provider)
    (expected,) = torch.autograd.grad(normalized.sum(), alpha, retain_graph=True)

    def fail_provider_probe(*args):
        pytest.fail("backward probed the forward provider again")

    is_cuda = torch.Tensor.is_cuda

    def is_cuda_without_hc_rows(tensor):
        # Catch a device recheck on the intermediate H-axis reduction inputs.
        return tensor.shape != residual.shape and is_cuda.__get__(tensor)

    monkeypatch.setattr(hc, "_resolve_provider", fail_provider_probe)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(is_cuda_without_hc_rows))
    (actual,) = torch.autograd.grad(normalized.sum(), alpha)
    assert torch.equal(_bytes(actual), _bytes(expected))


def test_combine_cast_and_stream_order():
    residual = torch.tensor([-0.5625, -0.5, 1.0, -1.0], dtype=torch.bfloat16)
    residual = residual.view(1, 4, 1).expand(1, 4, 2048).clone()
    pending = torch.full((1, 2048), -0.5703125, dtype=torch.bfloat16)
    alpha = torch.tensor([[0.6484375, 0.25, 0.5, 0.75]], dtype=torch.float32)
    weight = torch.tensor([0.0, 0.25, -0.5, 0.5], dtype=torch.bfloat16)
    weight = weight[:, None].expand(4, 2048)

    next_residual, normalized = hc_combine_norm(residual, pending, alpha, weight)
    expected_residual = torch.tensor(
        [-0.93359375, -0.640625, 0.71484375, -1.4296875], dtype=torch.bfloat16
    )
    expected_normalized = torch.tensor([-1.0, -1.25, 0.5, -1.5], dtype=torch.bfloat16)
    torch.testing.assert_close(
        next_residual, expected_residual.view(1, 4, 1).expand_as(residual), rtol=0, atol=0
    )
    torch.testing.assert_close(
        normalized, expected_normalized.view(1, 4, 1).expand_as(residual), rtol=0, atol=0
    )
    assert residual[0, 0, 0].item() == -0.5625
    staged = residual + (alpha[..., None] * pending[:, None]).bfloat16()
    assert staged[0, 0, 0].item() == -0.9296875


def test_hc_golden_preserves_injected_negative_zero():
    residual = torch.full((1, 4, 1), -0.0, dtype=torch.bfloat16)
    pending = torch.full((1, 1), -0.0, dtype=torch.bfloat16)
    alpha = torch.ones(1, 4, dtype=torch.float32)
    weight = torch.zeros(4, 1, dtype=torch.float32)
    negative_zero_bits = torch.full(residual.shape, -32768, dtype=torch.int16)

    actual = hc_combine_norm(residual, pending, alpha, weight)
    expected_next, expected_norm, _ = hc_golden(residual, pending, alpha, weight)

    for output in (*actual, expected_next, expected_norm.bfloat16()):
        torch.testing.assert_close(output.view(torch.int16), negative_zero_bits, rtol=0, atol=0)


def test_hc_golden_respects_output_cotangent_dtype():
    residual = torch.ones(1, 4, 2, dtype=torch.bfloat16)
    weight = torch.zeros(4, 2, dtype=torch.float32, requires_grad=True)
    grad_norm = torch.full(residual.shape, 1.001, dtype=torch.float32)

    _, normalized = hc_combine_norm(residual, None, None, weight, eps=1.0)
    (dw,) = torch.autograd.grad(normalized, weight, grad_norm)
    _, _, expected_grads = hc_golden(residual, None, None, weight, eps=1.0, grad_norm=grad_norm)

    expected_dw = torch.full_like(weight, 0.7071067811865475)
    torch.testing.assert_close(dw, expected_dw)
    torch.testing.assert_close(expected_grads[-1].float(), expected_dw)


@pytest.mark.parametrize(
    "outputs", [(0,), (1,), (0, 1)], ids=["residual_only", "norm_only", "both"]
)
def test_hc_combine_norm_local_vjp(outputs):
    residual = torch.tensor(
        [
            [[-0.5625, 0.5, 0.25], [0.25, 0.75, -1], [-1, 1, 0], [0.5, -0.25, 2]],
            [[0, -1, 1], [2, -1, 0.5], [0.5, 0.25, 1], [1, -1, -0.25]],
        ],
        dtype=torch.bfloat16,
    )
    pending = torch.tensor([[-0.5703125, 0.5, -1], [0.25, 0.5, 0.75]], dtype=torch.bfloat16)
    alpha = torch.tensor(
        [[0.6484375, 0.25, 0.5009765625, 0.75], [0.75, 0.125, 0.5, 0.25]], dtype=torch.float32
    )
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 16 - 0.25
    grad_next = torch.arange(1, 25, dtype=torch.bfloat16).reshape_as(residual) / 16
    grad_norm = grad_next.flip((0, 1)) - 0.5
    cotangents = grad_next, grad_norm
    expected_next, expected_norm, expected_grads = hc_golden(
        residual,
        pending,
        alpha,
        weight,
        grad_next=grad_next if 0 in outputs else None,
        grad_norm=grad_norm if 1 in outputs else None,
    )
    inputs = tuple(x.requires_grad_() for x in (residual, pending, alpha, weight))
    actual = hc_combine_norm(*inputs)
    grads = torch.autograd.grad(
        tuple(actual[i] for i in outputs),
        inputs,
        tuple(cotangents[i] for i in outputs),
    )
    torch.testing.assert_close(actual[0], expected_next, rtol=0, atol=0)
    torch.testing.assert_close(actual[1].double(), expected_norm, **_SMALL_NORM_ACCURACY)
    for grad, expected in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected.to(grad.dtype), **_SMALL_VJP_ACCURACY)


def test_local_vjp_merges_cotangents_before_bf16_rounding():
    residual = torch.zeros(1, 4, 1, dtype=torch.bfloat16).requires_grad_()
    weight = torch.full((4, 1), 2**-8, dtype=torch.float32)
    outputs = hc_combine_norm(residual, None, None, weight, eps=1.0)
    (grad,) = torch.autograd.grad(
        outputs, residual, (-torch.ones_like(residual), torch.ones_like(residual))
    )
    torch.testing.assert_close(grad, torch.full_like(residual, 2**-8), rtol=0, atol=0)


@pytest.mark.parametrize("hidden", [1, 2048])
def test_local_vjp_preserves_epsilon_term_for_constant_rows(hidden):
    residual = torch.full((1, 4, hidden), 8.0, dtype=torch.bfloat16)
    residual[:, 0] = 0
    residual.requires_grad_()
    weight = torch.zeros((4, hidden), dtype=torch.float32)
    grad_norm = torch.full_like(residual, 1024.0)
    grad_norm[:, 0, 0] = 2**-20

    _, normalized = hc_combine_norm(residual, None, None, weight)
    (grad,) = torch.autograd.grad(normalized, residual, grad_norm)
    _, _, (expected, _) = hc_golden(residual, None, None, weight, grad_norm=grad_norm)

    torch.testing.assert_close(grad, expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_hc_triton)])
@pytest.mark.parametrize(
    ("level", "upstream"), [(1.0, 1.0), (2.0**53, 2.0**70)], ids=["unit", "large"]
)
def test_local_vjp_nearly_constant_rows(device, level, upstream):
    residual = torch.full((1, 4, 2048), level - 1, dtype=torch.bfloat16, device=device)
    residual[..., 0] = level * (1 + 2**-7) - 1
    pending = torch.ones((1, 2048), dtype=torch.bfloat16, device=device)
    alpha = torch.ones((1, 4), dtype=torch.float32, device=device)
    weight = torch.zeros((4, 2048), dtype=torch.float32, device=device)
    grad_norm = torch.full_like(residual, upstream)
    inputs = tuple(x.requires_grad_() for x in (residual, pending, alpha, weight))
    expected_next, expected_norm, expected_grads = hc_golden(*inputs, grad_norm=grad_norm)

    providers = ("unfused", "fused") if device == "cuda" else ("unfused",)
    results = []
    for provider in providers:
        residual_next, normalized = hc_combine_norm(*inputs, provider=provider)
        grads = torch.autograd.grad(normalized, inputs, grad_norm)
        torch.testing.assert_close(residual_next.cpu(), expected_next, rtol=0, atol=0)
        torch.testing.assert_close(normalized.cpu().double(), expected_norm, **_H2048_ACCURACY)
        for grad, expected in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(grad.cpu().double(), expected, **_H2048_ACCURACY)
        results.append((residual_next, normalized, *grads))

    if len(results) == 2:
        for unfused, fused in zip(*results, strict=True):
            assert torch.equal(_bytes(unfused), _bytes(fused))


@hc_providers
@pytest.mark.parametrize(
    ("row", "gain"),
    [((-1, 1), 1024), ((1, 2), 16384), (None, 16384)],
    ids=["mixed_sign", "positive", "random"],
)
def test_local_vjp_preserves_epsilon_for_parallel_cotangents(device, provider, row, gain):
    if row is None:
        generator = torch.Generator().manual_seed(923)
        residual = torch.randn((1, 4, 2048), generator=generator).bfloat16().to(device)
    else:
        residual = torch.tensor(row, device=device, dtype=torch.bfloat16).repeat(1, 4, 1024)
    residual.requires_grad_()
    grad_norm = residual.detach() * gain
    weight = torch.zeros(4, 2048, device=device)
    _, normalized = hc_combine_norm(residual, None, None, weight, provider=provider)
    (grad,) = torch.autograd.grad(normalized, residual, grad_norm)
    _, _, (golden, _) = hc_golden(residual, None, None, weight, grad_norm=grad_norm)
    torch.testing.assert_close(grad.cpu().double(), golden, **_H2048_ACCURACY)


def test_local_vjp_folds_pending_grad_in_stream_order():
    residual = torch.zeros(1, 4, 1, dtype=torch.bfloat16)
    pending = torch.zeros(1, 1, dtype=torch.bfloat16, requires_grad=True)
    alpha = torch.ones(1, 4, dtype=torch.float32)
    weight = torch.zeros(4, 1, dtype=torch.float32)
    residual_next, _ = hc_combine_norm(residual, pending, alpha, weight)
    cotangent = torch.tensor([1e8, 1, -1e8, 1], dtype=torch.bfloat16).view_as(residual)
    (du,) = torch.autograd.grad(residual_next, pending, cotangent)
    torch.testing.assert_close(du, torch.ones_like(pending), rtol=0, atol=0)


def test_combine_keeps_fp32_alpha_and_fuses_multiply_add():
    residual = torch.tensor([-1.0, -1.5, 0.0, 1.0], dtype=torch.bfloat16)
    residual = residual.view(1, 4, 1).expand(1, 4, 2048)
    pending = torch.full((1, 2048), 1.5, dtype=torch.bfloat16)
    alpha = torch.tensor([[0.671875 + 2**-12, 1.0 + 2**-23, 0.0, 1.0]], dtype=torch.float32)
    weight = torch.zeros(4, 2048, dtype=torch.float32)
    residual_next, _ = hc_combine_norm(residual, pending, alpha, weight)
    expected = torch.tensor([0.0081787109375, 3 * 2**-24, 0, 2.5], dtype=torch.bfloat16)
    torch.testing.assert_close(
        residual_next, expected.view(1, 4, 1).expand_as(residual), rtol=0, atol=0
    )
    separate = (residual.float() + alpha[..., None] * pending[:, None].float()).bfloat16()
    assert separate[0, 1, 0].item() == 2**-22


@hc_providers
def test_shared_residual_update(device, provider, record_property):
    residual = torch.zeros((2, 4, 2048), dtype=torch.bfloat16, device=device)
    residual[0, :, 0] = -2.328125
    residual[0, 1, 1] = -0.5625
    residual[1, 0, 2] = 2**-80
    pending = torch.ones((2, 2048), dtype=torch.bfloat16, device=device)
    pending[0, 0] = 1.9609375
    pending[0, 1] = -0.5703125
    pending[1, 2] = 1.5
    alpha = torch.tensor(
        [[1.1872185468673706, 0.6484375, 0.5, 1.0], [1.0130208730697632, 1.0, 0.25, 0.75]],
        dtype=torch.float32,
        device=device,
    )
    weight = torch.zeros((4, 2048), device=device)
    expected = residual_fma_golden(residual, pending, alpha)
    assert expected[0, 0, 0].item() == -6.3419342041015625e-05
    assert expected[0, 1, 1].item() == -0.93359375
    assert expected[1, 0, 2].item() == 1.5234375

    x, u, a = residual.float(), pending[:, None].float(), alpha[..., None]
    separate = (x + a * u).bfloat16()
    staged = residual + (a * u).bfloat16()
    assert separate[0, 0, 0].item() == -6.389617919921875e-05
    assert staged[0, 1, 1].item() == -0.9296875
    rounded_via_fp64 = a[1, 0, 0].double() * u[1, 0, 2].double() + x[1, 0, 2].double()
    assert rounded_via_fp64.float().bfloat16().item() == 1.515625
    native = torch.addcmul(x, a, u).bfloat16().cpu()
    record_property(
        "native_addcmul_byte_mismatches", (_bytes(native) != _bytes(expected)).sum().item()
    )
    record_property("native_addcmul_cancellation", native[0, 0, 0].item())

    standalone = hc._residual_update(residual, pending, alpha, use_triton=device == "cuda")
    inputs = tuple(t.requires_grad_() for t in (residual, pending, alpha))
    updated, normalized = hc_combine_norm(*inputs, weight, provider=provider)
    _, norm_only = hc_combine_norm(standalone, None, None, weight, provider=provider)
    assert torch.equal(_bytes(standalone.cpu()), _bytes(expected))
    assert torch.equal(_bytes(updated), _bytes(standalone))
    assert torch.equal(_bytes(normalized), _bytes(norm_only))

    grad = torch.zeros_like(updated)
    grad[0, :, :2] = torch.tensor([[1, 2], [-2, 1], [1, -1], [2, 2]], device=device)
    grad[1, :, 1] = 1
    reducer = hc._reduce_hidden_torch
    if device == "cuda":
        from rl_engine.backends.shared.triton.model_specific.qwen4.hc import hc_reduce_hidden_triton

        reducer = hc_reduce_hidden_triton
    standalone_grads = hc._residual_update_vjp(grad.float(), pending, alpha, reducer)
    combine_grads = torch.autograd.grad(updated, inputs, grad)
    _, _, expected_grads = hc_golden(*inputs, weight, grad_next=grad)
    for standalone_grad, combine_grad, golden_grad in zip(
        standalone_grads, combine_grads, expected_grads[:3], strict=True
    ):
        assert torch.equal(_bytes(standalone_grad), _bytes(combine_grad))
        torch.testing.assert_close(
            standalone_grad.cpu(), golden_grad.to(standalone_grad.dtype), rtol=0, atol=0
        )


@hc_providers
def test_h2048_joint_vjp_and_split_cotangent_boundary(device, provider):
    residual = torch.ones((1, 4, 2048), dtype=torch.bfloat16, device=device)
    residual[..., 0] = 0
    pending = torch.zeros((1, 2048), dtype=torch.bfloat16, device=device)
    pending[..., 0] = 1
    alpha = torch.ones((1, 4), device=device)
    weight = torch.zeros((4, 2048), device=device)
    inputs = tuple(x.requires_grad_() for x in (residual, pending, alpha, weight))
    grad_next, grad_norm = torch.zeros_like(residual), torch.zeros_like(residual)
    grad_next[0, 0, 0], grad_next[0, 1, 0] = 1, -1
    grad_norm[0, 0, 0] = 0.003

    updated, normalized = hc_combine_norm(*inputs, provider=provider)
    joint = torch.autograd.grad(
        (updated, normalized), inputs, (grad_next, grad_norm), retain_graph=True
    )
    _, split_norm = hc_combine_norm(updated, None, None, weight, provider=provider)
    split = torch.autograd.grad((updated, split_norm), inputs, (grad_next, grad_norm))
    assert joint[1][0, 0].item() == 0.0030059814453125
    assert joint[2][0, 0].item() == 1.003004550933838
    assert split[1][0, 0].item() == 0
    assert split[2][0, 0].item() == 1


@hc_providers
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_h2048_canonical_dw_recovers_whole_batch(device, provider, weight_dtype, record_property):
    residual = torch.ones((4, 4, 2048), dtype=torch.bfloat16, device=device)
    pending = torch.zeros((4, 2048), dtype=torch.bfloat16, device=device)
    alpha = torch.ones((4, 4), device=device)
    weight = torch.zeros((4, 2048), dtype=weight_dtype, device=device, requires_grad=True)
    grad_norm = torch.tensor([2**27, 1, -(2**27), 1], dtype=torch.bfloat16, device=device)
    grad_norm = grad_norm[:, None, None].expand_as(residual)
    keys = torch.stack(
        (torch.zeros(4, device=device, dtype=torch.long), torch.arange(4, device=device)), dim=1
    )

    def run(index):
        _, norm = hc_combine_norm(
            residual[index], pending[index], alpha[index], weight, provider=provider
        )
        rounded, rstd, *_ = norm.grad_fn.saved_tensors
        rows = grad_norm[index].float() * (rounded.float() * rstd)
        (dw,) = torch.autograd.grad(norm, weight, grad_norm[index])
        return dw, rows

    def finish(rows):
        return reduce_rows_fp32(rows.view(-1, 4, 2048)).to(weight_dtype)

    whole, _ = run(slice(None))
    with canonical_backward_session() as session:
        chunks = (slice(2, 4), slice(0, 2))
        slots = [session.register("norm.weight", keys[index]) for index in chunks]
        (right, right_rows), (left, left_rows) = [run(index) for index in chunks]
        assert session.submit_rows("norm.weight", slots[0], right_rows, finish) is None
        canonical = session.submit_rows("norm.weight", slots[1], left_rows, finish)
        session.validate_complete()
    assert torch.count_nonzero(left + right).item() == 0
    assert torch.count_nonzero(whole).item() == whole.numel()
    assert canonical is not None
    assert torch.equal(_bytes(canonical), _bytes(whole))
    record_property("whole_dw", whole[0, 0].item())


def test_norm_folds_affine_in_fp32():
    residual = torch.ones(1, 4, 2048, dtype=torch.bfloat16)
    weight = torch.full((4, 2048), 2**-8, dtype=torch.bfloat16)
    _, normalized = hc_combine_norm(residual, None, None, weight, eps=1.0)
    torch.testing.assert_close(normalized, torch.full_like(residual, 0.7109375), rtol=0, atol=0)

    weight = torch.full((4, 2048), 0.10761654376983643, dtype=torch.float32)
    _, normalized = hc_combine_norm(residual, None, None, weight, eps=1.0)
    # The expanded form n + n*w hits a midpoint and rounds down to 0.78125.
    torch.testing.assert_close(normalized, torch.full_like(residual, 0.78515625), rtol=0, atol=0)

    weight = torch.full((4, 2048), 0.10761651396751404, dtype=torch.float32)
    _, normalized = hc_combine_norm(residual, None, None, weight, eps=1.0)
    _, golden, _ = hc_golden(residual, None, None, weight, eps=1.0)
    torch.testing.assert_close(normalized, torch.full_like(residual, 0.78515625), rtol=0, atol=0)
    torch.testing.assert_close(
        golden.bfloat16(), torch.full_like(residual, 0.78125), rtol=0, atol=0
    )


@hc_providers
def test_h2048_exact_folded_affine(device, provider, record_property):
    residual = torch.full((1, 4, 2048), 0.5, dtype=torch.bfloat16, device=device)
    pending = torch.full((1, 2048), 0.25, dtype=torch.bfloat16, device=device)
    alpha = torch.ones((1, 4), dtype=torch.float32, device=device)
    weight = torch.full((4, 2048), 0.1276041865348816, dtype=torch.float32, device=device)
    residual.requires_grad_()
    expected_next = torch.full_like(residual, 0.75)
    expected_norm = torch.full_like(residual, 0.84765625)
    # Exact squared mean + eps is 1. The expanded FP32 affine rounds one BF16 ULP lower.
    x = expected_next.float().cpu()
    expanded = (x + x * weight.cpu()).bfloat16()
    assert torch.equal(expanded, torch.full_like(expanded, 0.84375))

    for mode, args in (
        ("inject", (residual, pending, alpha)),
        ("norm_only", (expected_next.requires_grad_(), None, None)),
    ):
        updated, normalized = hc_combine_norm(*args, weight, eps=0.4375, provider=provider)
        _, rstd, *_ = normalized.grad_fn.saved_tensors
        assert torch.equal(_bytes(updated), _bytes(expected_next))
        assert torch.equal(_bytes(rstd), _bytes(torch.ones_like(rstd)))
        assert torch.equal(_bytes(normalized), _bytes(expected_norm))
        record_property(f"{mode}_folded_bf16", normalized[0, 0, 0].item())
    record_property("expanded_bf16", expanded[0, 0, 0].item())


def test_local_vjp_folds_weight_grad_in_token_order():
    residual = torch.ones(4, 4, 1, dtype=torch.bfloat16)
    weight = torch.zeros(4, 1, dtype=torch.float32, requires_grad=True)
    _, normalized = hc_combine_norm(residual, None, None, weight, eps=1.0)
    cotangent = torch.tensor([1e8, 1, -1e8, 1], dtype=torch.bfloat16).view(4, 1, 1)
    (dw,) = torch.autograd.grad(normalized, weight, cotangent.expand_as(normalized))
    torch.testing.assert_close(dw, torch.full_like(weight, 0.7071067690849304), rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 1, 17])
@pytest.mark.parametrize("inject", [False, True])
def test_h2048_strided_zero_and_near_zero(tokens, inject):
    hidden = 2048
    gen = torch.Generator().manual_seed(12)
    residual = torch.randn((tokens * 2, 4, hidden), generator=gen, dtype=torch.float32)
    residual = residual.bfloat16()[::2]
    residual[:, 0] = 0
    residual[:, 1] *= 1e-5
    weight = torch.randn((4, hidden), generator=gen, dtype=torch.float32).bfloat16() / 16
    pending = alpha = None
    if inject:
        pending = torch.randn((tokens * 2, hidden), generator=gen, dtype=torch.float32)
        pending = (pending * 1e-5).bfloat16()[::2]
        alpha = torch.rand((tokens * 2, 4), generator=gen, dtype=torch.float32)[::2]
    grad_next = torch.randn(residual.shape, generator=gen, dtype=torch.float32).bfloat16()
    grad_norm = torch.randn(residual.shape, generator=gen, dtype=torch.float32).bfloat16()
    expected_next, expected_norm, expected_grads = hc_golden(
        residual, pending, alpha, weight, grad_next=grad_next, grad_norm=grad_norm
    )

    args = residual, pending, alpha, weight
    inputs = tuple(x.requires_grad_() for x in args if x is not None)
    actual = hc_combine_norm(*args)
    grads = torch.autograd.grad(actual, inputs, (grad_next, grad_norm))
    torch.testing.assert_close(actual[0], expected_next, rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected_norm.bfloat16(), **_H2048_ROUNDED_NORM_ACCURACY)
    for grad, expected in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected.to(grad.dtype), **_H2048_CAST_VJP_ACCURACY)
    if tokens == 0:
        assert torch.count_nonzero(grads[-1]).item() == 0


@pytest.mark.parametrize("with_pending", [False, True])
def test_rejects_unpaired_pending_and_alpha(with_pending):
    residual = torch.zeros(1, 4, 2, dtype=torch.bfloat16)
    pending = torch.zeros(1, 2, dtype=torch.bfloat16) if with_pending else None
    alpha = None if with_pending else torch.zeros(1, 4, dtype=torch.float32)
    weight = torch.zeros(4, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="pending and alpha"):
        hc_combine_norm(residual, pending, alpha, weight)


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


@requires_hc_triton
@pytest.mark.parametrize("output_ids", [(0,), (1,), (0, 1)], ids=["dRnext", "dN", "both"])
@pytest.mark.parametrize(
    ("tokens", "inject", "layout"),
    [
        (0, True, "dense"),
        (0, False, "dense"),
        (1, True, "dense"),
        (1, False, "dense"),
        (17, True, "dense"),
        (33, True, "strided"),
        (33, True, "outer"),
        (17, True, "offset"),
        (17, True, "neg_view"),
    ],
)
def test_hc_fused_unfused_parity(tokens, inject, layout, output_ids, record_property):
    generator = torch.Generator().manual_seed(923)
    residual = torch.randn((tokens, 4, 2048), generator=generator)
    residual += torch.tensor([-1.0, 0.25, 0.75, 2.0]).view(1, 4, 1)
    pending = torch.randn((tokens, 2048), generator=generator)
    alpha = torch.tensor([0.671875 + 2**-12, 0.25, 1.125, 1.75]).repeat(tokens, 1)
    if inject and tokens:
        residual[0, 0, 0] = -1.0
        residual[0, 1, 1] = -1.5
        residual[0, 2, 2] = -0.5625
        pending[0, :3] = torch.tensor([1.5, 1.5, -0.5703125])
        alpha[0, 1:3] = torch.tensor([1.0 + 2**-23, 0.6484375])
    weight = torch.rand((4, 2048), generator=generator) / 4 - 0.125
    if not inject or layout == "strided":
        weight = weight.bfloat16()

    def on_device(x):
        if layout == "outer":
            storage = torch.empty((2 * x.shape[0], *x.shape[1:]), dtype=x.dtype, device="cuda")
            return storage[::2].copy_(x)
        if layout == "strided":
            storage = torch.empty((*x.shape[:-1], x.shape[-1] * 2), dtype=x.dtype, device="cuda")
            return storage[..., ::2].copy_(x)
        if layout == "offset":
            storage = torch.empty((x.numel() + 1,), dtype=x.dtype, device="cuda")
            return storage[1:].view_as(x).copy_(x)
        if layout == "neg_view":
            return torch._neg_view((-x).cuda())
        return x.cuda()

    args = (
        on_device(residual.bfloat16()).requires_grad_(),
        on_device(pending.bfloat16()).requires_grad_() if inject else None,
        on_device(alpha).requires_grad_() if inject else None,
        on_device(weight).requires_grad_(),
    )
    inputs = tuple(x for x in args if x is not None)
    cotangents = tuple(
        on_device(torch.randn(residual.shape, generator=generator).bfloat16()) for _ in range(2)
    )

    results = []
    for provider in ("unfused", "fused"):
        outputs = hc_combine_norm(*args, provider=provider)
        grads = torch.autograd.grad(
            tuple(outputs[i] for i in output_ids), inputs, tuple(cotangents[i] for i in output_ids)
        )
        results.append((*outputs, *grads))

    names = ("residual_next", "normalized", "dR", "du", "dalpha", "dw")
    if not inject:
        names = ("residual_next", "normalized", "dR", "dw")
    for name, unfused, fused in zip(names, *results, strict=True):
        assert fused.dtype == unfused.dtype
        assert fused.shape == unfused.shape
        mismatch = _bytes(fused) != _bytes(unfused)
        mismatch_count = torch.count_nonzero(mismatch).item()
        record_property(f"{name}_byte_mismatches", mismatch_count)
        assert mismatch_count == 0, f"{name}: {mismatch_count} differing bytes"

    expected_next, expected_norm, expected_grads = hc_golden(
        *args,
        grad_next=cotangents[0] if 0 in output_ids else None,
        grad_norm=cotangents[1] if 1 in output_ids else None,
    )
    actual_next, actual_norm, *actual_grads = results[1]
    assert torch.equal(_bytes(actual_next.cpu()), _bytes(expected_next))
    if inject and output_ids == (0, 1):
        residual_arg, pending_arg, alpha_arg, _ = args
        with torch.no_grad():
            standalone = hc._residual_update(residual_arg, pending_arg, alpha_arg, use_triton=True)
            x, u, a = residual_arg.float(), pending_arg[:, None].float(), alpha_arg[..., None]
            old = (x + a * u).bfloat16()
            native = torch.addcmul(x, a, u).bfloat16()
        assert torch.equal(_bytes(standalone), _bytes(actual_next))
        expected_gpu_bytes = _bytes(expected_next.cuda())
        for name, result in (("old_separate", old), ("native_addcmul", native)):
            mismatches = torch.count_nonzero(_bytes(result) != expected_gpu_bytes).item()
            record_property(f"{name}_residual_byte_mismatches", mismatches)
    for name, actual, expected in zip(
        names[1:], (actual_norm, *actual_grads), (expected_norm, *expected_grads), strict=True
    ):
        actual = actual.cpu().double()
        if actual.numel():
            record_property(f"{name}_golden_max_abs", (actual - expected).abs().max().item())
        torch.testing.assert_close(actual, expected, **_H2048_ACCURACY)


@requires_hc_triton
@pytest.mark.parametrize("provider", ["unfused", "fused"])
def test_hc_h2048_packed_split_and_repeat(provider):
    generator = torch.Generator().manual_seed(924)
    residual = torch.randn((33, 4, 2048), generator=generator).bfloat16().cuda()
    pending = torch.randn((33, 2048), generator=generator).bfloat16().cuda()
    alpha = torch.rand((33, 4), generator=generator).cuda()
    weight = (torch.randn((4, 2048), generator=generator) / 8).cuda().requires_grad_()
    positions = [1, 16, 32]
    cotangents = []
    for _ in range(2):
        dy = torch.zeros_like(residual)
        dy[positions] = (
            torch.randn((len(positions), 4, 2048), generator=generator).bfloat16().cuda()
        )
        cotangents.append(dy)

    def run(index):
        inputs = tuple(x[index].requires_grad_() for x in (residual, pending, alpha))
        outputs = hc_combine_norm(*inputs, weight, provider=provider)
        grads = torch.autograd.grad(
            outputs, (*inputs, weight), tuple(dy[index] for dy in cotangents)
        )
        return (*outputs, *grads)

    packed = run(slice(None))
    repeated = run(slice(None))
    split_rows = [run(slice(i, i + 1)) for i in positions]
    # Reconstruct dW in logical token order from per-token FP32 contributions.
    split_dw = torch.zeros_like(weight)
    for row in split_rows:
        split_dw = split_dw + row[-1]
    split = [torch.cat(rows) for rows in zip(*(row[:-1] for row in split_rows), strict=True)]

    for actual, expected in zip(packed, repeated, strict=True):
        assert torch.equal(_bytes(actual), _bytes(expected))
    for actual, expected in zip(packed[:-1], split, strict=True):
        assert torch.equal(_bytes(actual[positions]), _bytes(expected))
    assert torch.equal(_bytes(packed[-1]), _bytes(split_dw))
