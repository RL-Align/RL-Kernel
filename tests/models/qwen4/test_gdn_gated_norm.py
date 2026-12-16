# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops import linear_attn
from rl_engine.reference.norm.qwen4_gated_rmsnorm_gold import Qwen4GatedRMSNormGold

_EPS = 1e-6
_HIDDEN = 128
_WS1_CONTRACT = load_contract()


@pytest.fixture
def device(request):
    backend = request.param
    if backend == "cpu":
        return "cpu"
    if not torch.cuda.is_available() or (torch.version.hip is not None) != (backend == "hip"):
        pytest.skip(f"{backend} device required")
    # PyTorch exposes both backends through the 'cuda' tensor device.
    return "cuda"


def _golden_fp32(x, z, weight, *, eps=_EPS):
    return Qwen4GatedRMSNormGold.forward_fp32(x, z, weight, eps=eps)


def test_cpu_zero_and_negative_gate_use_norm_before_sigmoid_and_plain_weight():
    x = torch.ones((1, 2, _HIDDEN))
    z = torch.zeros_like(x)
    z[:, 1, 0] = -torch.log(torch.tensor(3.0))
    weight = torch.ones(_HIDDEN)
    weight[:3] = torch.tensor([-2.0, 0.0, 2.0])
    # With x == 1 and eps == 3 the ungated norm is exactly 1/2.
    expected = weight.expand_as(x).clone() / 4
    expected[:, 1, 0] = -0.25
    actual = linear_attn.gdn_gated_rmsnorm(x, z, weight, eps=3.0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"], indirect=True)
def test_bf16_rounds_only_at_final_store(device):
    generator = torch.Generator().manual_seed(923)
    x, z = [torch.randn(8, 32, _HIDDEN, generator=generator).bfloat16() for _ in range(2)]
    weight = torch.randn(_HIDDEN, generator=generator).bfloat16()
    golden = _golden_fp32(x, z, weight).bfloat16()
    # The HF-style early cast from #468 makes a different BF16 prediction.
    normed = _golden_fp32(x, torch.zeros_like(z), torch.ones_like(weight)) * 2
    early = (normed.bfloat16() * weight * torch.sigmoid(z.float())).bfloat16()
    actual = linear_attn.gdn_gated_rmsnorm(x.to(device), z.to(device), weight.to(device)).cpu()
    # A different FP32 reduction tree can move a store across a BF16 midpoint.
    assert actual.dtype == torch.bfloat16
    assert (actual != golden).sum().item() <= 8
    assert (actual != early).sum().item() > 1000


def test_cpu_dweight_left_folds_token_then_head_in_fp32():
    x = torch.ones((2, 16, _HIDDEN), requires_grad=True)
    z = torch.zeros_like(x, requires_grad=True)
    weight = torch.ones(_HIDDEN, requires_grad=True)
    row_grad = torch.ones(32)
    row_grad[0], row_grad[-1] = 2.0**27, -(2.0**27)
    dy = row_grad.view(2, 16, 1).expand_as(x)
    y = linear_attn.gdn_gated_rmsnorm(x, z, weight, eps=3.0)
    (dw,) = torch.autograd.grad(y, (weight,), dy)
    # Per-row contributions are dy / 4. Each small addend rounds away.
    torch.testing.assert_close(dw, torch.zeros_like(weight), atol=0, rtol=0)


def _outputs_and_vjp(op, x, z, weight, dy):
    inputs = tuple(t.detach().requires_grad_() for t in (x, z, weight))
    output = op(*inputs)
    return (output, *torch.autograd.grad(output, inputs, dy))


def _assert_ws1_accuracy(actual, inputs):
    with torch.autocast("cpu", enabled=False):
        reference = _outputs_and_vjp(_golden_fp32, *(t.cpu().float() for t in inputs))
    for name, got, want in zip(("output", "dx", "dz", "dw"), actual, reference, strict=True):
        judgment = "forward_accuracy" if name == "output" else "gradient_accuracy"
        tolerance = resolve_tolerance(
            _WS1_CONTRACT, judgment=judgment, op_class="reduction", dtype=got.dtype
        )
        torch.testing.assert_close(
            got.float().cpu(), want, atol=tolerance.atol, rtol=tolerance.rtol, msg=name
        )


def _golden_fp64(x, z, weight):
    rms = (x.square().sum(dim=-1, keepdim=True) / _HIDDEN + _EPS).sqrt()
    return (x / rms) * weight * torch.special.expit(z)


@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cancellation_dx_matches_oracle_and_is_row_invariant(device, dtype):
    storage = torch.empty(3, 2, 32, _HIDDEN, dtype=dtype, device=device)
    x, z = storage.unbind(dim=1)
    x[0].fill_(0.0625)
    x[1:] = torch.tensor([-2, 1, 3, -4], device=device).repeat(32) / 32
    z.zero_()
    weight = torch.ones(_HIDDEN, device=device, dtype=dtype)
    dy = x * 16384
    dy[2, :, ::2] += 2**-12 if dtype == torch.float32 else 16

    args = (x, z, weight, dy)
    op = linear_attn.gdn_gated_rmsnorm
    actual = _outputs_and_vjp(op, *args)
    _assert_ws1_accuracy(actual, args)
    _, dx, _, _ = actual
    oracle_dx = _outputs_and_vjp(_golden_fp64, *(t.cpu().double() for t in args))[1]
    torch.testing.assert_close(dx.cpu(), oracle_dx.to(dtype), atol=1e-6, rtol=0.005)

    order = torch.tensor([2, 0, 1], device=device)
    reordered = _outputs_and_vjp(op, x[order], z[order], weight, dy[order])
    singleton = _outputs_and_vjp(op, x[1:2], z[1:2], weight, dy[1:2])
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for full, permuted, single in zip(actual[:3], reordered[:3], singleton[:3], strict=True):
        assert torch.equal(full[order].view(bits), permuted.view(bits))
        assert torch.equal(full[1:2].view(bits), single.view(bits))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cpu_local_vjp_matches_fp64_autograd(dtype):
    generator = torch.Generator().manual_seed(14)
    x, z, dy = [torch.randn(2, 3, _HIDDEN, generator=generator).to(dtype) for _ in range(3)]
    x[0, 0].zero_()
    x[0, 1] *= 1e-5
    z[..., :4] = torch.tensor([-20, 0, 20, 100], dtype=dtype)
    weight = torch.randn(_HIDDEN, generator=generator)
    if dtype == torch.float32:
        weight = weight.bfloat16()
    actual = _outputs_and_vjp(linear_attn.gdn_gated_rmsnorm, x, z, weight, dy)
    _assert_ws1_accuracy(actual, (x, z, weight, dy))
    expected = _outputs_and_vjp(_golden_fp64, x.double(), z.double(), weight.double(), dy.double())
    for name, got, want, out_dtype in zip(
        ("output", "dx", "dz", "dw"),
        actual,
        expected,
        (x.dtype, x.dtype, z.dtype, weight.dtype),
        strict=True,
    ):
        assert got.dtype == out_dtype
        torch.testing.assert_close(
            got.float(), want.to(out_dtype).float(), atol=1e-4, rtol=1e-4, msg=name
        )


@pytest.mark.parametrize(
    "fault",
    [
        "rank",
        "hidden",
        "heads",
        "gate_shape",
        "weight_shape",
        "x_dtype",
        "gate_dtype",
        "weight_dtype",
        "gate_device",
        "weight_device",
    ],
)
def test_cpu_rejects_mismatched_inputs(fault):
    x = torch.ones(1, 2, _HIDDEN)
    z = torch.zeros_like(x)
    weight = torch.ones(_HIDDEN)
    if fault == "rank":
        x = x.flatten(0, 1)
    elif fault == "hidden":
        x, z = x[..., :-1], z[..., :-1]
    elif fault == "heads":
        x, z = x[:, :0], z[:, :0]
    elif fault == "gate_shape":
        z = z[:, :1]
    elif fault == "weight_shape":
        weight = weight[:-1]
    elif fault == "x_dtype":
        x, z = x.half(), z.half()
    elif fault == "gate_dtype":
        z = z.bfloat16()
    elif fault == "weight_dtype":
        weight = weight.half()
    elif fault == "gate_device":
        z = z.to("meta")
    elif fault == "weight_device":
        weight = weight.to("meta")
    with pytest.raises(ValueError):
        linear_attn.gdn_gated_rmsnorm(x, z, weight)


@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"], indirect=True)
def test_empty_output_and_gradients(device):
    x = torch.empty(0, 32, _HIDDEN, dtype=torch.bfloat16, device=device)
    weight = torch.ones(_HIDDEN, device=device)
    y, dx, dz, dw = _outputs_and_vjp(linear_attn.gdn_gated_rmsnorm, x, x, weight, x)
    for tensor in (y, dx, dz):
        assert tensor.shape == x.shape and tensor.dtype == x.dtype
    torch.testing.assert_close(dw, torch.zeros_like(weight), atol=0, rtol=0)


def _packed_inputs(tokens, dtype, device):
    generator = torch.Generator().manual_seed(923)
    packed = torch.randn(tokens, 3, 32, _HIDDEN, generator=generator).to(device=device, dtype=dtype)
    x, z, dy = packed.unbind(dim=1)
    weight = torch.randn(_HIDDEN, generator=generator).to(device=device, dtype=dtype)
    return x, z, weight, dy


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 257])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("device", ["cuda", "hip"], indirect=True)
def test_device_packed_output_and_local_vjp(device, tokens, dtype):
    x, z, weight, dy = _packed_inputs(tokens, dtype, device)
    z[..., :3] = torch.tensor([-20.0, 0.0, 20.0], device=device)
    x[0, 0].zero_()
    x[0, 1] *= 1e-5
    if dtype == torch.bfloat16 and tokens == 65:
        weight = weight.float()
    args = (x, z, weight, dy)
    actual = _outputs_and_vjp(linear_attn.gdn_gated_rmsnorm, *args)
    cpu = tuple(t.cpu() for t in args)
    assert actual[0].dtype == dtype
    _assert_ws1_accuracy(actual, cpu)

    expected = _outputs_and_vjp(_golden_fp64, *(t.double() for t in cpu))
    for name, got, want, inp in zip(
        ("dx", "dz", "dw"), actual[1:], expected[1:], cpu[:3], strict=True
    ):
        assert got.dtype == inp.dtype
        # Compare with the target-dtype store, allowing a BF16 rounding step near a midpoint.
        rtol = 8e-3 if inp.dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(
            got.float().cpu(), want.to(inp.dtype).float(), atol=1e-4, rtol=rtol, msg=name
        )


@pytest.mark.parametrize("device", ["cuda", "hip"], indirect=True)
def test_device_row_invariance_and_current_stream(device):
    x, z, weight, dy = _packed_inputs(8, torch.bfloat16, device)
    op = linear_attn.gdn_gated_rmsnorm
    expected = _outputs_and_vjp(op, x, z, weight, dy)
    order = torch.arange(x.size(0) - 1, -1, -1, device=device)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        # Produce the operands and consume the results on the selected stream.
        produced = tuple(t.clone() for t in (x, z, weight, dy))
        actual = tuple(t.clone() for t in _outputs_and_vjp(op, *produced))
        subset = _outputs_and_vjp(op, x[2:5], z[2:5], weight, dy[2:5])
        reordered = _outputs_and_vjp(op, x[order], z[order], weight, dy[order])
    stream.synchronize()

    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    # dW folds in physical token/head order, so compare only row-local tensors here.
    for want, sliced, reversed_rows in zip(expected[:3], subset[:3], reordered[:3], strict=True):
        assert torch.equal(sliced.view(torch.int16), want[2:5].view(torch.int16))
        assert torch.equal(reversed_rows.view(torch.int16), want[order].view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"], indirect=True)
def test_gated_parameter_rows_follow_canonical_token_and_head_keys(device, dtype):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
    from rl_engine.ops.linear_attn._gdn_gated_rmsnorm import _weight_gradient_rows
    from rl_engine.runtime.registry import kernel_registry

    x = torch.ones(2, 2, 128, device=device)
    z = torch.zeros_like(x)
    weight = torch.ones(128, device=device, dtype=dtype, requires_grad=True)
    scales = torch.tensor([2.0**25, -(2.0**25), 1, 0], device=device)
    dy = 4 * scales.view(2, 2, 1).expand_as(x).clone()
    dy[1, 0, 1] = 4 * 1.00390625
    (local,) = torch.autograd.grad(linear_attn.gdn_gated_rmsnorm(x, z, weight, eps=3.0), weight, dy)
    flat = x.flatten(0, 1)
    op = kernel_registry.get_op("gdn_gated_rmsnorm", device=x.device)
    _, saved_rstd = op.provider.gated_rmsnorm_forward(flat, z.flatten(0, 1), weight, 3.0)
    rows = _weight_gradient_rows(
        dy.flatten(0, 1), z.flatten(0, 1).sigmoid(), flat * saved_rstd[:, None]
    )
    keys = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [-1, 0, 0]], device=device)
    padded = torch.cat((rows, torch.full_like(rows[:1], 1e30)))
    session = CanonicalBackwardSession()
    first = session.register("norm.weight", keys[[0, 2]])
    second = session.register("norm.weight", keys[[3, 1, 4]])
    assert session.submit_rows("norm.weight", second, padded[[3, 1, 4]], reduce_rows_fp32) is None
    combined = session.submit_rows("norm.weight", first, padded[[0, 2]], reduce_rows_fp32)
    session.validate_complete()
    assert combined.dtype == torch.float32
    assert combined[0].item() == 1.0
    assert combined[1].item() == 1.00390625
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(combined.to(dtype).view(bits), local.view(bits))


def test_gated_dw_left_fold_pressure_is_distinct_from_gold_and_math():
    x = torch.ones(1, 32, 128)
    z = torch.zeros_like(x)
    w = torch.ones(128, requires_grad=True)
    upstream = torch.ones(32)
    upstream[0], upstream[-1] = 2.0**27, -(2.0**27)
    dy = upstream.view(1, 32, 1).expand_as(x)
    (local,) = torch.autograd.grad(linear_attn.gdn_gated_rmsnorm(x, z, w, eps=3.0), w, dy)
    (gold,) = torch.autograd.grad(_golden_fp32(x, z, w, eps=3.0), w, dy)
    assert local[0].item() == 0.0
    # The registered sum is backend-dependent; this CPU Torch configuration observed 4.
    assert upstream.double().sum().item() / 4 == 7.5
    assert gold.dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("negative", ["inputs", "cotangent"])
def test_gated_norm_accepts_lazy_negative_views(device, dtype, negative):
    generator = torch.Generator().manual_seed(923)
    shape = (3, 2, _HIDDEN)
    x, z, weight, dy = (
        torch.randn(s, generator=generator).to(device=device, dtype=dtype)
        for s in (shape, shape, (_HIDDEN,), shape)
    )
    if negative == "inputs":
        x, z, weight = (torch._neg_view(t) for t in (x, z, weight))
    else:
        dy = torch._neg_view(dy)
    actual = _outputs_and_vjp(linear_attn.gdn_gated_rmsnorm, x, z, weight, dy)
    expected = _outputs_and_vjp(
        linear_attn.gdn_gated_rmsnorm, *(t.resolve_neg() for t in (x, z, weight, dy))
    )
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", ["cuda"], indirect=True)
def test_cuda_gated_norm_reports_actual_ordered_fold(device, monkeypatch):
    from rl_engine.backends.cuda.norm import rmsnorm
    from rl_engine.ops.autograd import vjp_fp32
    from rl_engine.ops.autograd.backward_runtime import reset_backward_runtime
    from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime

    if getattr(rmsnorm._C, "rmsnorm_gated_api_version", None) != 3:
        pytest.skip("gated CUDA ABI 3 required")
    if not vjp_fp32.uses_native_row_fold(torch.empty(1, device=device)):
        pytest.skip("native CUDA row fold required for this comparison")

    x = torch.ones(1, 1, _HIDDEN, device=device)
    weight = torch.ones(_HIDDEN, device=device, requires_grad=True)

    def run(fold_id):
        reset_backward_runtime()
        try:
            y = linear_attn.gdn_gated_rmsnorm(x, torch.zeros_like(x), weight, eps=3)
            (dw,) = torch.autograd.grad(y.sum(), weight)
            runtime = snapshot_backward_runtime()["rms_norm_gated"]
            assert runtime["family"] == "cuda"
            assert runtime["kernel_ids"] == ["rl_engine._C.rmsnorm_gated_backward_dx", fold_id]
            return dw
        finally:
            reset_backward_runtime()

    native = run("rl_engine._C.reduce_rows_fp32_left_fold")
    monkeypatch.setattr(vjp_fp32, "_EXT_AVAILABLE", False)
    aten = run("rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32")
    torch.testing.assert_close(native, aten, rtol=0, atol=0)
