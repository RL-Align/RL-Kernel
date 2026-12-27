# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan cross-attention affine LayerNorm, including logical-row parameter gradients."""

import math

import pytest
import torch

from rl_engine.backends.cuda.norm.affine_layernorm import affine_layernorm_cuda
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.norm.affine_layernorm import affine_layernorm_reference

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"
    ),
]


@pytest.fixture(params=["serial", "ordered", "blocked", "direct"])
def reduction(request):
    with torch.autocast("cuda", enabled=False):
        yield request.param


def _inputs(rows, width):
    generator = torch.Generator(device="cuda").manual_seed(rows + width)

    def sample(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    # Keep the row-local dx and the sums over rows near unit RMS.
    scale = math.sqrt(rows)
    x = sample(1, rows, width) / scale
    weight = 1 + 0.2 * sample(width)
    bias = 0.3 * sample(width)
    dy = sample(1, rows, width) / scale
    return tuple(t.bfloat16() for t in (x, weight, bias, dy))


def _run(op, inputs, eps, **kwargs):
    args = tuple(t.detach().requires_grad_() for t in inputs[:3])
    output = op(*args, eps=eps, **kwargs)
    return (output.detach(), *torch.autograd.grad(output, args, inputs[3]))


def _assert_bytes(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(dtype, gradient=False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class="reduction",
        dtype=dtype,
    )


def _check_accuracy(inputs, reduction, eps=1e-6):
    fp32 = tuple(t.float() for t in inputs)
    reference = _run(affine_layernorm_reference, fp32, eps)
    unrounded = _run(affine_layernorm_cuda, fp32, eps, reduction=reduction)
    actual = _run(affine_layernorm_cuda, inputs, eps, reduction=reduction)
    for i, (low, high, ref) in enumerate(zip(actual, unrounded, reference, strict=True)):
        assert low.dtype == torch.bfloat16 and high.dtype == ref.dtype == torch.float32
        for candidate in (low, high):
            limit = _limit(candidate.dtype, gradient=i > 0)
            torch.testing.assert_close(candidate.float(), ref, atol=limit.atol, rtol=limit.rtol)
        _assert_bytes(low, high.bfloat16())
    if reduction == "direct":
        for data, result in ((inputs, actual), (fp32, unrounded)):
            serial = _run(affine_layernorm_cuda, data, eps, reduction="serial")
            for a, b in zip(result, serial, strict=True):
                _assert_bytes(a, b)


@pytest.mark.parametrize("rows,width", [(32760, 1536), (2640, 3072), (17, 5120)])
def test_accuracy_and_rounding(rows, width, reduction):
    _check_accuracy(_inputs(rows, width), reduction)


@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_low_variance_and_bias(eps, reduction):
    x, weight, bias, dy = _inputs(1024, 1536)
    # Variance near Wan's epsilon makes a hard-coded or misplaced epsilon observable.
    x.div_(32)
    weight.div_(32)
    _check_accuracy((x, weight, bias, dy), reduction, eps)
    y = affine_layernorm_cuda(x, weight, bias, eps=eps, reduction=reduction)
    no_bias = affine_layernorm_reference(x, weight, torch.zeros_like(bias), eps)
    limit = _limit(y.dtype)
    assert not torch.allclose(y, no_bias, atol=limit.atol, rtol=limit.rtol)


def test_centered_variance(reduction):
    x, weight, bias, dy = _inputs(64, 1536)
    # Exactly representable in BF16. E[x²] - E[x]² loses precision near 64².
    x.fill_(64)
    x[..., 0] += 0.5
    x[..., 1] -= 0.5
    values = x.float()
    wrong = values.square().mean(-1) - values.mean(-1).square()
    assert not torch.allclose(wrong, (values - 64).square().mean(-1))
    _check_accuracy((x, weight, bias, dy), reduction)


def _rebatch(inputs, order, chunk, reduction, keys=None):
    x, weight, bias, dy = inputs
    rows = x.index_select(0, order).requires_grad_()
    weight = weight.detach().requires_grad_()
    bias = bias.detach().requires_grad_()
    if keys is None:
        keys = torch.stack((order // 257, order % 257), dim=1)
    else:
        keys = keys.index_select(0, order)
    grads = dy.index_select(0, order).split(chunk)
    with canonical_backward_session() as session:
        # Register every use of the same two parameters before starting backward.
        outputs = [
            affine_layernorm_cuda(
                part,
                weight,
                bias,
                eps=1e-6,
                reduction=reduction,
                logical_keys=ids,
                parameter_id="wan.norm2",
            )
            for part, ids in zip(rows.split(chunk), keys.split(chunk), strict=True)
        ]
        dx, dw, db = torch.autograd.grad(outputs, (rows, weight, bias), grads)
        session.validate_complete()
    inverse = order.argsort()
    return torch.cat(outputs).detach()[inverse], dx[inverse], dw, db


@pytest.mark.parametrize("width", [1536, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logical_row_order(width, dtype, reduction):
    # Misalign micro-batch boundaries with fixed reduction tiles.
    count = 3 * 257
    inputs = tuple(t.squeeze(0).to(dtype) for t in _inputs(count, width))
    baseline = "serial" if reduction == "direct" else reduction
    expected = _run(affine_layernorm_cuda, inputs, 1e-6, reduction=baseline)
    generator = torch.Generator(device="cuda").manual_seed(width)
    shuffled = torch.randperm(count, generator=generator, device="cuda")
    for order, chunk in [(torch.arange(count, device="cuda"), 257), (shuffled, 113)]:
        actual = _rebatch(inputs, order, chunk, reduction)
        for result, ref in zip(actual, expected, strict=True):
            _assert_bytes(result, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("all_padding", [False, True])
def test_direct_padding(dtype, all_padding):
    # Padding participates in y and dx, but never contributes to the parameter gradients.
    count = 273
    inputs = tuple(t.squeeze(0).to(dtype) for t in _inputs(count, 257))
    x, weight, bias, dy = inputs
    ids = torch.arange(count, device="cuda", dtype=torch.int32)
    keys = torch.stack((ids // 91, (ids // 7) % 13, ids % 7), dim=1)
    stride = 1 if all_padding else 5
    keys[::stride, 0] = -1
    generator = torch.Generator(device="cuda").manual_seed(5)
    order = torch.randperm(count, generator=generator, device="cuda")
    actual = _rebatch(inputs, order, 37, "direct", keys)
    y, dx, _, _ = _run(affine_layernorm_cuda, inputs, 1e-6, reduction="serial")
    if all_padding:
        dw, db = torch.zeros_like(weight), torch.zeros_like(bias)
    else:
        valid = keys[:, 0] >= 0
        active = x[valid], weight, bias, dy[valid]
        _, _, dw, db = _run(affine_layernorm_cuda, active, 1e-6, reduction="serial")
    for a, b in zip(actual, (y, dx, dw, db), strict=True):
        _assert_bytes(a, b)


def test_parameter_gradients_round_once(reduction):
    # Normalized values are exactly ±1. Both dweight and dbias lose the small
    # increments if each two-row micro-batch is rounded independently.
    x, weight, bias, dy = _inputs(4, 1536)
    x, dy = x.squeeze(0), dy.squeeze(0)
    x.fill_(8)
    x[:, 1::2] = -8
    dy.fill_(1)
    dy[2] = -1
    dy[1::2] = 2**-10
    inputs = x, weight, bias, dy
    order = torch.arange(4, device="cuda")
    _, _, dw, db = _rebatch(inputs, order, 2, reduction)
    expected = torch.full_like(weight, 2**-9)
    _assert_bytes(db, expected)
    _assert_bytes(dw, expected * x[0].sign())
    halves = [
        _run(affine_layernorm_cuda, (a, weight, bias, b), 1e-6, reduction=reduction)
        for a, b in zip(x.chunk(2), dy.chunk(2), strict=True)
    ]
    for index, grad in ((2, dw), (3, db)):
        assert not torch.equal(halves[0][index] + halves[1][index], grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tile_boundary_rounding(dtype):
    # Serial computes (1 - 1) + d. The second tile rounds -1 + d to -1.
    # Rebatching must preserve the chosen tree, including this difference.
    x = torch.full((258, 1536), 8.0, device="cuda", dtype=dtype)
    x[:, 1::2] = -8
    weight = torch.ones_like(x[0])
    bias = torch.zeros_like(weight)
    dy = torch.zeros_like(x)
    dy[0], dy[256], dy[257] = 1, -1, 2**-26
    inputs = x, weight, bias, dy
    serial = _run(affine_layernorm_cuda, inputs, 1e-6, reduction="serial")
    blocked = _run(affine_layernorm_cuda, inputs, 1e-6, reduction="blocked")
    for mode in ("ordered", "direct"):
        result = _run(affine_layernorm_cuda, inputs, 1e-6, reduction=mode)
        for a, b in zip(result, serial, strict=True):
            _assert_bytes(a, b)
    _assert_bytes(blocked[0], serial[0])
    _assert_bytes(blocked[1], serial[1])
    _assert_bytes(serial[2], x[0].sign() * 2**-26)
    _assert_bytes(serial[3], torch.full_like(weight, 2**-26))
    for grad in blocked[2:]:
        _assert_bytes(grad, torch.zeros_like(weight))
    shuffled = torch.arange(257, -1, -1, device="cuda")
    for actual, expected in zip(_rebatch(inputs, shuffled, 97, "blocked"), blocked, strict=True):
        _assert_bytes(actual, expected)


@pytest.mark.parametrize("width", [1, 257, 1537])
def test_noncontiguous_and_tail(width, reduction):
    x, w, b, dy = _inputs(273, width * 2)
    _check_accuracy((x[..., ::2], w[::2], b[::2], dy[..., ::2]), reduction)


def test_mixed_reducers_rejected():
    x, w, b, _ = _inputs(2, 1536)
    w.requires_grad_()
    keys = torch.tensor([[0, 0], [0, 1]], device="cuda")
    with canonical_backward_session():
        affine_layernorm_cuda(x, w, b, logical_keys=keys, parameter_id="norm")
        with pytest.raises(ValueError, match="mixed reduction profiles"):
            affine_layernorm_cuda(
                x, w, b, reduction="blocked", logical_keys=keys + 1, parameter_id="norm"
            )


def test_frozen_parameters():
    inputs = _inputs(259, 1536)
    x, w, b, dy = inputs
    expected = _run(affine_layernorm_cuda, inputs, 1e-6, reduction="serial")
    x.requires_grad_()
    y = affine_layernorm_cuda(x, w, b)
    (dx,) = torch.autograd.grad(y, (x,), dy)
    _assert_bytes(y, expected[0])
    _assert_bytes(dx, expected[1])


@pytest.mark.parametrize("rows", [185, 186, 187, 372, 373])
def test_direct_buffer_drain(rows):
    # Exercise an exact tile, both phases of the ping-pong buffer and a one-row tail.
    inputs = tuple(t.squeeze(0) for t in _inputs(rows, 17))
    serial = _run(affine_layernorm_cuda, inputs, 1e-6, reduction="serial")
    order = torch.arange(rows - 1, -1, -1, device="cuda")
    for actual in (
        _run(affine_layernorm_cuda, inputs, 1e-6, reduction="direct"),
        _rebatch(inputs, order, 93, "direct"),
    ):
        for a, b in zip(actual, serial, strict=True):
            _assert_bytes(a, b)


def test_direct_multistream_microbatches():
    data = tuple(t.squeeze(0) for t in _inputs(373, 257))
    expected = _run(affine_layernorm_cuda, data, 1e-6, reduction="serial")
    x, w, b = (t.detach().requires_grad_() for t in data[:3])
    keys = torch.arange(len(x), device="cuda")
    keys = torch.stack([keys // 7, keys % 7], dim=1)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    with canonical_backward_session() as session:
        ys = []
        for part, ids, stream in zip(x.chunk(2), keys.chunk(2), streams, strict=True):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                ys.append(affine_layernorm_cuda(part, w, b, logical_keys=ids, parameter_id="norm"))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        grads = torch.autograd.grad(ys, (x, w, b), data[3].chunk(2))
        session.validate_complete()
    for a, ref in zip((torch.cat(ys), *grads), expected, strict=True):
        _assert_bytes(a, ref)
