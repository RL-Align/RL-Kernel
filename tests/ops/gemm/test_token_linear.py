# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cosmos3-Edge and LingBot-VLA 2.0 projections, adapted from @daii-0818's Wan tests (#1364)."""

from functools import reduce
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rl_engine.backends.cuda.gemm.token_linear import _bf16_launcher, _gemm, token_linear
from rl_engine.backends.shared.triton.gemm.token_linear import _row_start
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.gemm.token_linear import token_linear_reference_fp32

pytestmark = pytest.mark.ws1
CONTRACT = load_contract()

# (K, N, bias) of the LingBot-VLA 2.0 projections, from the checkpoint at revision 04518557;
# the three value head entries are from RFC row 20 (the checkpoint has no value head).
LINGBOT_LAYERS = [
    (1536, 1024, True),
    *[(1024, 3072, True), (1024, 1024, True), (1024, 4096, True), (4096, 1024, True)],
    *[(4096, 4096, True), (4096, 2560, True)],
    *[(2560, 4096, False), (2560, 1024, False), (2560, 9728, False), (4096, 2560, False)],
    (9728, 2560, False),
    *[(768, 4096, True), (768, 1024, True), (768, 768, True)],
    *[(4096, 768, False), (768, 704, False), (704, 768, False)],
    *[(55, 768, True), (768, 55, True), (1536, 768, True), (5120, 2560, True)],
    *[(2615, 512, True), (512, 128, True), (128, 1, True)],
]


@pytest.fixture(params=["triton", "quack"])
def backend(request):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")
    if request.param == "quack":
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            pytest.skip("Quack requires SM90 or SM100")
        pytest.importorskip("quack")
    return request.param


def _same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _check(actual, reference, judgment):
    limit = resolve_tolerance(CONTRACT, judgment=judgment, op_class="reduction", dtype=actual.dtype)
    torch.testing.assert_close(actual.double(), reference, atol=limit.atol, rtol=limit.rtol)


def test_rounding_and_input_contract():
    x = torch.tensor([[1 + 1 / 128]], dtype=torch.bfloat16)
    bias = torch.tensor([1 / 256], dtype=torch.bfloat16)
    ref = token_linear_reference_fp32(x, x, bias)
    assert ref.dtype == torch.float32
    assert ref.bfloat16().item() == 1.0234375
    assert (F.linear(x, x) + bias).item() == 1.015625
    with pytest.raises(ValueError, match="bias"):
        token_linear(x, x, bias.expand(2))
    with pytest.raises(TypeError, match="bfloat16"):
        token_linear(x.float(), x)
    with pytest.raises(ValueError, match="CUDA"):
        token_linear(x, x)
    with pytest.raises(ValueError, match="token_linear.*fixed_tile"):
        token_linear(x, x, backend="quack", fixed_tile=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_precision(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    gen = torch.Generator(device=device).manual_seed(1476)
    opts = dict(device=device, dtype=torch.bfloat16, requires_grad=True, generator=gen)
    x = torch.randn(128, 192, **opts)
    w = torch.randn(256, 192, **opts)
    dy = torch.randn(128, 256, device=device, generator=gen)

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        gold = F.linear(x.float(), w.float())
        expected = torch.autograd.grad(gold, (x, w), dy)
        torch.set_float32_matmul_precision("medium")
        y = token_linear_reference_fp32(x, w)
        _same_bits(y, gold)
        for actual, ref in zip(torch.autograd.grad(y, (x, w), dy), expected, strict=True):
            _same_bits(actual, ref)
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize(
    ("m", "k", "n", "bias_dtype"),
    [
        (256, 192, 2048, torch.bfloat16),
        (390, 2048, 192, torch.float32),
        (2730, 2048, 9216, None),
        (3264, 768, 4096, torch.bfloat16),
        (3264, 4096, 768, None),
        (64, 1536, 768, torch.bfloat16),
        (4576, 9728, 2560, None),
        (768, 1024, 3072, torch.bfloat16),
        (64, 128, 1, torch.bfloat16),
    ],
)
def test_projection_and_gradients(backend, m, k, n, bias_dtype):
    from rl_engine.backends.shared.triton.gemm.token_linear import bias_gradient

    gen = torch.Generator(device="cuda").manual_seed(m)

    def draw(rows, cols, scale):
        return (torch.randn(rows, cols, device="cuda", generator=gen) * scale).bfloat16()

    # Balance all three GEMMs so that even the weight gradient has RMS near one.
    x = draw(m, k, (n / (m * k)) ** 0.25)
    w = draw(n, k, (m / (n * k)) ** 0.25)
    dy = torch.randn(m, n, device="cuda", generator=gen) * (k / (m * n)) ** 0.25
    inputs = [x, w]
    if bias_dtype is not None:
        inputs.append(torch.randn(n, device="cuda", generator=gen, dtype=bias_dtype))
    for t in inputs:
        t.requires_grad_()
    if backend == "quack" and n == 1:
        with pytest.raises(ValueError, match="output row stride.*N=1 "):
            token_linear(*inputs, backend=backend, out_dtype=torch.float32)
        return
    ref_inputs = [t.detach().double().requires_grad_() for t in inputs]
    ref = F.linear(*ref_inputs)
    pre = token_linear(*inputs, backend=backend, out_dtype=torch.float32)
    _check(pre, ref, "forward_accuracy")
    for dtype in (torch.bfloat16, torch.float32):
        grad = dy.to(dtype)
        y = pre
        if dtype == torch.bfloat16:
            y = token_linear(*inputs, backend=backend)
            _check(y, ref, "forward_accuracy")
            _same_bits(y, pre.bfloat16())
        grads = torch.autograd.grad(y, inputs, grad)
        expected = torch.autograd.grad(ref, ref_inputs, grad.double(), retain_graph=True)

        # Check the FP32 accumulators too. BF16 can hide a wrong backward kernel.
        route = backend if dtype == torch.bfloat16 else "triton"
        accum = [
            _gemm(grad, w.detach(), None, torch.float32, route),
            _gemm(grad.t(), x.detach(), None, torch.float32, route),
        ]
        if bias_dtype is not None:
            accum.append(bias_gradient(grad, torch.float32))
        for result, raw, gold in zip(grads, accum, expected, strict=True):
            _check(result, gold, "gradient_accuracy")
            _check(raw, gold, "gradient_accuracy")
            _same_bits(result, raw.to(result.dtype))


@pytest.mark.parametrize("shape", [(70_000, 128), (2, 7, 2048), (2, 4, 3, 2048)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_large_and_strided_rows(backend, shape, with_bias):
    # Keep the tall case narrow so the FP64 oracle fits on smaller GPUs.
    gen = torch.Generator(device="cuda").manual_seed(1476)
    width = shape[-1]

    def draw(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16, generator=gen)

    if len(shape) == 3:
        x = draw(shape[0], 2 * shape[1], width)[:, ::2]
    elif len(shape) == 4:
        x = draw(shape[0], shape[2], shape[1], width).transpose(1, 2)
    else:
        x = draw(*shape)
    if len(shape) > 2:
        assert not x.is_contiguous()

    # Balance the three products while preserving the input strides.
    scale = (x.numel() // width) ** 0.25
    inputs = [x.div_(scale), draw(width, width) * (scale / width**0.5)]
    if with_bias:
        inputs.append(draw(width))
    for t in inputs:
        t.requires_grad_()
    dy = draw(*shape) / scale

    def run():
        y = token_linear(*inputs, backend=backend)
        return y.detach(), *torch.autograd.grad(y, inputs, dy)

    ref_inputs = [t.detach().double().requires_grad_() for t in inputs]
    ref = F.linear(*ref_inputs)
    gold = (ref, *torch.autograd.grad(ref, ref_inputs, dy.double()))
    for i, (actual, repeat, expected) in enumerate(zip(run(), run(), gold, strict=True)):
        _same_bits(actual, repeat)
        _check(actual, expected, "forward_accuracy" if i == 0 else "gradient_accuracy")


def test_bias_rounding_and_reduction_order(backend):
    x = torch.zeros(260, 192, dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1 + 1 / 128
    w = x[:1].repeat(2048, 1)
    bias = x.new_full((2048,), 1 / 256, requires_grad=True)
    if backend == "quack":
        with pytest.raises(ValueError, match="output row stride.*N=193"):
            token_linear(x, w[:193], backend=backend)
    result = token_linear(x, w, bias, backend=backend)
    _same_bits(result, torch.full_like(result, 1.0234375))

    # Both 256-row groups leave one epsilon. A pairwise tree or one long sum differs.
    eps = 2**-26
    dy = x.new_zeros(260)
    dy[:4] = x.new_tensor([1, eps, -1, eps])
    dy[256:] = dy[:4]
    (db,) = torch.autograd.grad(result, bias, dy[:, None].expand_as(result))
    _same_bits(db, torch.full_like(db, 2 * eps))


@pytest.mark.parametrize("backend", ["quack"], indirect=True)
def test_quack_padded_k_backward_contract(backend):
    x = torch.ones(16, 200, device="cuda", dtype=torch.bfloat16)[:, :193]
    w = x.new_ones((64, 200))[:, :193]
    for a, b in ((x.detach().requires_grad_(), w), (x, w.detach().requires_grad_())):
        with pytest.raises(ValueError, match="backward.*K=193"):
            token_linear(a, b, backend=backend)

    bias = x.new_zeros(64, requires_grad=True)
    y = token_linear(x, w, bias, backend=backend)
    (db,) = torch.autograd.grad(y.sum(), bias)
    _same_bits(db, torch.full_like(bias, 16))

    x.requires_grad_()
    with torch.no_grad():
        _same_bits(token_linear(x, w, backend=backend), y)
    pre = token_linear(x, w, out_dtype=torch.float32, backend=backend)
    (dx,) = torch.autograd.grad(pre.sum(), x)
    _same_bits(dx, torch.full_like(x, 64))


def test_reused_projection_reads_current_operands(backend):
    _bf16_launcher.cache_clear()
    x = torch.eye(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.arange(64 * 64, device="cuda").view(64, 64).bfloat16()
    # Forward and dX share shapes and strides but use opposite weight orientations.
    for weight in (w, w + 8, w.t()):
        y = token_linear(x, weight, backend=backend)
        (dx,) = torch.autograd.grad(y, x, x.detach())
        _same_bits(y, weight.t())
        _same_bits(dx, weight)

    # Replacing the bias must preserve its current values and precision.
    bias = torch.arange(64, device="cuda").bfloat16()
    for offset in (bias, bias + 8, bias.float() + 0.25):
        y = token_linear(x, w, offset, backend=backend)
        _same_bits(y, (w.t().float() + offset).bfloat16())

    # The second weight reuses forward and dX, the second BF16 bias reuses forward.
    assert _bf16_launcher.cache_info().hits == 3
    if backend == "quack":
        import quack.gemm as quack

        if hasattr(quack, "run_gemm_plan"):
            with patch.object(quack, "gemm", wraps=quack.gemm) as build:
                token_linear(x, w, bias, backend=backend)
                build.assert_not_called()


def test_gqa_fusion_and_row_invariance(backend):
    gen = torch.Generator(device="cuda").manual_seed(1476)
    # Fused, half-batch and single-row calls span all three SM90 Triton tiles.
    x = torch.randn(2, 513, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
    weight = (torch.randn(4096, 2048, device="cuda", generator=gen) / 64).bfloat16()
    x.requires_grad_()
    weight.requires_grad_()
    fused = token_linear(x, weight, backend=backend)
    split = torch.cat(
        [token_linear(x, w, backend=backend) for w in weight.split((2048, 1024, 1024))], dim=-1
    )
    _same_bits(fused, split)
    row = x[1, :1].detach().requires_grad_()
    alone = token_linear(row, weight, backend=backend)
    _same_bits(fused[1, :1], alone)
    with torch.no_grad():
        _same_bits(fused[1], token_linear(x[1], weight, backend=backend))
    # A contiguous upstream gradient can start two bytes into its storage.
    dy = torch.randn(fused.numel() + 1, device="cuda", dtype=x.dtype, generator=gen)[1:].view_as(
        fused
    )
    dx, dw = torch.autograd.grad(fused, (x, weight), dy)
    dx_split, dw_split = torch.autograd.grad(split, (x, weight), dy)
    (dx_row,) = torch.autograd.grad(alone, row, dy[1, :1].clone())
    _same_bits(dw, dw_split)
    _same_bits(dx[1, :1], dx_row)
    # Three independently rounded dX contributions need not equal one rounded GEMM.
    expected = dy.double() @ weight.detach().double()
    _check(dx, expected, "gradient_accuracy")
    _check(dx_split, expected, "gradient_accuracy")


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 0)])
def test_fixed_tile_ignores_row_count(monkeypatch, capability):
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.gemm.token_linear import _gemm_config

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    _gemm_config.cache_clear()
    products = [(torch.bfloat16, True), (torch.float32, True), (torch.bfloat16, False)]
    tiles = {product: set() for product in products}
    for rows in range(1, 49_153):
        for k, n in ((768, 768), (2560, 9728)):
            # (M, N, K) of the forward product, the input gradient and the weight gradient.
            for shape in ((rows, n, k), (rows, k, n), (n, k, rows)):
                for dtype, fixed_tile in products:
                    _, params, warps, _ = _gemm_config(
                        0, *shape, (1, 1), (1, 1), dtype, fixed_tile=fixed_tile
                    )
                    tiles[dtype, fixed_tile].add((params[-4:-1], warps))
    # The SM100 action weight gradient needs only one iteration at K <= 64.
    for k in (10, 64, 65):
        _, _, _, stages = _gemm_config(
            0, 4096, 1024, k, (1, 4096), (1024, 1), torch.bfloat16, fixed_tile=True
        )
        assert stages == (1 if capability == (10, 0) and k <= 64 else 3)
    for k in (4096, 16384):
        for rows in (10, 256, 512, 513, 968):
            _, _, warps, stages = _gemm_config(
                0, rows, 2048, k, (k, 1), (2048, 1), torch.bfloat16, fixed_tile=True
            )
            expected = 5 if capability == (9, 0) else 3
            if capability == (10, 0) and k == 16384:
                expected = 7 if rows <= 512 else 4
            assert warps == (4 if capability == (10, 0) and k == 16384 else 8)
            assert stages == expected
    _gemm_config.cache_clear()  # it holds answers for the patched card
    bf16, fp32, default = (tiles[product] for product in products)
    assert len(bf16) == 1 and len(fp32) == 1, (bf16, fp32)
    # The range crosses the default's switch, so it can tell one tile from several.
    assert len(default) > 1, default


@pytest.mark.parametrize("backend", ["triton"], indirect=True)
def test_fixed_tile_reaches_every_product(backend, monkeypatch):
    from rl_engine.backends.shared.triton.gemm import token_linear as kernel

    x = torch.ones(64, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = x.new_ones((768, 768), requires_grad=True)
    tiles = []
    config = kernel._gemm_config

    def record(*args, **kwargs):
        answer = config(*args, **kwargs)
        tiles.append((*answer[1][-4:-1], answer[2]))  # and the warps
        return answer

    monkeypatch.setattr(kernel, "_gemm_config", record)

    def run(out_dtype, grad, **options):
        tiles.clear()
        with torch.set_grad_enabled(grad):
            y = token_linear(x, w, out_dtype=out_dtype, **options)
            if grad:
                torch.autograd.grad(y, (x, w), torch.ones_like(y))
        return list(tiles)

    fixed, fp32 = (64, 128, 64, 8), (64, 64, 32, 4)
    for out_dtype in (torch.bfloat16, torch.float32):
        for grad in (True, False):
            # With BF16 output, a default launcher with these shapes is cached when the
            # fixed call comes.
            _bf16_launcher.cache_clear()
            assert run(out_dtype, grad)[0] == (64, 64, 64, 4)
            gradients = [fixed if out_dtype == torch.bfloat16 else fp32] * 2 if grad else []
            assert run(out_dtype, grad, fixed_tile=True) == [fixed, *gradients]


@pytest.mark.parametrize("backend", ["triton"], indirect=True)
@pytest.mark.parametrize(("k", "n", "has_bias"), LINGBOT_LAYERS)
def test_rows_and_split_weights_keep_bits(backend, k, n, has_bias):
    from rl_engine.backends.shared.triton.gemm.token_linear import bias_gradient

    gen = torch.Generator(device="cuda").manual_seed(1539)

    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    x = draw(1536, k).bfloat16()
    w = (draw(n, k) / k**0.5).bfloat16().requires_grad_()
    bias = draw(n).bfloat16().requires_grad_() if has_bias else None
    dy = draw(1536, n).bfloat16()

    def per_row(rows, fixed_tile=True):
        a = x[rows].clone().requires_grad_()
        y = token_linear(a, w, bias, fixed_tile=fixed_tile)
        upstream = dy[rows].clone()
        (dx,) = torch.autograd.grad(y, a, upstream)
        return (
            y,
            token_linear(a, w, bias, out_dtype=torch.float32, fixed_tile=fixed_tile),
            dx,
            _gemm(upstream, w.detach(), None, torch.float32, backend, fixed_tile=fixed_tile),
        )

    together = per_row(slice(None))
    for count in (1, 51, 200, 286, 768, 800):
        rows = slice(700, 700 + count)
        for alone, batched in zip(per_row(rows), together, strict=True):
            _same_bits(alone, batched[rows])

    def reduced(rows, fixed_tile, inputs=x, upstream=dy):
        # An FP32 bias gives the bias gradient before any cast.
        leaves = [w] if bias is None else [w, bias.detach().float().requires_grad_()]
        a, upstream = inputs[rows], upstream[rows]
        y = token_linear(a, *leaves, out_dtype=upstream.dtype, fixed_tile=fixed_tile)
        dw = _gemm(upstream.t(), a, None, torch.float32, backend, fixed_tile=fixed_tile)
        return [*torch.autograd.grad(y, leaves, upstream), dw]

    # The default changes its tile at m * n of 1,048,576; 51 and 1,536 rows lie on both sides
    # for all layers but 512->128 and 128->1.
    for rows in (slice(700, 751), slice(None)):
        for results in (per_row, reduced):
            for default, fixed in zip(results(rows, False), results(rows, True), strict=True):
                _same_bits(default, fixed)

    # Zero rows at the end add nothing, so other bits mean that the order follows the row count.
    # The counts are 50 action rows, and 1, 4 and 16 samples of 1, 51, 286 and 768 rows without
    # the smallest and the largest, 1 and 12,288.
    more_x, more_dy = (draw(4576, size).bfloat16() for size in (k, n))
    for count in (4, 16, 50, 51, 204, 286, 768, 816, 1144, 3072, 4576):
        long_x, long_dy = x.new_zeros(12288, k), dy.new_zeros(12288, n)
        long_x[:count], long_dy[:count] = more_x[:count], more_dy[:count]
        alone, padded = (
            token_linear(a, w, bias, fixed_tile=True) for a in (long_x[:count], long_x)
        )
        _same_bits(alone, padded[:count])
        for upstream in (long_dy, long_dy.float()):
            for fixed_tile in (True, False):
                alone, padded = (
                    reduced(slice(end), fixed_tile, long_x, upstream) for end in (count, None)
                )
                for short, long in zip(alone, padded, strict=True):
                    _same_bits(short, long)

    # Q, K and V in one weight or in three.
    params = [w] if bias is None else [w, bias]
    size = (n + 2) // 3
    split = [[t.detach().clone().requires_grad_() for t in p.split(size)] for p in params]
    outputs = [token_linear(x, *part, fixed_tile=True) for part in zip(*split, strict=True)]
    fused = token_linear(x, w, bias, fixed_tile=True)
    _same_bits(fused, torch.cat(outputs, -1))
    grads = torch.autograd.grad(fused, params, dy)
    leaves = [t for parts in split for t in parts]
    split_grads = iter(torch.autograd.grad(outputs, leaves, dy.split(size, -1)))
    for grad, parts in zip(grads, split, strict=True):
        _same_bits(grad, torch.cat([next(split_grads) for _ in parts]))

    def weight_gradient(upstream, inputs):
        # FP32: the cast to BF16 hides almost every change of the row order.
        return _gemm(upstream.t(), inputs, None, torch.float32, backend, fixed_tile=True)

    ordered = weight_gradient(dy, x)
    _same_bits(ordered, torch.cat([weight_gradient(part, x) for part in dy.split(size, -1)]))
    if bias is not None:
        parts = [bias_gradient(part, torch.float32) for part in dy.split(size, -1)]
        _same_bits(bias_gradient(dy, torch.float32), torch.cat(parts))
        groups = [reduce(torch.add, group) for group in dy.float().split(256)]
        _same_bits(bias_gradient(dy, torch.float32), reduce(torch.add, groups))

    if (k, n) == (768, 4096):
        # The comparison must see another row order.
        order = torch.randperm(1536, device="cuda", generator=gen)
        assert not torch.equal(weight_gradient(dy[order], x[order]), ordered)
        torch.compiler.reset()
        compiled = torch.compile(token_linear)
        with torch.no_grad():
            opts = dict(out_dtype=torch.float32, fixed_tile=True)
            _same_bits(compiled(x, w, bias, **opts), token_linear(x, w, bias, **opts))

        def gradients(op):
            a = x.clone().requires_grad_()
            return torch.autograd.grad(op(a, w, bias, fixed_tile=True), (a, *params), dy)

        for actual, eager in zip(gradients(compiled), gradients(token_linear), strict=True):
            _same_bits(actual, eager)


@triton.jit
def _probe_row_start(Out, first, block):
    i = tl.program_id(0)
    tl.store(Out + i, _row_start(first + i, block))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA"
)
@pytest.mark.parametrize("block", [64, 128, 256, 3072])
def test_row_start_crosses_int32_boundary(block):
    # Probe GEMM rows and bias reduction offsets without allocating billions of rows.
    first = (1 << 31) // block - 1
    out = torch.empty(3, device="cuda", dtype=torch.int64)
    _probe_row_start[(3,)](out, first, block)
    assert out.tolist() == [(first + i) * block for i in range(3)]


def test_fixed_index_bounds(monkeypatch):
    from rl_engine.backends.shared.triton.gemm.token_linear import _gemm_config

    config = _gemm_config.__wrapped__
    limit = 2**15

    def narrow(dims, dtype=torch.bfloat16, fixed=True):
        m, n, k, am, ak, bk, bn = dims
        _, params, _, _ = config(0, m, n, k, (am, ak), (bk, bn), dtype, fixed)
        return params[-5]

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    assert narrow([limit] * 7)
    for i in range(7):
        dims = [limit] * 7
        dims[i] += 1
        assert not narrow(dims)
    assert not narrow([64] * 7, dtype=torch.float32)
    assert not narrow([64] * 7, fixed=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert not narrow([64] * 7)


@pytest.mark.parametrize("backend", ["triton"], indirect=True)
def test_fixed_strided_fallback_matches_dense(backend):
    # Exercise the wide path without allocating an enormous matrix.
    gen = torch.Generator(device="cuda").manual_seed(153805)
    x = torch.randn(10, 32784, device="cuda", dtype=torch.bfloat16, generator=gen)[:, :80]
    w = torch.randn(144, 80, device="cuda", dtype=torch.bfloat16, generator=gen).requires_grad_()
    dy = torch.randn(10, 144, device="cuda", dtype=torch.bfloat16, generator=gen)

    def evaluate(a):
        a.requires_grad_()
        y = token_linear(a, w, fixed_tile=True, backend=backend)
        return y, *torch.autograd.grad(y, (a, w), dy)

    for wide, dense in zip(evaluate(x), evaluate(x.detach().contiguous()), strict=True):
        _same_bits(wide, dense)


@pytest.mark.parametrize("backend", ["triton"], indirect=True)
def test_long_dx_tail_and_pipeline_boundary(backend):
    # A contiguous weight gives dX full column tiles. Compare the same
    # values with a strided weight that requires the masked path.
    gen = torch.Generator(device="cuda").manual_seed(153805)
    w = torch.randn(16384, 4096, device="cuda", dtype=torch.bfloat16, generator=gen)[:, ::2]
    dy = torch.randn(513, 16384, device="cuda", dtype=torch.bfloat16, generator=gen)
    dense = w.contiguous()

    def dx(rows, weight):
        return _gemm(dy[:rows], weight, None, torch.bfloat16, backend, fixed_tile=True)

    expected = dx(513, w)
    for count in (1, 10, 512, 513):
        _same_bits(dx(count, dense), expected[:count])
    _same_bits(dx(10, dense[:, :-1]), expected[:10, :-1])
