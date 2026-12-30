# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The shared modulation of Qwen-Image 2.1 against FP64 with the same rounding points.

The reference is written from the formulas of Diffusers 423ab90580b2,
``transformer_qwenimage21.py``. It computes in FP64 and rounds to BF16 where BF16 without
autocast does: after each operation, and each gradient that an operation passes back.

Two checks per output. The tier limits the size of an error. It accepts most missing roundings, so
at most 1 % of the elements may differ from the reference. State RMS 2, update RMS 1 and gate
RMS 1 are part of that check: a larger state hides the roundings of the update.
"""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
from rl_engine.backends.shared.triton.modulation import row_product
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.qwen_image21.shared_modulation import (
    block_modulation,
    final_norm,
    gated_residual,
    modulated_norm,
    shared_modulation,
)
from rl_engine.ops.autograd.shared_fan_out import fan_out

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
WIDTH, BLOCKS, BATCH = 4096, 32, 2
# Text, a condition image, text, the target and text again: False inside and after the image parts.
MASK = torch.tensor([False] * 12 + [True] * 16 + [False] * 4)
TOKENS, SMALL = len(MASK), 256
CHANGED = 0.01  # RFC #1475 section 3
CONTRACT = load_contract()
SHUFFLED = torch.randperm(BLOCKS, generator=torch.Generator().manual_seed(7)).tolist()
ORDERS = {"forwards": range(BLOCKS), "backwards": range(BLOCKS)[::-1], "shuffled": SHUFFLED}

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def needs_projection(test):
    """``wan_token_linear`` runs on CUDA only."""
    return pytest.mark.cuda_only(needs_gpu(test))


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=needs_gpu)])
def device(request):
    return request.param


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=[pytest.mark.cuda_only, needs_gpu])])
def rows_device(request):
    """CPU: the modulation rows are given. CUDA: they come from the projection."""
    return request.param


# Inputs and comparisons


def draw(seed, *shape, rms=1.0, dtype=BF16):
    """Drawn on the CPU, so that every card gets the same values."""
    return (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * rms).to(dtype)


def run(call, inputs, cotangent):
    """The output and the gradient of each input, on the CPU. The inputs must stay as they are."""
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    output = call(*leaves)
    grads = torch.autograd.grad(output, leaves, cotangent.to(output))
    assert all(map(torch.equal, leaves, inputs))
    return [x.cpu() for x in (output.detach(), *grads)]


def reference(call, inputs, cotangent):
    return run(call, [x.cpu().to(FP64) for x in inputs], cotangent)


def ratio(actual, expected, op="elementwise", judgment="forward_accuracy", dtype=BF16):
    """Largest error as a share of the tier. A value that is not finite is infinitely wrong."""
    actual, expected = actual.cpu(), expected.cpu()
    assert (actual.dtype, expected.dtype) == (dtype, FP64) and actual.shape == expected.shape
    if not (actual.isfinite().all() and expected.isfinite().all()):
        return float("inf")
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op, dtype=str(dtype)[6:])
    limit = tier.atol + tier.rtol * expected.abs()
    return ((actual.to(FP64) - expected).abs() / limit).max().item()


def changed(actual, expected):
    """Share of the elements that differ from the rounded reference. Not finite counts as all."""
    actual, expected = actual.cpu(), expected.cpu()
    assert (actual.dtype, expected.dtype) == (BF16, FP64) and actual.shape == expected.shape
    assert actual.numel() >= 10_000
    if not (actual.isfinite().all() and expected.isfinite().all()):
        return 1.0
    return (actual != expected.to(BF16)).double().mean().item()


def with_nan(x):
    x = x.clone()
    x.view(-1)[x.numel() // 2] = float("nan")
    return x


def grade(name, actual, expected, op="elementwise", judgment="gradient_accuracy", dtype=BF16):
    """The value holds the tier, and wrong values of the same tensor miss it."""

    def error(x, ref=expected):
        return ratio(x, ref, op, judgment, dtype)

    print(f"{name}: x {error(actual):.3f} of the {op} tier")
    assert error(actual) <= 1, name
    for factor in (0, 0.5, 1.1):
        assert error(actual * factor) > 1, (name, factor)
    assert error(with_nan(actual)) > 1 and error(actual, with_nan(expected)) > 1, name


def check_output(name, actual, expected, op="elementwise"):
    print(f"{name}: {changed(actual, expected):.4%} changed")
    assert changed(actual, expected) <= CHANGED, name
    assert changed(with_nan(actual), expected) > CHANGED, name
    assert changed(actual, with_nan(expected)) > CHANGED, name
    grade(name, actual, expected, op, "forward_accuracy")


def check_wrong_roundings(expected, variants):
    """The count must find every variant. The tier is printed: it does not find them all."""
    for name, wrong in variants.items():
        share = changed(wrong.to(BF16), expected)
        print(f"wrong, {name}: {share:.2%} changed, x {ratio(wrong.to(BF16), expected):.2f}")
        assert share > CHANGED, name


# FP64 reference


class _Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value):
        return x.to(BF16).to(FP64) if value else x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(BF16).to(FP64), None


def rounded(x):
    """The result of an operation: rounded, and so is the sum of the gradients that reach it."""
    return _Round.apply(x, True)


def operand(x):
    """An operand: the operation rounds the gradient that it passes back."""
    return _Round.apply(x, False)


class _RefTanh(torch.autograd.Function):
    """The derivative ``1 - t**2`` is taken at the rounded tanh, which is all that is stored."""

    @staticmethod
    def forward(ctx, x):
        value = torch.tanh(x)
        ctx.save_for_backward(value.to(BF16).to(FP64))
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad * (1 - ctx.saved_tensors[0].square())


def by_token(rows, mask, tokens):
    """Row b for the target tokens of sample b, the last row for all others."""
    batch = len(rows) if mask is None else len(rows) - 1
    index = torch.arange(batch, device=rows.device)[:, None].repeat(1, tokens)
    if mask is not None:
        index[:, ~mask] = batch
    return rows[index]


def ref_layer_norm(x, eps=1e-6):
    x = x - x.mean(-1, keepdim=True)
    return x / (x.square().mean(-1, keepdim=True) + eps).sqrt()


def ref_row_product(y, rows, mask=MASK):
    return rounded(operand(y) * by_token(operand(rows), mask, y.shape[1]))


def ref_norm(x, factor, mask=MASK):
    return ref_row_product(rounded(ref_layer_norm(operand(x))), factor, mask)


def ref_residual(x, update, gate, mask=MASK):
    return rounded(operand(x) + operand(ref_row_product(update, gate, mask)))


def ref_silu(x):
    x = operand(x)
    return rounded(x * torch.sigmoid(x))


def ref_projection(temb, weight):
    return rounded(operand(ref_silu(temb)) @ operand(weight).mT)


def ref_block_modulation(rows):
    """The factors ``1 + scale`` and the gates ``tanh(gate)``, attention first."""
    scale1, gate1, scale2, gate2 = rows.split(rows.shape[-1] // 4, -1)
    factors = [rounded(1 + operand(x)) for x in (scale1, scale2)]
    gates = [rounded(_RefTanh.apply(operand(x))) for x in (gate1, gate2)]
    return factors[0], gates[0], factors[1], gates[1]


# Projection


def projection_inputs(rows, outputs=4 * WIDTH, seed=10):
    """SiLU of a unit normal has a mean square of 0.36, so the output has an RMS near 1."""
    temb = draw(seed, rows, WIDTH)
    weight = draw(seed + 1, outputs, WIDTH, rms=(0.36 * WIDTH) ** -0.5)
    return temb.cuda(), weight.cuda()


@needs_projection
def test_projection():
    """SiLU, rounded, then the projection, rounded once from its FP32 value."""
    temb, weight = inputs = projection_inputs(rows=3)
    cotangent = draw(12, 3, 4 * WIDTH)

    def one_block(temb, weight):
        (rows,) = shared_modulation(temb, weight, blocks=1)
        return rows

    actual = run(one_block, inputs, cotangent)
    expected = reference(ref_projection, inputs, cotangent)
    check_output("projection", actual[0], expected[0], "reduction")
    grade("temb gradient", actual[1], expected[1], "reduction")
    grade("weight gradient", actual[2], expected[2], "reduction")

    wide = wan_token_linear(F.silu(temb), weight, out_dtype=FP32)
    exact = ref_silu(temb.cpu().to(FP64)) @ weight.cpu().to(FP64).mT
    grade("FP32 value", wide, exact, "reduction", "forward_accuracy", FP32)
    assert torch.equal(wide.to(BF16).cpu(), actual[0])

    joined = F.linear(F.silu(temb.float()), weight.float())
    check_wrong_roundings(expected[0], {"SiLU joined with the projection": joined})
    assert ratio(wan_token_linear(temb, weight), expected[0], "reduction") > 1  # no SiLU


@needs_projection
def test_projection_rows():
    """A row has the same bits alone, in a part and in the whole batch."""
    temb, weight = projection_inputs(rows=5)
    (batch,) = shared_modulation(temb, weight, blocks=1)
    for part in (*(slice(i, i + 1) for i in range(5)), slice(1, 3)):
        (rows,) = shared_modulation(temb[part], weight, blocks=1)
        assert torch.equal(rows, batch[part]), part
    s = F.silu(temb)
    alone = torch.cat([F.linear(row, weight) for row in s.split(1)])
    differ = (alone != F.linear(s, weight)).any(-1).sum()
    print(f"native BF16 linear: {differ} of 5 rows differ from the batch")


# Norm, gate and residual


def state_and_rows(seed, device, rows=BATCH + 1, tokens=TOKENS, width=SMALL, rms=2.0):
    """State, update, modulation rows (each value with an RMS of 1) and output gradient."""
    shape = (BATCH, tokens, width)
    x, update, cotangent = (draw(seed + i, *shape, rms=r) for i, r in enumerate((rms, 1.0, 2.0)))
    return [t.to(device) for t in (x, update, draw(seed + 3, rows, 4 * width), cotangent)]


@pytest.mark.parametrize("rms", [1.0, 30.0])
def test_block_modulation(device, rms):
    """Order, ``1 + scale`` and tanh. The tanh gradient also holds for large gradients."""
    rows = draw(20, 3, 4 * WIDTH).to(device)
    cotangent = draw(21, 3, 4 * WIDTH, rms=rms)

    def joined(call):
        return lambda rows: torch.cat(tuple(call(rows)), -1)

    actual = run(joined(block_modulation), [rows], cotangent)
    expected = reference(joined(ref_block_modulation), [rows], cotangent)
    values = block_modulation(rows)
    tensors = (actual[0], expected[0], actual[1], expected[1], cotangent)
    names = ("attn_factor", "attn_gate", "ffn_factor", "ffn_gate")
    for name, *parts in zip(names, *(t.chunk(4, -1) for t in tensors), strict=True):
        value, value_ref, grad, grad_ref, given = parts
        assert torch.equal(getattr(values, name).cpu(), value)
        check_output(name, value, value_ref)
        grade(f"{name} gradient", grad, grad_ref)
        if rms == 30 and name.endswith("gate"):
            wrong = given * (1 - value * value)
            error = ratio(wrong, grad_ref, judgment="gradient_accuracy")
            print(f"wrong, each step of the gradient rounded: x {error:.2f}")
            assert error > 1


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("rms", [2.0, 2.0**-10])
def test_modulated_norm(device, rms, masked):
    """At an RMS of 2^-10 the variance is about epsilon, so a wrong epsilon is seen.

    The x gradient grows with 1 / RMS. The output gradient for it is scaled down by the same
    factor, because the absolute part of the tier is made for values near 1.
    """
    mask = MASK.to(device) if masked else None
    x, _, rows, cotangent = state_and_rows(30, device, BATCH + masked, rms=rms)
    scale = rows[:, :SMALL]
    inputs = [x, 1 + scale]

    def both(cotangent):
        ref_mask = MASK if masked else None
        return (
            run(lambda *a: modulated_norm(*a, mask), inputs, cotangent),
            reference(lambda *a: ref_norm(*a, ref_mask), inputs, cotangent),
        )

    actual, expected = both(cotangent)
    check_output("modulated_norm", actual[0], expected[0])
    # On the LayerNorm that the card returned: one value of it that rounds the other way is legal,
    # and the sum over the tokens would carry it on. An RMS near 11 is scaled down.
    normed = F.layer_norm(x, (SMALL,), eps=1e-6).cpu().to(FP64)
    factor_ref = reference(
        lambda f: ref_row_product(normed, f, MASK if masked else None), inputs[1:], cotangent / 8
    )[1]
    grade("factor gradient", actual[2] / 8, factor_ref)
    actual, expected = both(cotangent * min(rms, 1))
    grade("x gradient", actual[1], expected[1])

    def native(eps=1e-6, norm=FP32, factor=FP32):
        normed = F.layer_norm(x.float(), (SMALL,), eps=eps).to(norm).float()
        return normed * by_token((1 + scale.float()).to(factor), mask, TOKENS).float()

    variants = {
        "LayerNorm not rounded": native(factor=BF16),
        "1 + scale not rounded": native(norm=BF16),
        "only the product rounded": native(),
    }
    check_wrong_roundings(expected[0], variants)
    assert changed(native(norm=BF16, factor=BF16).to(BF16), expected[0]) <= CHANGED
    if rms < 1:
        for eps in (1e-5, 0.0):
            assert ratio(native(eps, BF16, BF16).to(BF16), expected[0]) > 1, eps


@pytest.mark.parametrize("masked", [True, False])
def test_gated_residual(device, masked):
    mask = MASK.to(device) if masked else None
    x, update, rows, cotangent = state_and_rows(40, device, BATCH + masked)
    raw = rows[:, :SMALL]
    inputs = [x, update, raw.tanh()]
    actual = run(lambda *a: gated_residual(*a, mask), inputs, cotangent)
    expected = reference(lambda *a: ref_residual(*a, MASK if masked else None), inputs, cotangent)
    check_output("gated_residual", actual[0], expected[0])
    for i, name in enumerate(("x", "update", "gate"), 1):
        grade(f"{name} gradient", actual[i], expected[i])

    def native(gate=FP32, product=FP32):
        gate = by_token(raw.float().tanh().to(gate).float(), mask, TOKENS)
        return x.float() + (update.float() * gate).to(product).float()

    variants = {
        "tanh not rounded": native(product=BF16),
        "product not rounded": native(gate=BF16),
        "addcmul": torch.addcmul(x, update, by_token(raw.tanh(), mask, TOKENS)),
        "only the sum rounded": native(),
    }
    check_wrong_roundings(expected[0], variants)
    assert changed(native(BF16, BF16).to(BF16), expected[0]) <= CHANGED


@pytest.mark.parametrize("name", ["gate", "factor"])
def test_row_gradient_when_tokens_cancel(device, name):
    """Large products that cancel over the tokens add up in FP32. None is rounded before."""
    x, update, rows, cotangent = state_and_rows(50, device)
    update = (update + 8 * draw(54, SMALL).to(device)).to(BF16)
    for part in (MASK, ~MASK):  # the output gradient sums to about zero over the tokens of a row
        mean = cotangent[:, part].float().mean(1, keepdim=True)
        cotangent[:, part] = (cotangent[:, part].float() - mean).to(BF16)
    values, mask = rows[:, :SMALL].tanh(), MASK.to(device)
    if name == "gate":
        actual = run(lambda gate: gated_residual(x, update, gate, mask), [values], cotangent)[1]
        factor = update
    else:
        actual = run(lambda f: modulated_norm(update, f, mask), [values], cotangent)[1]
        factor = F.layer_norm(update, (SMALL,), eps=1e-6)
    products = cotangent.cpu().to(FP64) * factor.cpu().to(FP64)

    def rows_of(products):
        return torch.stack([*products[:, MASK].sum(1), products[:, ~MASK].sum((0, 1))])

    expected = rows_of(products)
    grade(f"{name} gradient", actual, expected)
    wrong = rows_of(products.to(BF16).to(FP64)).to(BF16)
    print(f"wrong, products rounded: x {ratio(wrong, expected):.1f}")
    assert ratio(wrong, expected) > 1


def test_last_row_adds_the_samples_in_order(device):
    """The t = 0 gradient is an FP32 fold over the samples. Every other sum gives other bits here.

    One sample of a column gives 1 and half a BF16 step, the others small terms. The sum of
    each sample is exact, so only the way in which the samples add up decides the rounding.
    """
    batch, text = 3, int((~MASK).sum())
    generator = torch.Generator().manual_seed(56)
    large = torch.randint(batch, (WIDTH,), generator=generator) == torch.arange(batch)[:, None]
    small = 2.0 ** -torch.randint(25, 30, (batch, 1, WIDTH), generator=generator)
    terms = small * torch.randint(4, (batch, text, WIDTH), generator=generator)
    terms = torch.where(large[:, None], 0.0, terms)
    terms[:, 0] += large * 1.0
    terms[:, 1] += large * 2.0**-8
    cotangent = draw(57, batch, TOKENS, WIDTH)
    cotangent[:, ~MASK] = terms.to(BF16)
    x, gate, mask = draw(58, batch, TOKENS, WIDTH), draw(59, batch + 1, WIDTH), MASK.to(device)
    x, gate, cotangent = (t.to(device) for t in (x, gate, cotangent))
    update = torch.ones_like(x)  # each product is the output gradient
    actual = run(lambda g: gated_residual(x, update, g, mask), [gate], cotangent)[1][-1]

    samples = terms.to(FP64).sum(1)
    assert torch.equal(samples, samples.to(FP32).to(FP64))
    fold = samples[0].to(FP32)
    for sample in samples[1:]:
        fold = fold + sample.to(FP32)
    assert torch.equal(actual, fold.to(BF16))
    at_once = torch.where(mask[:, None], 0.0, cotangent.float()).sum((0, 1)).cpu()
    for name, wrong in {"batch at once": at_once, "FP64": samples.sum(0)}.items():
        share = (actual != wrong.to(BF16)).double().mean().item()
        print(f"wrong, {name}: {share:.1%} of the last row changed")
        assert share > 0, name


def cancelling(seed, batch, tokens, width):
    """Update, output gradient and mask with row gradients of zero, but for the FP32 roundings.

    Tokens are paired at random. A pair has one update and opposite output gradients. What is
    left of the sum depends on its order, and BF16 keeps it. Random values hide the order.
    """
    generator = torch.Generator().manual_seed(seed)
    pairs = torch.randperm(tokens, generator=generator)[: tokens // 2 * 2].view(2, -1)
    update, cotangent = draw(seed + 1, batch, tokens, width), draw(seed + 2, batch, tokens, width)
    mask = torch.rand(tokens, generator=generator) < 0.6
    update[:, pairs[1]], cotangent[:, pairs[1]] = update[:, pairs[0]], -cotangent[:, pairs[0]]
    mask[pairs[1]] = mask[pairs[0]]
    if tokens % 2:  # the token without a partner
        cotangent[:, torch.ones(tokens).index_fill(0, pairs.flatten(), 0).bool()] *= 2.0**-20
    return update, cotangent, mask


def bits(x):
    """Zeros with another sign count as different."""
    return x.cpu().view(torch.int16)


def tree(products, chunk=64):
    """Pairs of neighbours in each chunk of tokens, padded with zeros; then the chunks in order."""
    total = None
    for start in range(0, len(products), chunk):
        level = list(products[start : start + chunk])
        level += [torch.zeros_like(products[0])] * (chunk - len(level))
        while len(level) > 1:
            level = [a + b for a, b in zip(level[::2], level[1::2])]
        total = level[0] if total is None else total + level[0]
    return total


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("tokens", [1, 64, 65, 200])
def test_row_gradient_order(device, tokens, masked):
    """The order of the FP32 sum is part of the result, and the same on CPU and CUDA."""
    batch, width = 3, 130
    update, cotangent, mask = cancelling(80, batch, tokens, width)
    x, gate = draw(84, batch, tokens, width), draw(85, batch + masked, width)
    where = mask.to(device) if masked else None
    inputs = [t.to(device) for t in (x, update, gate)]
    actual = run(lambda *a: gated_residual(*a, where), inputs, cotangent)[3]
    products = cotangent.float() * update.float()

    def rows_of(add):
        if not masked:
            return torch.stack([add(p) for p in products]).to(BF16)
        keep = mask[:, None]
        last = add(torch.where(keep, 0.0, products[0]))
        for p in products[1:]:
            last = last + add(torch.where(keep, 0.0, p))
        return torch.stack([*(add(torch.where(keep, p, 0.0)) for p in products), last]).to(BF16)

    assert torch.equal(bits(actual), bits(rows_of(tree)))
    if tokens == 200:  # up to 96 tokens, chunks of 32 and 64 add in the same order
        wrong = {
            "torch.sum": lambda p: p.sum(0),
            "left fold": sum,
            "chunks of 32": lambda p: tree(p, 32),
            "FP64": lambda p: p.double().sum(0).float(),
            "from the last token": lambda p: tree(p.flip(0)),
        }
        for name, add in wrong.items():
            share = (rows_of(add) != actual).double().mean().item()
            print(f"wrong, {name}: {share:.1%} changed")
            assert share > 0.1, name


@needs_gpu
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("tokens, rms", [(1, 1.0), (64, 1.0), (200, 1.0), (65, 2.0**-65)])
def test_kernel_bits(monkeypatch, tokens, rms, masked):
    """The Triton kernels and the PyTorch operations give the same bits, subnormals included."""
    pytest.importorskip("triton")
    batch, width = 3, 130
    update, cotangent, mask = (t.cuda() for t in cancelling(90, batch, tokens, width))
    x = draw(94, batch, tokens, width, rms=rms * rms).cuda()
    wide = draw(95, batch + masked, 4 * width, rms=rms).cuda()
    update, cotangent, mask = update * rms, cotangent * rms, mask if masked else None
    launches = []
    launch = row_product._launch
    monkeypatch.setattr(
        row_product, "_launch", lambda *a, **k: (launches.append(1), launch(*a, **k))
    )

    def both(call, inputs):
        launches.clear()
        kernel = run(call, inputs, cotangent)
        assert len(launches) == 3  # forward, backward, fold
        with monkeypatch.context() as patch:
            patch.setattr(row_product, "HAS_TRITON", False)
            native = run(call, inputs, cotangent)
        assert len(launches) == 3
        for i, (a, b) in enumerate(zip(kernel, native)):
            assert torch.equal(bits(a), bits(b)), i

    both(lambda x, y, v: gated_residual(x, y, v[:, width : 2 * width], mask), [x, update, wide])
    both(lambda x, v: modulated_norm(x, v[:, :width], mask), [update, wide])
    # Layouts with gaps
    gaps = None if mask is None else mask.repeat_interleave(2)[::2]
    both(
        lambda x, y, v: gated_residual(x.mT, y.mT, v.mT, gaps),
        [x.mT.contiguous(), update.mT.contiguous(), wide[:, :width].mT.contiguous()],
    )


@pytest.mark.parametrize("dtype", [BF16, FP64])
def test_default_dtype(device, dtype):
    """The default dtype of the process does not reach the sums."""
    update, cotangent, mask = cancelling(97, 2, 200, 130)
    inputs = [t.to(device) for t in (draw(98, 2, 200, 130), update, draw(99, 3, 130))]
    call = lambda *a: gated_residual(*a, mask.to(device))  # noqa: E731
    expected = run(call, inputs, cotangent)
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        actual = run(call, inputs, cotangent)
    finally:
        torch.set_default_dtype(default)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert torch.equal(bits(a), bits(b)), i


@pytest.mark.parametrize("name", ["norm", "residual"])
def test_second_derivative(device, name):
    """A kernel cannot be differentiated: its result would act as a constant, without an error."""
    x, update, rows, _ = state_and_rows(100, device)
    rows = rows[:, :SMALL]
    if name == "norm":
        call, ref, inputs = modulated_norm, ref_norm, [x, rows]
    else:
        call, ref, inputs = gated_residual, ref_residual, [x, update, rows]

    def derivatives(call, inputs, mask):
        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        loss = call(*leaves, mask).to(FP64).square().sum()
        plain = torch.autograd.grad(loss, leaves, retain_graph=True)
        first = torch.autograd.grad(loss, leaves, create_graph=True)
        for i, (a, b) in enumerate(zip(first, plain)):
            assert torch.equal(a, b), i
        second = torch.autograd.grad(sum(g.to(FP64).square().sum() for g in first), leaves)
        return [g.cpu().to(FP64) for g in second]

    actual = derivatives(call, inputs, MASK.to(device))
    expected = derivatives(ref, [t.cpu().to(FP64) for t in inputs], MASK)
    for i, (a, b) in enumerate(zip(actual, expected)):
        error = ((a - b).norm() / b.norm()).item()
        print(f"{name}, input {i}: {error:.2%} of the norm")
        assert error < 0.05, i


@pytest.mark.parametrize("name", ["norm", "residual"])
def test_rows(device, name):
    """Each token reads the row of its own sample, or the last row."""
    x, update, rows, _ = state_and_rows(60, device)
    mask, values = MASK.to(device), rows[:, :SMALL].tanh()
    x64, update64, values64 = (t.cpu().to(FP64) for t in (x, update, values))
    if name == "norm":
        expected = ref_norm(x64, values64)
    else:
        expected = ref_residual(x64, update64, values64)

    def call(rows, mask):
        if name == "norm":
            return modulated_norm(x, rows, mask)
        return gated_residual(x, update, rows, mask)

    actual = call(values, mask)
    check_output(name, actual, expected)
    assert torch.equal(actual[:, ~mask], call(values[[2, 2]], None)[:, ~mask])
    assert torch.equal(actual[:, mask], call(values[:2], None)[:, mask])

    text = mask.clone()
    text[0] = True
    wrong = {
        "real row for a text token": call(values, text),
        "row of sample 0 for sample 1": call(values[[0, 0, 2]], mask),
        "t = 0 row first": call(values[[2, 0, 1]], mask),
        "mask inverted": call(values, ~mask),
    }
    for label, value in wrong.items():
        print(f"wrong, {label}: x {ratio(value, expected):.0f}")
        assert ratio(value, expected) > 1, label


def test_gradients_of_a_part_of_the_inputs(device):
    """LoRA training needs no row gradient. Each gradient has the same bits without the others."""
    x, update, rows, cotangent = state_and_rows(70, device)
    mask, values = MASK.to(device), rows[:, :SMALL].tanh()
    for call, inputs in (
        (lambda *a: modulated_norm(*a, mask), [x, values]),
        (lambda *a: gated_residual(*a, mask), [x, update, values]),
    ):
        every = run(call, inputs, cotangent)
        for i, value in enumerate(inputs):

            def only(leaf, i=i, call=call, inputs=inputs):
                return call(*inputs[:i], leaf, *inputs[i + 1 :])

            output, grad = run(only, [value], cotangent)
            assert torch.equal(output, every[0]) and torch.equal(grad, every[i + 1]), i


def test_saved_memory(device):
    """``gated_residual`` keeps no tensor of the size of the state without a row gradient, and
    never the rows per token."""
    x, update, rows, _ = state_and_rows(75, device)
    mask, values = MASK.to(device), rows[:, :SMALL].tanh()

    def saved(call, *inputs):
        sizes = []

        def pack(t):
            sizes.append(t.numel())
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            call(*inputs)
        return sum(sizes)

    small = values.numel() + mask.numel()
    leaf, trained = update.clone().requires_grad_(), values.clone().requires_grad_()
    assert saved(lambda y, v: gated_residual(x, y, v, mask), leaf, values) == small
    assert saved(lambda y, v: gated_residual(x, y, v, mask), leaf, trained) == small + x.numel()


@pytest.mark.parametrize("prefix, target", [(12, 20), (50, 1024), (176, 4096)])
def test_prefix_and_target_apart(rows_device, prefix, target):
    """The prefix, the target or one sample alone gives the joint output and token gradient bits.

    The gradient of a modulation row is a sum over tokens. It is the same for a sample alone.
    """
    if rows_device == "cpu" and target > 20:
        pytest.skip("the size of a real image runs on CUDA")
    width = SMALL if rows_device == "cpu" else WIDTH
    x, y, rows, cotangent = state_and_rows(80, rows_device, tokens=prefix + target, width=width)
    mask = torch.arange(prefix + target, device=rows_device) >= prefix

    def norm(x, rows, mask):
        return modulated_norm(x, block_modulation(rows).attn_factor, mask)

    def residual(x, y, rows, mask):
        return gated_residual(x, y, block_modulation(rows).attn_gate, mask)

    parts = [
        (slice(None), slice(0, prefix), [2, 2], None),
        (slice(None), slice(prefix, None), [0, 1], None),
        *((slice(b, b + 1), slice(None), [b, 2], mask) for b in range(BATCH)),
    ]
    for call, states in ((norm, [x]), (residual, [x, y])):
        joint = run(lambda *a, call=call: call(*a, mask), [*states, rows], cotangent)
        for samples, tokens, index, own_mask in parts:
            at = (samples, tokens)
            inputs = [*(s[at] for s in states), rows[index]]
            alone = run(lambda *a, c=call, m=own_mask: c(*a, m), inputs, cotangent[at])
            for a, b in zip(alone[:-1], joint[:-1], strict=True):
                assert torch.equal(a, b[at]), (call.__name__, at)
            if own_mask is not None:  # a real row sums over the tokens of its own sample alone
                assert torch.equal(alone[-1][:1], joint[-1][samples]), (call.__name__, at)
            elif index == [0, 1]:  # not asserted: without the prefix the sum has other terms
                share = (alone[-1] != joint[-1][:BATCH]).double().mean()
                print(f"{call.__name__}, target alone: {share:.3%} of its row gradient differs")

    if rows_device == "cuda":
        temb, weight = projection_inputs(3, WIDTH, seed=84)
        joint = final_norm(x, temb, weight, mask)
        assert torch.equal(final_norm(x[:, :prefix], temb[[2, 2]], weight), joint[:, :prefix])
        assert torch.equal(final_norm(x[:, prefix:], temb[:2], weight), joint[:, prefix:])


@needs_projection
@pytest.mark.parametrize("masked", [True, False])
def test_final_norm(masked):
    """Its own projection of silu(temb), then the norm. No gate.

    The projection is graded by *reduction*, and the norm *elementwise* on the rows that the
    projection returned: an error that *reduction* allows can be too large for *elementwise*.
    """
    mask = MASK.cuda() if masked else None
    x, _, _, cotangent = state_and_rows(90, "cuda", width=WIDTH)
    temb, weight = projection_inputs(BATCH + masked, WIDTH, seed=94)
    inputs = [x, temb, weight]
    actual = run(lambda *a: final_norm(*a, mask), inputs, cotangent)
    own_rows = wan_token_linear(F.silu(temb), weight)
    assert torch.equal(modulated_norm(x, 1 + own_rows, mask).cpu(), actual[0])

    def norm(x, rows):
        return ref_norm(x, rounded(1 + operand(rows)), MASK if masked else None)

    expected = reference(norm, [x, own_rows], cotangent)
    check_output("final_norm", actual[0], expected[0])
    grade("x gradient", actual[1], expected[1])

    # The gradient of the rows that comes out of the norm goes into the projection.
    rows_grad = run(lambda r: modulated_norm(x, 1 + r, mask), [own_rows], cotangent)[1]
    exact = reference(ref_projection, inputs[1:], rows_grad)
    grade("projection", own_rows, exact[0], "reduction", "forward_accuracy")
    unit = 2.0 ** round(math.log2(exact[2].square().mean().sqrt()))
    grade("temb gradient", actual[2] / unit, exact[1] / unit, "reduction")
    grade("weight gradient", actual[3] / unit, exact[2] / unit, "reduction")

    block_rows = wan_token_linear(F.silu(temb), projection_inputs(1)[1])[:, :WIDTH]
    wrong = {
        "rows of the block projection": modulated_norm(x, 1 + block_rows, mask),
        "no 1 +": modulated_norm(x, own_rows, mask),
    }
    if masked:
        text = mask.clone()
        text[0] = True
        wrong["real row for a text token"] = final_norm(x, temb, weight, text)
    for name, value in wrong.items():
        print(f"wrong, {name}: x {ratio(value, expected[0]):.0f}")
        assert ratio(value, expected[0]) > 1, name


@needs_projection
def test_autocast():
    """The result under autocast is the result without it, which the other tests grade."""
    mask = MASK.cuda()
    x, update, rows, _ = state_and_rows(100, "cuda", width=WIDTH)
    temb, weight = projection_inputs(3, seed=104)
    values = block_modulation(rows)
    calls = {
        "norm": (lambda x: modulated_norm(x, values.attn_factor, mask), [x]),
        "residual": (lambda x, y: gated_residual(x, y, values.attn_gate, mask), [x, update]),
        "final norm": (lambda x, t, w: final_norm(x, t, w, mask), [x, temb, weight[:WIDTH]]),
        "projection": (lambda t, w: shared_modulation(t, w, blocks=1)[0], [temb, weight]),
        "values": (lambda rows: torch.cat(tuple(block_modulation(rows)), -1), [rows]),
    }
    for name, (call, inputs) in calls.items():
        with torch.no_grad():
            cotangent = draw(106, *call(*inputs).shape)
        plain = run(call, inputs, cotangent)
        with torch.autocast("cuda", BF16):
            actual = run(call, inputs, cotangent)
        for a, b in zip(actual, plain, strict=True):
            assert a.dtype == BF16 and torch.equal(a, b), name
    with torch.autocast("cuda", BF16):  # what the switch inside the norm prevents
        assert F.layer_norm(x, (WIDTH,), eps=1e-6).dtype == FP32


# 32 blocks


def block_pass(x, rows, i, mask, norms=None, modulation=block_modulation):
    """One block. Attention and feed-forward are products with fixed vectors."""
    m = modulation(rows)
    for part, factor, gate in ((0, m.attn_factor, m.attn_gate), (1, m.ffn_factor, m.ffn_gate)):
        normed = modulated_norm(x, factor, mask)
        if norms is not None:
            norms.append(normed.detach())
        update = normed * draw(200 + 2 * i + part, x.shape[-1]).to(x.device)
        x = gated_residual(x, update, gate, mask)
    return x


def ref_block_pass(x, rows, i):
    factor1, gate1, factor2, gate2 = ref_block_modulation(rows)
    for part, factor, gate in ((0, factor1, gate1), (1, factor2, gate2)):
        vector = draw(200 + 2 * i + part, x.shape[-1]).to(FP64)
        x = ref_residual(x, rounded(operand(ref_norm(x, factor)) * vector), gate)
    return x


def shared_inputs(device):
    """What the 32 blocks share, and how they get their rows from it."""
    if device == "cpu":
        return [draw(110, BATCH + 1, 4 * WIDTH)], lambda rows: fan_out(rows, BLOCKS)
    return projection_inputs(BATCH + 1), lambda *a: shared_modulation(*a, blocks=BLOCKS)


def project(*shared):
    return shared[0] if len(shared) == 1 else wan_token_linear(F.silu(shared[0]), shared[1])


def shared_gradients(inputs, blocks):
    """The expected gradients of the shared inputs: an ordered FP32 sum, then one projection.

    Each row must get a gradient: those of the two samples and that of t = 0.
    """
    total = torch.zeros_like(blocks[0], dtype=FP32)
    for grad in blocks:
        total = total + grad.float()
    grads = run(lambda *a: project(*a) * 1, inputs, total.to(BF16))[1:]
    for row in grads[0]:
        assert row.isfinite().all() and row.count_nonzero() > 0.9 * len(row)
    return grads


def test_32_blocks_in_any_order(rows_device):
    """Blocks with their own states, so that only the order of execution changes."""
    mask = MASK.to(rows_device)
    states = [state_and_rows(300 + 5 * i, rows_device, width=WIDTH) for i in range(BLOCKS)]
    inputs, split = shared_inputs(rows_device)

    def gradients(split, order, reentrant=None):
        leaves = [x.detach().clone().requires_grad_() for x in inputs]
        parts, outputs = split(*leaves), []
        for i in order:
            args = (states[i][0].clone().requires_grad_(), parts[i], i, mask)
            if reentrant is None:
                outputs.append(block_pass(*args))
            else:
                outputs.append(checkpoint(block_pass, *args, use_reentrant=reentrant))
        torch.autograd.backward(outputs, [states[i][3] for i in order])
        return [leaf.grad.cpu() for leaf in leaves]

    parts, alone = split(*inputs), []
    for i, (x, _, _, cotangent) in enumerate(states):
        assert torch.equal(parts[i], project(*inputs))
        alone.append(run(lambda r, x=x, i=i: block_pass(x, r, i, mask), [parts[i]], cotangent)[1])
    expected = shared_gradients(inputs, alone)
    for name, order in ORDERS.items():
        for reentrant in (None, False, True):
            actual = gradients(split, order, reentrant)
            for a, b in zip(actual, expected, strict=True):
                assert a.dtype == BF16 and torch.equal(a, b), (name, reentrant)

    def plain(*leaves):
        return (project(*leaves) * 1,) * BLOCKS

    runs = [gradients(plain, ORDERS[name]) for name in ("forwards", "backwards")]
    for a, b in zip(*runs, strict=True):
        assert not torch.equal(a, b)


@needs_projection
def test_result_i_is_block_i():
    """The gradients add up by the index of the result. Here another order gives other bits."""
    inputs = projection_inputs(BATCH + 1)
    grads = torch.full((BLOCKS, BATCH + 1, 4 * WIDTH), 2.0**-26, dtype=BF16)
    generator = torch.Generator().manual_seed(115)
    grads[0] = 1 + torch.randint(128, grads[0].shape, generator=generator) / 128
    grads[1] = 2.0**-8  # half a BF16 step: the terms after it are lost, those before it are not
    grads = (grads * draw(116, *grads[0].shape).sign()).cuda()
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    actual = torch.autograd.grad(shared_modulation(*leaves, blocks=BLOCKS), leaves, tuple(grads))
    expected, reverse = (shared_gradients(inputs, g) for g in (grads, grads.flip(0)))
    for a, b, wrong in zip(actual, expected, reverse, strict=True):
        assert torch.equal(a.cpu(), b) and not torch.equal(b, wrong)


def test_32_blocks(rows_device):
    """A chain of blocks: the shared gradients are the ordered sum of the block gradients.

    The chain is compared in bits. Its error against FP64 is printed, because the chain
    amplifies each rounding, also those of the reference; each operation is graded above.
    """
    mask = MASK.to(rows_device)
    x, _, _, cotangent = state_and_rows(120, rows_device, width=WIDTH)
    inputs, split = shared_inputs(rows_device)

    def chain(reentrant=None):
        first, *leaves = (t.detach().clone().requires_grad_() for t in (x, *inputs))
        parts, state = split(*leaves), first
        for i, part in enumerate(parts):
            part.retain_grad()
            if reentrant is None:
                state = block_pass(state, part, i, mask)
            else:
                state = checkpoint(block_pass, state, part, i, mask, use_reentrant=reentrant)
        state.backward(cotangent)
        grads = [leaf.grad.cpu() for leaf in (first, *leaves)]
        return [state.detach().cpu(), *grads], [part.grad for part in parts]

    results, blocks = chain()
    assert all(map(torch.equal, results[2:], shared_gradients(inputs, blocks)))
    for reentrant in (False, True):
        assert all(map(torch.equal, chain(reentrant)[0], results)), reentrant

    def exact(x, *shared):
        rows = shared[0] if len(shared) == 1 else ref_projection(*shared)
        for i in range(BLOCKS):
            x = ref_block_pass(x, operand(rows), i)
        return x

    names = ["output", "x gradient", *(["rows"] if len(inputs) == 1 else ["temb", "weight"])]
    for name, a, b in zip(names, results, reference(exact, [x, *inputs], cotangent), strict=True):
        judgment = "forward_accuracy" if name == "output" else "gradient_accuracy"
        errors = [ratio(a, b, op, judgment) for op in ("elementwise", "reduction")]
        print("32 blocks, {}: x {:.2f} elementwise, x {:.2f} reduction".format(name, *errors))


def test_tanh_once_per_step(device):
    """An engine may keep the four values of a block for the whole step."""
    mask = MASK.to(device)
    x, _, rows, _ = state_and_rows(130, device, width=WIDTH)
    kept = block_modulation(rows)

    def chain(modulation):
        state, norms = x, []
        for i in range(BLOCKS):
            state = block_pass(state, rows, i, mask, norms, modulation)
        return [state, *norms]

    each, once = chain(block_modulation), chain(lambda rows: kept)
    assert len(each) == 1 + 2 * BLOCKS and all(map(torch.equal, each, once))

    # tanh kept in FP32 until the product
    update = modulated_norm(x, kept.attn_factor, mask)
    gate = by_token(rows.chunk(4, -1)[1].float().tanh(), mask, TOKENS)
    late = x + (update.float() * gate).to(BF16)
    right = gated_residual(x, update, kept.attn_gate, mask)
    print(f"wrong, tanh kept in FP32: {changed(late, right.to(FP64)):.2%} changed")
    assert changed(late, right.to(FP64)) > CHANGED


# Diffusers


class Stub(torch.nn.Module):
    """Stands for attention or the feed-forward. Keeps its input and scales it."""

    def __init__(self, vector):
        super().__init__()
        self.vector = vector

    def forward(self, hidden_states, **kwargs):
        self.seen = hidden_states
        return hidden_states * self.vector


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("target", [16, 1024, 4096])
def test_diffusers_block(rows_device, target, masked):
    """The real block and final norm of Diffusers 0.43.0 give the same bits for the same rows."""
    name = "diffusers.models.transformers.transformer_qwenimage21"
    pinned = pytest.importorskip(name, reason="needs Diffusers 0.43.0")
    if rows_device == "cpu" and target > 16:
        pytest.skip("the size of a real image runs on CUDA")
    width, tokens = (SMALL if rows_device == "cpu" else WIDTH), 50 + target
    x, _, rows, _ = state_and_rows(140, rows_device, BATCH + masked, tokens, width)
    mask = torch.arange(tokens, device=rows_device) >= 50 if masked else None
    vectors = [draw(145 + i, width).to(rows_device) for i in range(2)]
    with torch.device("meta"):
        block = pinned.QwenImage21TransformerBlock(width, width // 128, 128)
    block.attn, block.img_mlp = map(Stub, vectors)
    output = block(x, rows, target_token_mask=mask)
    expected = (block.attn.seen, block.img_mlp.seen, output)

    def ours(attn_factor, attn_gate, ffn_factor, ffn_gate):
        first = modulated_norm(x, attn_factor, mask)
        state = gated_residual(x, first * vectors[0], attn_gate, mask)
        second = modulated_norm(state, ffn_factor, mask)
        return first, second, gated_residual(state, second * vectors[1], ffn_gate, mask)

    m = block_modulation(rows)
    actual = ours(m.attn_factor, m.attn_gate, m.ffn_factor, m.ffn_gate)
    swapped = ours(m.ffn_factor, m.ffn_gate, m.attn_factor, m.attn_gate)
    for a, wrong, b in zip(actual, swapped, expected, strict=True):
        assert torch.equal(a, b) and not torch.equal(wrong, b)

    if rows_device == "cuda":
        temb, weight = projection_inputs(BATCH + masked, width, seed=150)
        with torch.device("meta"):
            norm = pinned.QwenImage21AdaLayerNormContinuous(width, width)
        # Both get the rows of one projection, because the native BF16 linear depends on the card.
        norm.linear.forward = lambda silu: wan_token_linear(silu, weight)
        actual = final_norm(x, temb, weight, mask)
        assert torch.equal(actual, norm(x, temb, mask))
        norm.linear.forward = lambda silu: F.linear(silu, weight)
        share = (actual != norm(x, temb, mask)).double().mean()
        print(f"final norm with the native projection: {share:.3%} of the elements differ")


# Refused inputs


@pytest.mark.parametrize("name", ["norm", "residual"])
def test_refused_inputs(device, name):
    x, y, rows, _ = state_and_rows(160, device)
    rows, mask = rows[:, :SMALL], MASK.to(device)

    def call(x=x, rows=rows, mask=mask, y=y):
        if name == "norm":
            return modulated_norm(x, rows, mask)
        return gated_residual(x, y, rows, mask)

    call(), call(rows=rows[:2], mask=None)  # accepted
    dtypes = [{"x": x.float()}, {"rows": rows.float()}, {"mask": mask.int()}]
    shapes = [
        {"x": x[0]},
        {"rows": rows[:2]},  # Diffusers gives the one real row to both samples
        {"rows": rows[:1]},
        {"rows": rows[:, :-1]},
        {"rows": rows[:, :1]},
        {"rows": rows[None]},
        {"mask": None},
        {"rows": rows[:1], "mask": None},
        {"mask": mask[:-1]},
        {"mask": mask[:1]},
        {"mask": mask.expand(BATCH, -1)},
        {"x": x[:, :0], "y": y[:, :0], "mask": mask[:0]},
        {"x": x[:0], "y": y[:0], "rows": rows[2:]},
    ]
    if name == "residual":
        dtypes.append({"y": y.float()})
        shapes += [{"y": wrong} for wrong in (y[:, :1], y[:1], y[..., :1], y[0])]
    if device == "cuda":
        shapes += [{"rows": rows.cpu()}, {"mask": MASK}]
        shapes += [{"y": y.cpu()}] if name == "residual" else []
    for error, cases in ((TypeError, dtypes), (ValueError, shapes)):
        for case in cases:
            with pytest.raises(error):
                call(**case)


def test_refused_rows(device):
    rows = draw(165, 3, 4 * SMALL).to(device)
    block_modulation(rows)  # accepted
    with pytest.raises(TypeError):
        block_modulation(rows.float())
    for wrong in (rows[0], rows[None], rows[:, :-1], rows[:0], rows[:, :0]):
        with pytest.raises(ValueError):
            block_modulation(wrong)


@needs_projection
def test_refused_projection_inputs():
    temb, weight = projection_inputs(3)
    own, mask = weight[:WIDTH], MASK.cuda()
    x = draw(170, BATCH, TOKENS, WIDTH).cuda()

    def rows(temb=temb, weight=weight, blocks=1):
        return shared_modulation(temb, weight, blocks=blocks)

    def norm(x=x, temb=temb, weight=own, mask=mask):
        return final_norm(x, temb, weight, mask)

    rows(), norm(), norm(temb=temb[:2], mask=None)  # accepted
    dtypes = [
        (rows, {"temb": temb.float()}),
        (rows, {"weight": weight.float()}),
        (norm, {"x": x.float()}),
        (norm, {"temb": temb.float()}),
        (norm, {"weight": own.float()}),
        (norm, {"mask": mask.int()}),
    ]
    shapes = [
        (rows, {"temb": temb[0]}),
        (rows, {"temb": temb[None]}),
        (rows, {"temb": temb[:, :-1]}),
        (rows, {"weight": own}),
        (rows, {"weight": weight[:, :-1]}),
        (rows, {"blocks": 0}),
        (rows, {"blocks": -1}),
        (norm, {"temb": temb[:2]}),
        (norm, {"temb": temb[:1], "mask": None}),
        (norm, {"mask": None}),
        (norm, {"weight": weight}),
        (norm, {"mask": mask[:-1]}),
    ]
    for error, cases in ((TypeError, dtypes), (ValueError, shapes)):
        for call, case in cases:
            with pytest.raises(error):
                call(**case)


def check_compiled(call, inputs, *args):
    """``call`` compiled has the bits and the gradients of ``call``; a full graph is refused."""

    def flat(call):
        def joined(*inputs):
            output = call(*inputs, *args)
            return output if isinstance(output, torch.Tensor) else torch.cat(tuple(output))

        return joined

    with torch.no_grad():
        cotangent = draw(209, *flat(call)(*inputs).shape)
    eager = run(flat(call), inputs, cotangent)
    torch.compiler.reset()  # an earlier compiled version would be used again
    with pytest.raises(torch._dynamo.exc.TorchDynamoException):
        torch.compile(call, fullgraph=True)(*inputs, *args)
    torch.compiler.reset()
    try:
        compiled = run(flat(torch.compile(call)), inputs, cotangent)
    except torch._dynamo.exc.BackendCompilerFailed:  # no C++ compiler or setuptools
        pytest.skip("torch.compile cannot build code here")
    assert all(map(torch.equal, compiled, eager))


def test_compiled_bits(device):
    """``torch.compile`` joins BF16 operations and drops the roundings between them.

    The functions are compiled directly and as a part of a caller with BF16 operations.
    """
    x, update, rows, _ = state_and_rows(200, device)
    mask, values = MASK.to(device), rows[:, :SMALL].tanh()
    check_compiled(block_modulation, [rows])
    check_compiled(modulated_norm, [x[:, :9], values[:2]])
    check_compiled(gated_residual, [x[:, :9], update[:, :9], values[:2]])

    def block(x, update, rows, more):
        m = block_modulation(rows + more)
        return gated_residual(x + update, modulated_norm(x, m.attn_factor, mask), m.attn_gate, mask)

    check_compiled(block, [x, update, rows, rows.flip(0)])


@needs_projection
def test_compiled_projection_bits():
    x, _, _, _ = state_and_rows(210, "cuda")
    temb, weight = projection_inputs(BATCH, SMALL, seed=214)
    wide = projection_inputs(1, seed=216)[1]
    check_compiled(final_norm, [x, temb, weight])
    check_compiled(shared_modulation, [temb, wide], 2)

    def two_blocks(temb, more, weight):
        return torch.cat(shared_modulation(temb + more, weight, blocks=2))

    check_compiled(two_blocks, [temb, temb.flip(0), wide])
