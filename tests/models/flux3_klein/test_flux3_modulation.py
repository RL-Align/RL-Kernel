# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FLUX.3 Image Klein modulation against FP64 with the same rounding points.

The reference is written from ``modeling.py`` of radixark/miles_diffusion 300da2ae78bf. At most
1 % of the output elements may differ from it, because the tolerance tiers accept most missing
roundings.
"""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.flux3_klein import modulation
from rl_engine.models.flux3_klein.modulation import (
    final_norm,
    gated_update,
    modulated_norm,
    stream_modulation,
)

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
H = 3072
IMAGE, TEXTS = 4096, (37, 512)
CHANGED = 0.01  # RFC #1477 row 10
CONTRACT = load_contract()


def draw(seed, *shape, rms=1.0):
    """Drawn on the CPU, so that every card gets the same values."""
    values = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return (values * rms).to(BF16).cuda()


def projection_weight(seed, chunks):
    """SiLU of a unit normal has a mean square of 0.36, so the projection has an RMS near 1."""
    return draw(seed, chunks * H, H, rms=(0.36 * H) ** -0.5)


def joint_index():
    """Two samples packed along the tokens: image (row 0), then text (row 1)."""
    parts = [torch.cat([torch.zeros(IMAGE), torch.ones(text)]) for text in TEXTS]
    return torch.cat(parts).long().cuda()[None]


def run(call, inputs, cotangent):
    """The output and the gradient of each input."""
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    output = call(*leaves)
    return [output.detach(), *torch.autograd.grad(output, leaves, cotangent.to(output.dtype))]


def reference(call, inputs, cotangent):
    return run(call, [x.double() for x in inputs], cotangent)


# Comparisons


def ratio(actual, expected, op="elementwise", judgment="forward_accuracy", dtype=BF16):
    """Largest error as a share of the tier. A value that is not finite is infinitely wrong."""
    assert (actual.dtype, expected.dtype) == (dtype, FP64) and actual.shape == expected.shape
    if not (actual.isfinite().all() and expected.isfinite().all()):
        return float("inf")
    tier = resolve_tolerance(CONTRACT, judgment=judgment, op_class=op, dtype=str(dtype)[6:])
    limit = tier.atol + tier.rtol * expected.abs()
    return ((actual.double() - expected).abs() / limit).max().item()


def changed(actual, expected):
    """Share of the elements that differ from the rounded reference. Not finite counts as all."""
    assert (actual.dtype, expected.dtype) == (BF16, FP64) and actual.shape == expected.shape
    assert actual.numel() >= 10_000
    if not (actual.isfinite().all() and expected.isfinite().all()):
        return 1.0
    return (actual != expected.to(BF16)).double().mean().item()


def with_nan(x):
    x = x.clone()
    x.view(-1)[x.numel() // 2] = float("nan")
    return x


def check_changed(name, actual, expected, wrong):
    """At most 1 % of ``actual`` differs from ``expected``, and more of each wrong version."""
    share = changed(actual, expected)
    print(f"{name}: {share:.4%} changed")
    assert share <= CHANGED, name
    assert changed(actual, with_nan(expected)) > CHANGED, name
    for label, value in {"a NaN": with_nan(actual), **wrong}.items():
        share = changed(value.to(BF16), expected)
        print(f"wrong, {label}: {share:.2%} changed, x {ratio(value.to(BF16), expected):.2f}")
        assert share > CHANGED or label == "a NaN" and share == 1, (name, label)


def check_tier(name, actual, expected, op="elementwise"):
    error = ratio(actual, expected, op)
    print(f"{name}: x {error:.3f} of the {op} tier")
    assert error <= 1, name
    assert ratio(with_nan(actual), expected, op) > 1 < ratio(actual, with_nan(expected), op), name


def check_count(name, actual, expected, wrong, op="elementwise"):
    check_changed(name, actual, expected, wrong)
    check_tier(name, actual, expected, op)


def check_fp32(name, actual, public, expected):
    """The value before the rounding holds the FP32 tier, which a rounded value misses."""
    error = ratio(actual, expected, dtype=FP32)
    print(f"{name} before the rounding: x {error:.3f} of the FP32 tier")
    assert error <= 1 and torch.equal(actual.to(BF16), public), name
    assert ratio(public.float(), expected, dtype=FP32) > 1, name


def grade(name, actual, expected, op="elementwise", wrong=None):
    """The gradient holds the tier with the reference scaled to an RMS of 1.

    A zero, halved, 1.1-times or NaN gradient misses, and so does each of ``wrong``.
    """
    scale = expected.square().mean().rsqrt()
    actual, expected = (actual.double() * scale).to(BF16), expected * scale

    def error(x, ref=expected):
        return ratio(x, ref, op, "gradient_accuracy")

    print(f"{name} gradient: x {error(actual):.3f} of the {op} tier")
    assert error(actual) <= 1, name
    for factor in (0, 0.5, 1.1):
        assert error(actual * factor) > 1, (name, factor)
    assert error(with_nan(actual)) > 1 and error(actual, with_nan(expected)) > 1, name
    for label, value in (wrong or {}).items():
        value = (value.double() * scale).to(BF16)
        print(f"wrong {name} gradient, {label}: x {error(value):.2f}")
        assert error(value) > 1, (name, label)


# FP64 reference


def rounded(x):
    """``x`` rounded to BF16, with the gradient of ``x``."""
    return x + (x.detach().to(BF16).double() - x.detach())


def ref_layer_norm(x, eps=1e-6):
    x = x - x.mean(-1, keepdim=True)
    return x / (x.square().mean(-1, keepdim=True) + eps).sqrt()


def by_token(rows, index=None):
    """Shift, scale and gate of each token: of one packed batch, or of one row per sample."""
    picked = rows[:, None] if index is None else rows[index[0]][None]
    return picked.chunk(3, -1)


def ref_projection(vec, weight):
    return rounded(F.silu(vec)) @ weight.mT


def ref_norm(x, rows, index=None):
    shift, scale, _ = by_token(rows, index)
    return ref_layer_norm(x) * (1 + scale) + shift


def ref_gate(x, attention, ffn, rows, index=None):
    return x + by_token(rows, index)[2] * rounded(attention + ffn)


def ref_final(x, vec, weight):
    shift, scale = (rounded(ref_projection(vec, w))[:, None] for w in weight.chunk(2))
    return rounded(rounded(ref_layer_norm(x)) * rounded(1 + scale)) + shift


# Rounding points and gradients


def sample_rows_gradient(call, ref, streams):
    """The rows gradient of ``call`` without an index, and its FP64 value."""
    inputs = [draw(seed, 3, 64, H) for seed in range(41, 41 + streams)] + [draw(44, 3, 3 * H)]
    cotangent = draw(45, 3, 64, H)
    return run(call, inputs, cotangent)[-1], reference(ref, inputs, cotangent)[-1]


def check_projection():
    vec, weight = draw(11, 8, H), projection_weight(12, 3)
    cotangent = draw(13, 8, 3 * H)
    actual = run(lambda v, w: stream_modulation(v, w, 1)[0], [vec, weight], cotangent)
    expected = reference(ref_projection, [vec, weight], cotangent)
    joined = F.silu(vec.double()) @ weight.double().mT
    no_silu = vec.double() @ weight.double().mT
    wrong = {"SiLU joined with the projection": joined, "no SiLU": no_silu}
    check_count("projection", actual[0], expected[0], wrong, "reduction")
    grade("vec", actual[1], expected[1], "reduction")
    grade("weight", actual[2], expected[2], "reduction")


def check_norm():
    x, rows, index = draw(1, 1, joint_index().shape[1], H), draw(2, 2, 3 * H), joint_index()
    x[0, 0] *= 2.0**-10  # variance near epsilon
    cotangent = draw(3, *x.shape)
    cotangent[0, 0] *= 2.0**-10  # its x gradient would set the scale of all others
    actual = run(lambda x, rows: modulated_norm(x, rows, index), [x, rows], cotangent)
    expected = reference(lambda x, rows: ref_norm(x, rows, index), [x, rows], cotangent)
    y, ref = actual[0], expected[0]

    normed = ref_layer_norm(x.double())
    shift, scale, _ = by_token(rows.double(), index)
    wrong = {
        "LayerNorm rounded first": rounded(normed) * (1 + scale) + shift,
        "1 + scale rounded": normed * rounded(1 + scale) + shift,
        "product rounded": rounded(normed * (1 + scale)) + shift,
        "shift and scale swapped": normed * (1 + shift) + scale,
    }
    check_count("modulated_norm", y, ref, wrong)
    y32 = modulated_norm(x, rows, index, out_dtype=FP32)
    check_fp32("modulated_norm", y32, y, ref)

    assert ratio(y[0, 0], ref[0, 0]) <= 1
    other_eps = ref_layer_norm(x[0, 0].double(), 1e-5) * (1 + scale[0, 0]) + shift[0, 0]
    assert ratio(other_eps.to(BF16), ref[0, 0]) > 1

    text = index[0] == 1
    image_row = ref_norm(x.double(), rows.double(), torch.zeros_like(index))
    check_count("text tokens", y[:, text], ref[:, text], {"the image row": image_row[:, text]})

    grade("x", actual[1], expected[1])
    per_sample = sample_rows_gradient(modulated_norm, ref_norm, 1)
    for got, want in ((actual[2], expected[2]), per_sample):
        for name, part in (("shift", slice(0, H)), ("scale", slice(H, 2 * H))):
            grade(name, got[:, part], want[:, part])
        assert not got[:, 2 * H :].any()


def check_gate():
    index = joint_index()
    x, attention, ffn = (draw(seed, 1, index.shape[1], H) for seed in (4, 5, 6))
    rows, cotangent = draw(7, 2, 3 * H), draw(8, *x.shape)
    inputs = [x, attention, ffn, rows]
    actual = run(lambda *a: gated_update(*a, index), inputs, cotangent)
    expected = reference(lambda *a: ref_gate(*a, index), inputs, cotangent)
    y, ref = actual[0], expected[0]

    x64, a64, f64, gate = x.double(), attention.double(), ffn.double(), by_token(rows, index)[2]
    gate = gate.double()
    wrong = {
        "sum not rounded": x64 + gate * (a64 + f64),
        "product rounded": x64 + rounded(gate * rounded(a64 + f64)),
        "one gate for each branch": rounded(x64 + gate * a64) + gate * f64,
    }
    check_count("gated_update", y, ref, wrong)
    y32 = gated_update(*inputs, index, out_dtype=FP32)
    check_fp32("gated_update", y32, y, ref)

    text = index[0] == 1
    image_row = ref_gate(*(t.double() for t in inputs), torch.zeros_like(index))
    check_count("text tokens", y[:, text], ref[:, text], {"the image row": image_row[:, text]})

    for name, got, want in zip(("x", "attention", "ffn"), actual[1:], expected[1:]):
        grade(name, got, want)
    per_sample = sample_rows_gradient(gated_update, ref_gate, 3)
    for got, want in ((actual[4], expected[4]), per_sample):
        grade("gate", got[:, 2 * H :], want[:, 2 * H :])
        assert not got[:, : 2 * H].any()


def final_norm_parts(x, vec, weight):
    """``final_norm`` with what its two projections and its LayerNorm returned."""
    seen = {"token_linear": [], "wan_adaln_modulate": []}
    with pytest.MonkeyPatch.context() as patch:
        for name in seen:

            def record(*args, name=name, function=getattr(modulation, name), **kwargs):
                seen[name].append(function(*args, **kwargs))
                return seen[name][-1]

            patch.setattr(modulation, name, record)
        y = final_norm(x, vec, weight)
    shift, scale = seen["token_linear"]
    return y, torch.cat((shift, scale), -1), seen["wan_adaln_modulate"][0][0]


def final_x_gradient(x, cotangent, shift, scale):
    """The FP64 x gradient of the final norm for a given shift and scale, and wrong versions."""
    x = x.requires_grad_()
    normed = rounded(ref_layer_norm(x))
    y = rounded(normed * rounded(1 + scale)) + shift
    expected = torch.autograd.grad(y, x, cotangent, retain_graph=True)[0]
    factor = cotangent * rounded(1 + scale)
    std = (x.detach().var(-1, correction=0, keepdim=True) + 1e-6).sqrt()
    wrong = {
        "no 1 + scale": torch.autograd.grad(normed, x, cotangent)[0],
        "no mean term": expected + factor.mean(-1, keepdim=True) / std,
    }
    return expected, wrong


def check_final_at(seed, samples=1):
    x, vec = draw(seed, samples, IMAGE, H), draw(seed + 1, samples, H)
    weight = projection_weight(seed + 2, 2)
    x[0, 0] *= 2.0**-10  # variance near epsilon
    cotangent = draw(seed + 3, *x.shape)
    cotangent[0, 0] *= 2.0**-10  # its x gradient would set the scale of all others
    actual = run(final_norm, [x, vec, weight], cotangent)
    expected = reference(ref_final, [x, vec, weight], cotangent)
    x64, vec64, weight64 = x.double(), vec.double(), weight.double()

    # Against FP64 end to end a correct run can miss the tier: the three parts get their own checks.
    y, projected, normed = final_norm_parts(x, vec, weight)
    projection, exact_norm = ref_projection(vec64, weight64), ref_layer_norm(x64)
    check_tier("projection", projected, projection, "reduction")
    assert ratio((vec64 @ weight64.mT).to(BF16), projection, "reduction") > 1
    check_tier("LayerNorm", normed, exact_norm)
    assert ratio(ref_layer_norm(x64, 1e-5).to(BF16), exact_norm) > 1
    our_shift, our_scale = projected.double()[:, None].chunk(2, -1)
    from_ours = rounded(normed.double() * rounded(1 + our_scale)) + our_shift
    check_tier("product and sum", y, from_ours)
    swapped = rounded(normed.double() * rounded(1 + our_shift)) + our_scale
    assert ratio(swapped.to(BF16), from_ours) > 1

    shift, scale = (rounded(ref_projection(vec64, w))[:, None] for w in weight64.chunk(2))
    rounded_norm, factor = rounded(exact_norm), rounded(1 + scale)
    wrong = {
        "1 + scale not rounded": rounded(rounded_norm * (1 + scale)) + shift,
        "LayerNorm not rounded": rounded(exact_norm * factor) + shift,
        "the rounding of a block": exact_norm * (1 + scale) + shift,
        "shift and scale swapped": ref_final(x64, vec64, torch.cat(weight64.chunk(2)[::-1])),
        "the vector of the text": ref_final(x64, draw(seed + 4, samples, H).double(), weight64),
    }
    check_changed("final_norm", actual[0], expected[0], wrong)
    # A step of the projection moves the x gradient as it moves the output.
    x_gradient, wrong = final_x_gradient(x64, cotangent.double(), our_shift, our_scale)
    grade("x", actual[1], x_gradient, wrong=wrong)
    grade("vec", actual[2], expected[2], "reduction")
    grade("weight", actual[3], expected[3], "reduction")


def check_final():
    # 9100987: the two parts of the vector gradient nearly cancel, past the elementwise tier.
    for seed, samples in ((21, 1), (2021, 2), (9100987, 2)):
        check_final_at(seed, samples)


CASES = {
    "projection": check_projection,
    "norm": check_norm,
    "gate": check_gate,
    "final": check_final,
}


@pytest.mark.parametrize("name", CASES)
def test_rounding_points(name):
    CASES[name]()


# Rows, block order, contexts and rejected inputs


def test_rows():
    """A token has the same bits with a shared row or its own, and alone or in a batch."""
    index = joint_index()
    tokens = index.shape[1]
    x, attention, ffn = (draw(seed, 1, tokens, H) for seed in (31, 32, 33))
    rows = draw(34, 2, 3 * H)
    normed = modulated_norm(x, rows, index)
    updated = gated_update(x, attention, ffn, rows, index)

    own = rows[index[0]]
    per_token = [t.view(tokens, 1, H) for t in (x, attention, ffn)]
    assert torch.equal(modulated_norm(per_token[0], own), normed.view(tokens, 1, H))
    assert torch.equal(gated_update(*per_token, own), updated.view(tokens, 1, H))

    other = index.clone()
    other[0, IMAGE] = 0  # one text token on the image row
    differs = (modulated_norm(x, rows, other) != normed).any(-1)
    assert differs[0].nonzero().tolist() == [[IMAGE]]

    split = IMAGE + TEXTS[0]
    for part in (slice(0, split), slice(split, tokens)):
        alone = modulated_norm(x[:, part], rows, index[:, part])
        assert torch.equal(alone, normed[:, part])
        alone = gated_update(x[:, part], attention[:, part], ffn[:, part], rows, index[:, part])
        assert torch.equal(alone, updated[:, part])

    batch, rows4 = draw(35, 2, 64, H), draw(36, 4, 3 * H)
    mixed = torch.stack([index[0, IMAGE - 32 : IMAGE + 32], index[0, IMAGE - 8 : IMAGE + 56]])
    together = modulated_norm(batch, rows4, mixed)
    gated = gated_update(batch, batch, batch, rows4, mixed)
    for i in range(2):
        one, its_rows, its_index = batch[i : i + 1], rows4[2 * i : 2 * i + 2], mixed[i : i + 1]
        assert torch.equal(together[i : i + 1], modulated_norm(one, its_rows, its_index))
        assert torch.equal(gated[i : i + 1], gated_update(one, one, one, its_rows, its_index))

    vec, weight = draw(37, 1, H), projection_weight(38, 2)
    count = 1024  # a native matmul changes bits at this row count
    shared = final_norm(x[:, :count], vec, weight)
    own_vec = final_norm(x[0, :count, None], vec.expand(count, H), weight)
    assert torch.equal(own_vec.view_as(shared), shared)

    wide = projection_weight(39, 3)
    one_row = stream_modulation(vec, wide, 1)[0]
    many = stream_modulation(vec.expand(count, H), wide, 1)[0]
    assert torch.equal(many, one_row.expand(count, -1))


@pytest.mark.parametrize("blocks", [5, 28])
def test_block_order(blocks):
    """The block gradients add up in block order, whatever the order of the loss terms."""
    vec, weight = draw(41, 2, H), projection_weight(42, 3)
    cotangents = [draw(50 + i, 2, 3 * H, rms=2.0 ** (i % 3)) for i in range(blocks)]
    # In column 0 the FP32 sum of all blocks depends on their order.
    cotangents[0][:, 0], cotangents[1][:, 0] = 2.0**30, -(2.0**30)

    def gradients(make_rows, order):
        v, w = (t.clone().requires_grad_() for t in (vec, weight))
        rows = make_rows(v, w)
        loss = 0
        for i in order:
            loss = loss + (rows[i] * cotangents[i]).sum()
        return torch.autograd.grad(loss, (v, w))

    def fanned(v, w):
        return stream_modulation(v, w, blocks)

    def plain(v, w):
        return (stream_modulation(v, w, 1)[0],) * blocks

    forwards, backwards = range(blocks), range(blocks)[::-1]
    ours = gradients(fanned, forwards)
    assert all(map(torch.equal, ours, gradients(fanned, backwards)))

    total = cotangents[0].float()
    for cotangent in cotangents[1:]:
        total = total + cotangent.float()
    once = run(lambda v, w: stream_modulation(v, w, 1)[0], [vec, weight], total.to(BF16))
    assert all(map(torch.equal, ours, once[1:]))

    wrong = [gradients(plain, order) for order in (forwards, backwards)]
    share = (wrong[0][1] != wrong[1][1]).double().mean().item()
    print(f"wrong, no fan_out: {share:.0%} of the weight gradients depend on the order")
    assert share > 0


def test_contexts():
    """torch.compile and BF16 autocast keep the bits; a second derivative is refused."""
    x, attention, ffn = (draw(seed, 1, 64, H) for seed in (61, 62, 63))
    rows, vec = draw(64, 2, 3 * H), draw(65, 1, H)
    wide, last = projection_weight(66, 3), projection_weight(67, 2)
    index = (torch.arange(64, device="cuda") % 2)[None]
    cases = [
        (stream_modulation, [vec, wide], lambda call, v, w: torch.cat(call(v, w, 2))),
        (modulated_norm, [x, rows], lambda call, x, r: call(x, r, index)),
        (gated_update, [x, attention, ffn, rows], lambda call, *a: call(*a, index)),
        (final_norm, [x, vec, last], lambda call, *a: call(*a)),
    ]
    for function, inputs, apply in cases:
        name = function.__name__

        def call(*a, function=function, apply=apply):
            return apply(function, *a)

        with torch.no_grad():
            cotangent = draw(68, *call(*inputs).shape)
        eager = run(call, inputs, cotangent)

        with torch.autocast("cuda", BF16):
            assert all(map(torch.equal, run(call, inputs, cotangent), eager)), name

        leaves = [t.clone().requires_grad_() for t in inputs]
        with pytest.raises(RuntimeError, match="create_graph"):
            torch.autograd.grad(call(*leaves), leaves, cotangent, create_graph=True)

        torch.compiler.reset()  # an earlier compiled version would be used again
        compiled = torch.compile(function)
        try:
            results = run(lambda *a: apply(compiled, *a), inputs, cotangent)
        except torch._dynamo.exc.BackendCompilerFailed:  # no C++ compiler or setuptools
            pytest.skip("torch.compile cannot build code here")
        assert all(map(torch.equal, results, eager)), name


ZERO = torch.zeros(2, 4, H, dtype=BF16)
ROWS = torch.zeros(2, 3 * H, dtype=BF16)
VEC = torch.zeros(2, H, dtype=BF16)
INDEX = torch.zeros(2, 4, dtype=torch.long)
TWO_BANKS = torch.zeros(4, 3 * H, dtype=BF16)
BLOCK_WEIGHT = torch.zeros(3 * H, H, dtype=BF16)
FINAL_WEIGHT = torch.zeros(2 * H, H, dtype=BF16)

# (function, arguments, error, what follows the module in the message); a listed tensor stays on CPU
REJECTED = {
    "vec fp32": (stream_modulation, (VEC.float(), BLOCK_WEIGHT, 1), TypeError, "vec"),
    "vec 3-D": (stream_modulation, (VEC[None], BLOCK_WEIGHT, 1), ValueError, "vec"),
    "weight fp32": (stream_modulation, (VEC, BLOCK_WEIGHT.float(), 1), TypeError, "weight"),
    "weight of the final norm": (stream_modulation, (VEC, FINAL_WEIGHT, 1), ValueError, "weight"),
    "no block": (stream_modulation, (VEC, BLOCK_WEIGHT, 0), ValueError, "blocks"),
    "half a block": (stream_modulation, (VEC, BLOCK_WEIGHT, 1.5), ValueError, "blocks"),
    "blocks as a bool": (stream_modulation, (VEC, BLOCK_WEIGHT, True), ValueError, "blocks"),
    "norm x fp32": (modulated_norm, (ZERO.float(), ROWS), TypeError, "x"),
    "norm x 2-D": (modulated_norm, (ZERO[0], ROWS), ValueError, "x"),
    "norm rows fp32": (modulated_norm, (ZERO, ROWS.float()), TypeError, "rows"),
    "norm rows narrow": (modulated_norm, (ZERO, TWO_BANKS[:, :H]), ValueError, "rows"),
    "two rows each, no index": (modulated_norm, (ZERO, TWO_BANKS), ValueError, "rows"),
    "one row each, index": (modulated_norm, (ZERO, ROWS, INDEX), ValueError, "rows"),
    "index 2": (modulated_norm, (ZERO, TWO_BANKS, INDEX + 2), ValueError, "index"),
    "index -1": (gated_update, (ZERO, ZERO, ZERO, TWO_BANKS, INDEX - 1), ValueError, "index"),
    "index float": (modulated_norm, (ZERO, TWO_BANKS, INDEX.float()), TypeError, "index"),
    "index short": (modulated_norm, (ZERO, TWO_BANKS, INDEX[:, :3]), ValueError, "index"),
    "norm out fp16": (modulated_norm, (ZERO, ROWS, None, torch.float16), TypeError, "out_dtype"),
    "gate x fp32": (gated_update, (ZERO.float(), ZERO, ZERO, ROWS), TypeError, "x"),
    "gate rows of one": (gated_update, (ZERO, ZERO, ZERO, ROWS[:1]), ValueError, "rows"),
    "attention fp32": (gated_update, (ZERO, ZERO.float(), ZERO, ROWS), TypeError, "attention"),
    "attention broadcast": (gated_update, (ZERO, ZERO[:, :1], ZERO, ROWS), ValueError, "attention"),
    "ffn int": (gated_update, (ZERO, ZERO, ZERO.int(), ROWS), TypeError, "ffn"),
    "ffn short": (gated_update, (ZERO, ZERO, ZERO[:, :3], ROWS), ValueError, "ffn"),
    "ffn on the CPU": (gated_update, (ZERO, ZERO, [ZERO], ROWS), ValueError, "attention and ffn"),
    "final x fp32": (final_norm, (ZERO.float(), VEC, FINAL_WEIGHT), TypeError, "x"),
    "no sample": (final_norm, (ZERO[:0], VEC[:0], FINAL_WEIGHT), ValueError, "token linear"),
    "final vec fp32": (final_norm, (ZERO, VEC.float(), FINAL_WEIGHT), TypeError, "vec"),
    "one vec for two": (final_norm, (ZERO, VEC[:1], FINAL_WEIGHT), ValueError, "vec"),
    "weight of a block": (final_norm, (ZERO, VEC, BLOCK_WEIGHT), ValueError, "weight"),
}


@pytest.mark.parametrize("name", REJECTED)
def test_rejects(name):
    function, arguments, error, argument = REJECTED[name]
    arguments = [a.cuda() if isinstance(a, torch.Tensor) else a for a in arguments]
    arguments = [a[0] if isinstance(a, list) else a for a in arguments]
    with pytest.raises(error, match=rf"^FLUX\.3 modulation: {argument} "):
        function(*arguments)
