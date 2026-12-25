# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 Q/K RMSNorm, attention and head gate (RFC #1208 row 11).

An FP64 oracle grades each function on the tensors that it received, widened, for its value and its
gradients, in the WS1 tier that ``attention.py`` names. References are scaled to RMS 1. Set
``LTX2_REF`` to also compare bits with the pinned code. The GPU tests need row 07's approved card
and run at the shapes of the first milestone; ``-s`` shows their tables.

The approved kernels can miss the tier for the gradients of attention. The tests hold it for three
fixed seeds of independent Q and K with norm weights of 1; other seeds, larger weights and masks
that keep few keys can miss it. With correlated Q and K, or tokens that share a vector, the claim is
only that the bits are those of the pinned code. There the numbers are printed, the output stays in
its tier, and so does every tensor with the math kernel.
"""

from __future__ import annotations

import contextlib
import functools
import itertools

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.ltx import strict_probe
from rl_engine.models.ltx.attention import (
    AUDIO_HEADS,
    VIDEO_HEADS,
    AttentionInputError,
    HeadLayout,
    head_attention,
    head_gate,
    projected_rms_norm,
)
from rl_engine.models.ltx.strict_profile import (
    check_strict_run,
    pin_vendor_attention,
    record_routes,
    strict_environment,
)
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio
from tests.models.ltx.test_strict_cuda_profile import (
    DECLARED,
    ROUTES,
    manifest,
    needs_approved_gpu,
    needs_newer_torch,
    rejected,
)

EPS = 1e-6
BF16, FP32 = torch.bfloat16, torch.float32
# Heads, query tokens, key tokens.
SITES = {
    "video_self": (VIDEO_HEADS, 6144, 6144),
    "video_text": (VIDEO_HEADS, 6144, 1024),
    "audio_self": (AUDIO_HEADS, 126, 126),
    "audio_text": (AUDIO_HEADS, 126, 1024),
    "audio_to_video": (AUDIO_HEADS, 6144, 126),
    "video_to_audio": (AUDIO_HEADS, 126, 6144),
    "small_video": (VIDEO_HEADS, 48, 20),
    "small_audio": (AUDIO_HEADS, 31, 50),
    "small_square": (AUDIO_HEADS, 40, 40),
}
CPU_SITES = ("small_video", "small_audio")
P0_SITES = tuple(site for site in SITES if not site.startswith("small"))


def on_sites(cpu, cuda):
    cases = [("cpu", site) for site in cpu]
    cases += [pytest.param("cuda", site, marks=needs_approved_gpu) for site in cuda]
    return pytest.mark.parametrize("device, site", cases)


every_site = on_sites(CPU_SITES, P0_SITES)


@pytest.fixture(autouse=True)
def _environment(request, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    callspec = getattr(request.node, "callspec", None)
    on_cpu = callspec is not None and callspec.params.get("device") == "cpu"
    with contextlib.nullcontext() if on_cpu or needs_approved_gpu.args[0] else strict_environment():
        yield


# --- inputs, oracles and grading ----------------------------------------------------------------


def _random(device, seed):
    generator = torch.Generator(device).manual_seed(seed)
    return lambda *shape: torch.randn(*shape, generator=generator, device=device)


def _projections(device, site, batch=1, dtype=BF16):
    """Projected Q, K and V, gate logits, both norm weights, and a cotangent.

    The heads of Q and K have an RMS from 0.4 to 1.5. If all heads of each token had the same RMS,
    a norm over single heads would give the result of the full-width norm.
    """
    heads, queries, keys = SITES[site]
    random, width = _random(device, 5), heads.width
    spread = torch.linspace(0.4, 1.5, heads.heads, device=device).repeat_interleave(heads.dim_head)
    tensors = (
        random(batch, queries, width) * spread,
        random(batch, keys, width) * spread,
        random(batch, keys, width),
        random(batch, queries, heads.heads) * 2,
        1 + 0.2 * random(width),
        1 + 0.2 * random(width),
        random(batch, queries, width),
    )
    *inputs, cotangent = (x.bfloat16().to(dtype) for x in tensors)
    for x in inputs[:2]:
        rms = x.double().unflatten(-1, (heads.heads, -1)).square().mean((0, 1, 3)).sqrt()
        assert rms.max() > 2 * rms.min()
    cotangent[:, 0] = -0.0
    return inputs, cotangent


def _mask(kind, device, site, batch=1, dtype=BF16):
    """An additive bias: ``padding`` hides the last quarter of the keys, ``bias`` is fractional."""
    _, queries, keys = SITES[site]
    if kind == "none":
        return None
    if kind == "padding":
        mask = torch.zeros(batch, 1, 1, keys, device=device, dtype=dtype)
        mask[..., keys * 3 // 4 :] = torch.finfo(dtype).min
        return mask
    generator = torch.Generator(device).manual_seed(6)
    uniform = torch.rand(batch, 1, queries, keys, generator=generator, device=device)
    return uniform.clamp(min=0.05).log().to(dtype)


def _oracle_norm(x, weight, eps=EPS):
    return x * weight / (x.square().sum(-1, keepdim=True) / x.shape[-1] + eps).sqrt()


def _oracle_attention(q, k, v, heads, mask=None):
    """One head at a time. ``mask`` has all four axes."""
    outputs = []
    for head in range(heads.heads):
        part = slice(head * heads.dim_head, (head + 1) * heads.dim_head)
        scores = q[..., part] @ k[..., part].mT / heads.dim_head**0.5
        if mask is not None:
            scores = scores + mask[:, head % mask.shape[1]].double()
        weights = (scores - scores.detach().amax(-1, keepdim=True)).exp()
        outputs.append(weights / weights.sum(-1, keepdim=True) @ v[..., part])
    return torch.cat(outputs, -1)


def _oracle_gate(attended, logits, heads):
    return attended * (2 / (1 + (-logits).exp())).repeat_interleave(heads.dim_head, -1)


def _run(function, inputs, cotangent):
    """Return the value and the gradient of every input."""
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    value = function(*leaves)
    return [value.detach(), *torch.autograd.grad(value, leaves, cotangent.to(value.dtype))]


def _widened(function, inputs, cotangent):
    return _run(function, [x.double() for x in inputs], cotangent)


NORM_TIER = ("reduction",) * 3
ATTENTION_TIER = ("attention",) * 4
# The gradient of a logit sums over the channels of its head.
GATE_TIER = ("elementwise", "elementwise", "reduction")


def _ratios(actual, expected, tier):
    """Largest error over the allowed one, for the value and each gradient. Above 1 fails.

    A pass covers inputs with these statistics only, as correlated Q and K show.
    """
    judgments = ["forward_accuracy"] + ["gradient_accuracy"] * (len(tier) - 1)
    return [_tier_ratio(*x) for x in zip(actual, expected, tier, judgments, strict=True)]


def _missed(ratios):
    """The positions outside the tier. ``max`` would skip a NaN, which must always fail."""
    return [i for i, ratio in enumerate(ratios) if not ratio <= 1]


def _assert_tier_rejects_wrong_results(expected, dtype, tier, too_large=1.1):
    for scale in (0, 0.5, too_large):
        assert min(_ratios([(x * scale).to(dtype) for x in expected], expected, tier)) > 1, scale
    rounded = [x.to(dtype) for x in expected]
    for i, x in enumerate(rounded):
        broken = x.clone()
        broken[..., -1] = float("nan")
        assert _missed(_ratios([*rounded[:i], broken, *rounded[i + 1 :]], expected, tier)) == [i]


# --- the norm -----------------------------------------------------------------------------------


def _rl_kernel_norm(x, weight, heads, *, eps):
    rmsnorm = pytest.importorskip("rl_engine.backends.cuda.norm.rmsnorm")
    if not hasattr(rmsnorm._C, "rmsnorm_forward"):
        pytest.skip("needs the compiled extension")
    return rmsnorm.RMSNormCudaOp()(x, weight, eps=eps)


def _check_norm(norm, device, heads, tokens, scale=1.0, wrong_eps=()):
    """Grade a norm in BF16 and in FP32, on the same BF16 values."""
    random = _random(device, 1)
    spread = torch.linspace(0.4, 1.5, heads.width, device=device)
    x = (random(1, tokens, heads.width) * spread * scale).bfloat16()
    weight = (1 + 0.2 * random(heads.width)).bfloat16()
    cotangent = random(1, tokens, heads.width).bfloat16()
    expected = _widened(_oracle_norm, (x, weight), cotangent)
    results = []
    for dtype in (BF16, FP32):

        def run(weight, eps=EPS):
            call = functools.partial(norm, heads=heads, eps=eps)
            return _run(call, (x.to(dtype), weight.to(dtype)), cotangent)  # noqa: B023

        results.append(run(weight))
        assert all(result.dtype == dtype for result in results[-1])
        ratios = _ratios(results[-1], expected, NORM_TIER)
        assert not _missed(ratios), (dtype, ratios)
        _assert_tier_rejects_wrong_results(expected, dtype, NORM_TIER)
        no_weight = _ratios(run(torch.ones_like(weight)), expected, NORM_TIER)
        assert min(no_weight[:2]) > 1, no_weight  # the weight's own gradient does not depend on it
        for eps in wrong_eps:
            wrong = _ratios(run(weight, eps), expected, NORM_TIER)
            assert min(wrong) > 1, (dtype, eps, wrong)
    if device == "cuda" or not torch.__version__.startswith("2.4."):  # 2.4 rounds twice on the CPU
        assert all(_same_bits(fp32.bfloat16(), bf16) for bf16, fp32 in zip(*results))


CUDA_NORMS = [
    pytest.param("cuda", *shape, marks=needs_approved_gpu)
    for shape in ((VIDEO_HEADS, 6144), (VIDEO_HEADS, 1024), (AUDIO_HEADS, 126))
    + ((AUDIO_HEADS, 1024), (AUDIO_HEADS, 6144))
]
CPU_NORMS = [("cpu", VIDEO_HEADS, 48), ("cpu", AUDIO_HEADS, 31)]
every_norm = pytest.mark.parametrize("device, heads, tokens", CPU_NORMS + CUDA_NORMS)
LOW_ENERGY = {"scale": 2**-10, "wrong_eps": (1e-5, 1e-8)}


@every_norm
def test_norm_meets_its_tier(device, heads, tokens):
    _check_norm(projected_rms_norm, device, heads, tokens)


@every_norm
def test_norm_eps_on_low_energy_inputs(device, heads, tokens):
    """At an input RMS near 1 a wrong eps does not show."""
    _check_norm(projected_rms_norm, device, heads, tokens, **LOW_ENERGY)


@pytest.mark.parametrize("energy", [{}, LOW_ENERGY], ids=["rms-1", "low-energy"])
@pytest.mark.parametrize("device, heads, tokens", CUDA_NORMS)
def test_rl_kernel_norm_meets_the_same_tier(device, heads, tokens, energy):
    _check_norm(_rl_kernel_norm, device, heads, tokens, **energy)


def _values_that_depend_on_the_batch(norm, x, weight, cotangent, heads):
    """Compare each row of the last sample, and each sample, alone with the whole batch."""

    def run(*index):
        call = functools.partial(norm, weight=weight, heads=heads, eps=EPS)
        return _run(call, (x[index],), cotangent[index])

    full, last, integer = run(...), x.shape[0] - 1, {2: torch.int16, 4: torch.int32}[x.itemsize]
    rows = [run(slice(last, None), slice(i, i + 1)) for i in range(x.shape[1])]
    samples = [run(slice(i, i + 1)) for i in range(x.shape[0])]
    differing = []
    for alone, axis, batch in ((rows, 1, [y[last:] for y in full]), (samples, 0, full)):
        for parts, whole in zip(zip(*alone), batch):
            joined = torch.cat(parts, axis).view(integer)
            differing.append(int((joined != whole.view(integer)).sum()))
    return differing


@needs_approved_gpu
@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("norm", [projected_rms_norm, _rl_kernel_norm], ids=["fused", "rl-kernel"])
@pytest.mark.parametrize("heads, tokens", [(VIDEO_HEADS, 6144), (AUDIO_HEADS, 126)])
def test_norm_row_is_independent_of_its_batch(heads, tokens, norm, dtype):
    """Each row of the last sample, and each sample, has the same bits alone and in a batch of 3.

    This holds for the output and the input gradient. The gradient of the weight sums over the rows,
    so it is outside this check.
    """
    random = _random("cuda", 5)
    energy = 10 ** (1.5 * random(3, tokens, 1))
    x = (random(3, tokens, heads.width) * energy).to(dtype)
    weight, cotangent = (1 + 0.2 * random(heads.width)).to(dtype), random(*x.shape).to(dtype)
    differing = _values_that_depend_on_the_batch(norm, x, weight, cotangent, heads)
    print(f"{heads.width} x {tokens} {dtype}: values that depend on the batch {differing}")
    assert differing == [0] * 4

    def batch_statistic(x, weight, heads, *, eps):
        return norm(x, weight, heads, eps=eps * x[..., 0].numel())

    x, cotangent = x[:, :8], cotangent[:, :8]
    assert all(_values_that_depend_on_the_batch(batch_statistic, x, weight, cotangent, heads))


@pytest.mark.parametrize("heads", [VIDEO_HEADS, AUDIO_HEADS], ids=["video", "audio"])
def test_norm_inputs_are_checked(heads):
    x, weight = torch.ones(1, 3, heads.width, dtype=BF16), torch.ones(heads.width, dtype=BF16)
    assert projected_rms_norm(x, weight, heads, eps=EPS).shape == x.shape
    other = HeadLayout(heads.heads, heads.dim_head * 2)
    for bad_x, bad_weight, bad_heads, reason in (
        (None, weight, heads, "projected must be a tensor"),
        (x, None, heads, "weight must be a tensor"),
        (x[0], weight, heads, "projected must be"),
        (x[:, :0], weight, heads, "projected must be"),
        (x.int(), weight.int(), heads, "projected must be"),
        (x, weight, other, "projected must be"),
        (x, weight.float(), heads, "weight must be"),
        (x, weight[:1], heads, "weight must be"),
        (x, weight[None], heads, "weight must be"),
        (x, weight.to("meta"), heads, "weight must be"),
    ):
        with pytest.raises(AttentionInputError, match=reason):
            projected_rms_norm(bad_x, bad_weight, bad_heads, eps=EPS)
    # PyTorch would replace None by the epsilon of the dtype.
    for eps in (None, 0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(AttentionInputError, match="eps must be"):
            projected_rms_norm(x, weight, heads, eps=eps)


# --- attention ----------------------------------------------------------------------------------

SEEDS = (1, 2, 3)
TENSORS = ("output", "q", "k", "v")


def _attention_case(device, site, correlation, seed, masked, shared=(0, 0, 0)):
    """Normalized Q and K, V, the cotangent, the mask and the exact results.

    ``shared`` scales a random vector that is added to every token of Q, K and V before the norm.
    Audio self-attention gets a fractional bias, every other site a padding mask.
    """
    heads, queries, keys = SITES[site]
    random = _random(device, seed)
    q, noise = (random(1, tokens, heads.width).double() for tokens in (queries, keys))
    q = _oracle_norm(q, 1.0)
    k = q[:, torch.arange(keys, device=device) % queries]
    k = correlation * k + (1 - correlation**2) ** 0.5 * noise
    v = random(1, keys, heads.width)
    vectors = _random(device, 100 + seed)
    q, k, v = (x + scale * vectors(1, 1, heads.width) for x, scale in zip((q, k, v), shared))
    inputs = [_oracle_norm(q, 1.0).bfloat16(), _oracle_norm(k, 1.0).bfloat16(), v.bfloat16()]
    cotangent = random(1, queries, heads.width).bfloat16()
    kind = ("bias" if site == "audio_self" else "padding") if masked else "none"
    mask = _mask(kind, device, site)
    oracle = functools.partial(_oracle_attention, heads=heads, mask=mask)
    expected = _widened(oracle, inputs, cotangent)
    return heads, inputs, cotangent, mask, expected


def _judge_attention(attention, case, kernel, pinned=None, exempt=("q", "k")):
    """Return the failed checks and, for each tensor, the tier ratio and the relative L2 error.

    Without ``pinned``, every tensor must meet its tier. With it, every tensor must have the bits
    of that function, and the tensors in ``exempt`` need not meet the tier.
    """
    heads, inputs, cotangent, mask, expected = case

    def run(function):
        call = functools.partial(function, heads=heads, mask=mask)
        return _run(call, inputs, cotangent)

    with sdpa_kernel(SDPBackend.MATH) if kernel == "math" else contextlib.nullcontext():
        actual = run(attention)
    ratios = _ratios(actual, expected, ATTENTION_TIER)
    errors = [((x.double() - y).norm() / y.norm()).item() for x, y in zip(actual, expected)]
    failures = {TENSORS[i] for i in _missed(ratios)}
    if pinned is not None:
        failures -= set(exempt)
    if pinned is not None:
        reference = run(lambda *qkv, heads, mask: pinned(*qkv, heads.heads, mask))
        failures |= {
            f"{name} bits" for name, x, y in zip(TENSORS, actual, reference) if not _same_bits(x, y)
        }
    return failures, ratios, errors


def _sweep(device, site, correlations, pinned=lambda masked: None, shared=((0, 0, 0),), **judge):
    """Judge the approved kernels and the math kernel on the same inputs and print the ranges."""
    for correlation, vectors, masked in itertools.product(correlations, shared, (False, True)):
        rows = {"approved": [], "math": []}
        for seed in SEEDS:
            case = _attention_case(device, site, correlation, seed, masked, vectors)
            if seed == SEEDS[0]:
                _assert_tier_rejects_wrong_results(case[-1], BF16, ATTENTION_TIER)
            for kernel in rows:
                reference = pinned(masked) if kernel == "approved" else None
                failures, *numbers = _judge_attention(
                    head_attention, case, kernel, reference, **judge
                )
                where = (correlation, vectors, masked, seed, kernel)
                assert not failures, (where, failures, numbers)
                rows[kernel].append(numbers)
        for kernel, numbers in rows.items():
            ratios, errors = ([(min(x), max(x)) for x in zip(*row)] for row in zip(*numbers))
            cells = [
                f"{name} {a[0]:.2f}..{a[1]:.2f} L2 {b[0]:.1e}..{b[1]:.1e}"
                for name, a, b in zip(TENSORS, ratios, errors)
            ]
            where = f"{site} corr={correlation} {'masked' if masked else 'unmasked'} {kernel}"
            where += f" shared={vectors}" if any(vectors) else ""
            print(f"\n{where}: " + " | ".join(cells), end="")


@every_site
def test_attention_meets_its_tier(device, site):
    """Independent Q and K. A pass holds for these seeds only, see the module docstring."""
    _sweep(device, site, [0.0])


@on_sites(CPU_SITES, ["video_text", "audio_self"])
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_attention_tier_rejects_wrong_variants(device, site, masked):
    case = _attention_case(device, site, 0.0, SEEDS[0], masked)

    def doubled(heads):
        return HeadLayout(heads.heads // 2, heads.dim_head * 2)

    variants = {
        "half the heads": lambda q, k, v, heads, mask: head_attention(
            q, k, v, doubled(heads), mask
        ),
        "scale of 64": lambda q, k, v, heads, mask: head_attention(q * 2**0.5, k, v, heads, mask),
        "scale +10%": lambda q, k, v, heads, mask: head_attention(q * 1.1, k, v, heads, mask),
    }
    if masked:
        variants["no mask"] = lambda q, k, v, heads, mask: head_attention(q, k, v, heads)
    for name, variant in variants.items():
        failures, ratios, _ = _judge_attention(variant, case, "approved")
        assert failures == set(TENSORS), (name, ratios)


@pytest.mark.parametrize("heads", [VIDEO_HEADS, AUDIO_HEADS], ids=["video", "audio"])
@pytest.mark.parametrize(
    "shape", ["Tq Tk", "1 Tk", "B Tq Tk", "B 1 1 Tk", "B 1 Tq Tk", "B H Tq Tk"], ids=str
)
def test_mask_is_an_additive_bias(heads, shape):
    """A 2-D mask is ``[Tq, Tk]`` and a 3-D one ``[B, Tq, Tk]``, as in the pinned code."""
    queries, keys = 31, 126
    sizes = {"B": 2, "H": heads.heads, "Tq": queries, "Tk": keys, "1": 1}
    random = _random("cpu", 3)
    q, k = (_oracle_norm(random(2, t, heads.width), 1.0).bfloat16() for t in (queries, keys))
    v = random(2, keys, heads.width).bfloat16()
    mask = torch.rand(
        *(sizes[axis] for axis in shape.split()), generator=torch.Generator().manual_seed(4)
    )
    mask = mask.clamp(min=0.05).log().bfloat16()
    full = mask if mask.ndim == 4 else mask[:, None] if mask.ndim == 3 else mask[None, None]
    exact = _oracle_attention(q.double(), k.double(), v.double(), heads, full)
    assert _tier_ratio(head_attention(q, k, v, heads, mask), exact, "attention") <= 1
    split = (x.unflatten(-1, (heads.heads, -1)).transpose(1, 2) for x in (q, k, v))
    boolean = F.scaled_dot_product_attention(*split, attn_mask=full > -1).transpose(1, 2).flatten(2)
    assert not _tier_ratio(boolean, exact, "attention") <= 1


def test_attention_inputs_are_checked():
    heads = AUDIO_HEADS
    q, k = (torch.ones(2, tokens, heads.width, dtype=BF16) for tokens in (3, 5))
    mask = torch.zeros(3, 5, dtype=BF16)
    assert head_attention(q, k, k, heads, mask).shape == q.shape
    for args, reason in (
        ((None, k, k), "q must be a tensor"),
        ((q, k[:, :4], k), "one shape"),
        ((q, k, k[:, :4]), "one shape"),
        ((q[:1], k, k), "q has 1 samples"),
        ((q.unflatten(-1, (heads.heads, -1)).transpose(1, 2), k, k), "q must be"),
        ((q[..., :-1], k, k), "q must be"),
        ((q, k[..., :64], k[..., :64]), "k must be"),
        ((q[:, :0], k, k), "q must be"),
        ((q.int(), k.int(), k.int()), "q must be"),
        ((q, k.float(), k), "k must have"),
        ((q, k, k.float()), "v must have"),
        ((q, k, k.to("meta")), "v must have"),
    ):
        with pytest.raises(AttentionInputError, match=reason):
            head_attention(*args, heads)
    for bad, reason in (
        (0.0, "mask must be a tensor"),
        (mask == 0, "mask must have"),
        (mask.float(), "mask must have"),
        (mask.to("meta"), "mask must have"),
        (mask[0], "mask must broadcast"),
        (mask[None, None, None], "mask must broadcast"),
        (mask[:2], "mask must broadcast"),
        (mask[:, :4], "mask must broadcast"),
        (mask.expand(4, 3, 5), "mask must broadcast"),
        (mask.expand(2, 5, 3, 5), "mask must broadcast"),
    ):
        with pytest.raises(AttentionInputError, match=reason):
            head_attention(q, k, k, heads, bad)


# --- the gate -----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
@every_site
def test_gate_meets_its_tier(device, site, dtype):
    heads = SITES[site][0]
    (_, _, _, logits, *_), cotangent = _projections(device, site, dtype=dtype)
    attended = _random(device, 7)(*cotangent.shape).bfloat16().to(dtype)
    oracle = functools.partial(_oracle_gate, heads=heads)
    expected = _widened(oracle, (attended, logits), cotangent)

    def ratios(gate):
        return _ratios(_run(gate, (attended, logits), cotangent), expected, GATE_TIER)

    correct = ratios(functools.partial(head_gate, heads=heads))
    assert not _missed(correct), correct
    _assert_tier_rejects_wrong_results(expected, dtype, GATE_TIER)

    def on_channels(x, logits):
        by_channel = x.unflatten(-1, (heads.dim_head, -1)).transpose(-1, -2).flatten(-2)
        gated = head_gate(by_channel, logits, heads)
        return gated.unflatten(-1, (heads.heads, -1)).transpose(-1, -2).flatten(-2)

    for name, wrong in {
        "no gate": lambda x, logits: head_gate(x, logits * 0, heads),
        "no factor 2": lambda x, logits: head_gate(x, logits, heads) / 2,
        "1 + tanh": lambda x, logits: head_gate(x, logits * 2, heads),
        "channel axis": on_channels,
    }.items():
        assert ratios(wrong)[0] > 1, name


def test_gate_inputs_are_checked():
    heads = AUDIO_HEADS
    x, logits = torch.ones(2, 3, heads.width, dtype=BF16), torch.ones(2, 3, heads.heads, dtype=BF16)
    assert head_gate(x, logits, heads).shape == x.shape
    for bad_x, bad_logits, reason in (
        (None, logits, "attended must be a tensor"),
        (x, None, "gate_logits must be a tensor"),
        (x.unflatten(-1, (heads.heads, -1)), logits, "attended must be"),
        (x[..., :64], logits, "attended must be"),
        (x[:, :0], logits[:, :0], "attended must be"),
        (x.int(), logits.int(), "attended must be"),
        (x, logits[..., :1], "gate_logits must be"),
        (x, logits[:, :1], "gate_logits must be"),
        (x, logits[:1], "gate_logits must be"),
        (x, logits[0], "gate_logits must be"),
        (x, logits.float(), "gate_logits must be"),
        (x, logits.to("meta"), "gate_logits must be"),
    ):
        with pytest.raises(AttentionInputError, match=reason):
            head_gate(bad_x, bad_logits, heads)


# --- the staged chain ---------------------------------------------------------------------------


def _chain(q, k, v, logits, q_weight, k_weight, heads, mask=None, norms=None, check=None):
    """Norm Q, norm K, attention, gate. ``check`` sees each norm before the next stage runs."""
    normalized = []
    for name, x, weight in (("q_norm", q, q_weight), ("k_norm", k, k_weight)):
        norm = (norms or {}).get(name, projected_rms_norm)
        normalized.append(norm(x, weight, heads, eps=EPS))
        if check is not None:
            check(name, normalized[-1], x, weight)
    return *normalized, head_gate(head_attention(*normalized, v, heads, mask), logits, heads)


class _BoundaryFailure(Exception):
    pass


def _check_boundary(name, actual, x, weight):
    ratio = _tier_ratio(actual, _oracle_norm(x.double(), weight.double()), "reduction")
    if not ratio <= 1:
        raise _BoundaryFailure(name, ratio)


def _per_head_norm(x, weight, heads, *, eps):
    split = x.unflatten(-1, (heads.heads, heads.dim_head))
    return F.rms_norm(split, (heads.dim_head,), None, eps).flatten(-2) * weight


@every_site
def test_per_head_norm_fails_before_attention(device, site):
    """The substitute has the right shapes and takes the approved route, so only values tell."""
    inputs, _ = _projections(device, site)
    heads = SITES[site][0]
    with record_routes() as recorder:
        _chain(*inputs, heads, check=_check_boundary)
    assert recorder.attention_batches == [1]
    for names in (["q_norm"], ["k_norm"], ["q_norm", "k_norm"]):
        with record_routes() as recorder, pytest.raises(_BoundaryFailure) as failure:
            norms = dict.fromkeys(names, _per_head_norm)
            _chain(*inputs, heads, norms=norms, check=_check_boundary)
        assert failure.value.args[0] == names[0] and failure.value.args[1] > 1
        assert recorder.attention_batches == []
        runtime = recorder.runtime(**DECLARED)
        assert not any(key.startswith("route.attention") for key in runtime)
        if device == "cuda":
            check_strict_run(manifest(runtime), ["rms_norm"])


@pytest.mark.parametrize("site", CPU_SITES)
def test_split_inputs_are_rejected_before_attention(site):
    (q, k, v, logits, *weights), _ = _projections("cpu", site)
    heads = SITES[site][0]

    def split(x):
        return x.unflatten(-1, (heads.heads, heads.dim_head)).transpose(1, 2)

    for change, name in (
        ({"q": split(q)}, "projected"),
        ({"k": split(k)}, "projected"),
        ({"q": split(q).flatten(0, 1)}, "projected"),
        ({"q_weight": weights[0][: heads.dim_head]}, "weight"),
        ({"k_weight": weights[1][: heads.dim_head]}, "weight"),
    ):
        inputs = dict(q=q, k=k, v=v, logits=logits, q_weight=weights[0], k_weight=weights[1])
        with record_routes() as recorder:
            q + q  # a rejected Q leaves no other operator to record
            with pytest.raises(AttentionInputError, match=f"{name} must be .*{heads.width}"):
                _chain(**{**inputs, **change}, heads=heads)
        assert recorder.attention_batches == []
        assert not any("attention_" in key for key in recorder.runtime(**DECLARED) if "." in key)


# --- the pinned code ----------------------------------------------------------------------------
# It sets the priority of the attention kernels, which PyTorch 2.4 cannot do.


class _Given(torch.nn.Module):
    """Takes the place of a projection and returns a prepared tensor."""

    def __init__(self, tensor):
        super().__init__()
        self.tensor = tensor

    def forward(self, _):
        return self.tensor


def _pinned_chain(q, k, v, logits, q_weight, k_weight, heads, mask):
    """Run the pinned ``Attention.forward`` on the given projections."""
    from ltx_core.model.transformer.attention import Attention

    module = Attention(
        1, heads=heads.heads, dim_head=heads.dim_head, norm_eps=EPS, apply_gated_attention=True
    )
    if q.is_cuda:
        pin_vendor_attention(module)
    given = {"to_q": q, "to_k": k, "to_v": v, "to_gate_logits": logits}
    for name, tensor in given.items():
        setattr(module, name, _Given(tensor))
    module.to_out = torch.nn.Identity()
    normalized = []
    for norm, weight in ((module.q_norm, q_weight), (module.k_norm, k_weight)):
        del norm.weight
        norm.weight = weight
        norm.register_forward_hook(lambda module, args, output: normalized.append(output))
    gated = module(torch.zeros(1), mask=mask)
    return *normalized, gated


@needs_newer_torch
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind", ["none", "padding", "bias", "2-D"])
@every_site
def test_live_reference_matches_bits(ltx_ref, device, site, kind, batch, layout):  # noqa: F811
    """Both norms, the gated output and the gradients of the projections and the norm weights.

    Equal bits show the same operations for these shapes and layouts, not accuracy. Row 20 covers
    real weights.
    """
    heads = SITES[site][0]
    for dtype in (BF16,) if device == "cuda" else (BF16, FP32):  # flash attention takes no FP32
        inputs, cotangent = _projections(device, site, batch, dtype)
        if layout == "transposed":  # not V, because the CUDA kernels need its last stride to be 1
            for i in (0, 1, 3):
                inputs[i] = inputs[i].mT.contiguous().mT
        mask = _mask("bias" if kind == "2-D" else kind, device, site, batch, dtype)
        mask = mask[0, 0] if kind == "2-D" else mask
        results = []
        for chain in (_chain, _pinned_chain):
            leaves = [x.detach().requires_grad_() for x in inputs]
            outputs = chain(*leaves, heads, mask)
            results.append([*outputs, *torch.autograd.grad(outputs[-1], leaves, cotangent)])
        assert len(results[0]) == 9
        for i, (actual, expected) in enumerate(zip(*results, strict=True)):
            assert _same_bits(actual, expected), (dtype, i)


def _pinned_attention(device):
    from ltx_core.model.transformer import attention

    def pinned(masked):
        if device == "cpu":
            return attention.PytorchAttention()
        if masked:
            return attention.MaskedAttentionFunction.SDPA_EFFICIENT.to_callable()
        return attention.AttentionFunction.SDPA_FLASH.to_callable()

    return pinned


@needs_newer_torch
@every_site
def test_correlated_attention_keeps_the_pinned_bits(ltx_ref, device, site):  # noqa: F811
    """Attention outside the tier for the Q and K gradients, see the module docstring.

    Equal bits show that the pinned kernel ran, not that these two gradients are accurate. The
    math kernel meets the tier for every tensor of the same inputs.
    """
    _sweep(device, site, [0.3, 0.5, 0.8], _pinned_attention(device))


@needs_newer_torch
@on_sites(CPU_SITES, ["video_text", "audio_text", "video_to_audio"])
def test_shared_vectors_keep_the_pinned_bits(ltx_ref, device, site):  # noqa: F811
    """Independent Q and K, but the tokens of Q, of V or of all three share a vector.

    The projections have a bias, so real tokens can. Here the gradient of V can miss the tier too.
    """
    shared = ((3, 0, 0), (0, 0, 3), (1, 1, 1))
    _sweep(device, site, [0.0], _pinned_attention(device), shared, exempt=("q", "k", "v"))


class _SwapGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        return q.view_as(q), k.view_as(k)

    @staticmethod
    def backward(ctx, q_gradient, k_gradient):
        return k_gradient, q_gradient


@needs_newer_torch
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@on_sites(["small_square"], ["video_self", "audio_self"])
def test_swapped_gradients_fail_on_correlated_inputs(ltx_ref, device, site, masked):  # noqa: F811
    """The same judge as for the correct code. Unequal lengths would give a swap other shapes."""

    def swapped(q, k, v, heads, mask):
        return head_attention(*_SwapGradients.apply(q, k), v, heads, mask)

    case = _attention_case(device, site, 0.8, SEEDS[0], masked)
    pinned = _pinned_attention(device)(masked)
    for kernel, reference, expected in (
        ("approved", pinned, {"q bits", "k bits"}),
        ("math", None, {"q", "k"}),
    ):
        assert _judge_attention(head_attention, case, kernel, reference)[0] == set()
        failures, ratios, errors = _judge_attention(swapped, case, kernel, reference)
        assert failures == expected, (kernel, failures)
        print(f"\n{site} {masked=} {kernel} swapped: q, k", ratios[1:3], "L2", errors[1:3], end="")


# --- recorded runs on the approved card ---------------------------------------------------------

NORM_ROUTES = ["rms_norm", "rms_norm.backward"]
UNMASKED_ROUTES = ["attention_unmasked", "attention_unmasked.backward"]
MASKED_ROUTES = ["attention_masked", "attention_masked.backward"]
RECORDED_MASKS = {"video_text": "padding", "audio_self": "bias", "audio_text": "padding"}


@needs_approved_gpu
def test_cuda_run_records_its_kernels_and_repeats():
    """Every site forward and backward, twice, then without gradients in both inference modes."""
    with record_routes() as recorder:
        for site in P0_SITES:
            inputs, cotangent = _projections("cuda", site)
            for kind in {"none", RECORDED_MASKS.get(site, "none")}:
                mask = _mask(kind, "cuda", site)

                def gated(*inputs):
                    return _chain(*inputs, SITES[site][0], mask)[-1]  # noqa: B023

                layouts = ("BTD", "BTD", "BTD", "BTH", "D", "D")
                name = f"{site}.{kind}"
                strict_probe.run_probe(name, gated, inputs, layouts, cotangent, "BTD")
    runtime = recorder.runtime()
    operators = NORM_ROUTES + UNMASKED_ROUTES + MASKED_ROUTES
    check_strict_run(manifest(runtime), operators)
    routes = {key: value for key, value in runtime.items() if key.startswith("route.")}
    print("\n", routes, runtime["compute_dtype"], runtime["max_batch_size"])
    assert routes == {f"route.{name}": ROUTES[name] for name in operators}


def _unfused_norm(x, weight, heads, *, eps):  # PyTorch splits the norm if the dtypes differ
    return F.rms_norm(x, (heads.width,), weight.float(), eps)


def _fp32_norm(x, weight, heads, *, eps):
    return projected_rms_norm(x.float(), weight.float(), heads, eps=eps).bfloat16()


@needs_approved_gpu
@pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")
@pytest.mark.parametrize(
    "norm, only_k, path, reason",
    [
        (_rl_kernel_norm, False, "route.rms_norm", "is missing"),
        (_rl_kernel_norm, True, "route.rms_norm.backward", "cuda_rmsnorm"),
        (_unfused_norm, False, "route.rms_norm", "is missing"),
        (_fp32_norm, False, "dtype.rms_norm", "'float32'"),
        (_fp32_norm, True, "dtype.rms_norm", "'bfloat16+float32'"),
    ],
)
def test_unapproved_norm_is_rejected(norm, only_k, path, reason):
    """For Q and K, or for K next to an approved norm of Q.

    The unfused form next to an approved norm is not found, see ``strict_profile``.
    """
    inputs, cotangent = _projections("cuda", "audio_self")
    norms = {"k_norm": norm} if only_k else {"q_norm": norm, "k_norm": norm}
    with record_routes() as recorder:
        _run(lambda *x: _chain(*x, AUDIO_HEADS, norms=norms)[-1], inputs, cotangent)
    rejected(recorder.runtime(), path, reason, NORM_ROUTES + UNMASKED_ROUTES)
