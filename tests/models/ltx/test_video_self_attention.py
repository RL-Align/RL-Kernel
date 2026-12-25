# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 video self-attention (RFC #1208 row 12).

The rotary table is graded against exact positions and frequencies, the rotation and each projection
on the tensors that they received, and the FP32 module against an FP64 oracle for the output and
every gradient. The negative controls run the code under test with one step changed. Set
``LTX2_REF`` to also compare bits with the pinned code. The GPU tests need row 07's approved card
and about 26 GiB; ``-s`` shows the ratios. The ``_check_*`` helpers take a ``Site``, for row 13.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from unittest import mock

import pytest
import torch

from rl_engine.contracts.numerical import resolve_tolerance
from rl_engine.models.ltx import guidance, rope, self_attention, strict_probe, strict_profile
from rl_engine.models.ltx.attention import VIDEO_HEADS, HeadLayout, head_gate
from rl_engine.models.ltx.layout import audio_positions, video_positions
from rl_engine.models.ltx.rope import apply_rotary, middle_positions, rotary_angles, rotary_table
from rl_engine.models.ltx.self_attention import SelfAttention, gated_residual
from rl_engine.models.ltx.strict_profile import check_strict_run, record_routes
from tests.models.ltx import test_attention_qk_gate as row11
from tests.models.ltx import test_av_latent_layout as row03
from tests.models.ltx import test_strict_cuda_profile as row07
from tests.models.ltx.test_attention_qk_gate import BF16, EPS, FP32, _environment  # noqa: F401
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import CONTRACT, _same_bits
from tests.models.ltx.test_strict_cuda_profile import needs_approved_gpu, needs_newer_torch


@dataclass(frozen=True)
class Site:
    """A self-attention site. ``latent`` is ``(B, C, F, H, W)`` for video, else ``(B, C, T, M)``."""

    heads: HeadLayout
    rotary: rope.RotaryLayout
    latent: tuple[int, ...]

    def positions(self, device):
        video = len(self.latent) == 5
        make = functools.partial(video_positions, fps=24) if video else audio_positions
        return make(self.latent, device=device)

    def exact_middle(self, device):
        video = len(self.latent) == 5
        oracle = row03._oracle_video_positions if video else row03._oracle_audio_positions
        return oracle(self.latent, *[24] * video).to(device).double().mean(-1)

    def angles(self, positions):
        return rotary_angles(middle_positions(positions), self.heads, self.rotary)

    def table(self, device, dtype):
        return rotary_table(self.angles(self.positions(device)), self.heads, dtype)


# Not square, because a square grid can hide swapped rows and columns.
GRIDS = {"p0": (16, 16, 24), "reduced": (7, 8, 12), "small": (3, 4, 5)}
VIDEO = functools.partial(Site, VIDEO_HEADS, rope.VIDEO_ROTARY)
SITES = {name: VIDEO((1, 128, *grid)) for name, grid in GRIDS.items()}
DTYPES = {"cpu": (BF16, FP32), "cuda": (BF16,)}  # flash attention takes no FP32


def on_sites(cpu, cuda):
    cases = [("cpu", site) for site in cpu]
    cases += [pytest.param("cuda", site, marks=needs_approved_gpu) for site in cuda]
    return pytest.mark.parametrize("device, site", cases)


def _assert_in_tier(name, ratios):
    print(f"\n{name}: {[f'{x:.3f}' for x in ratios]}", end="")
    assert not row11._missed(ratios), (name, ratios)


def _assert_all_fail(wrong):
    """``wrong`` maps each mistake to the ratios that it must push out of the tier."""
    print("\n  " + ", ".join(f"{k} {[f'{x:.3g}' for x in v]}" for k, v in wrong.items()), end="")
    assert all(ratio > 1 for ratios in wrong.values() for ratio in ratios), wrong


# --- the rotary table ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _exact_grid(theta, count):
    """``theta ** (i / (count - 1)) * pi / 2``."""
    with localcontext() as context:
        context.prec = 50
        half_pi = Decimal("3.14159265358979323846264338327950288419716939937510582") / 2
        return [(Decimal(theta).ln() * i / (count - 1)).exp() * half_pi for i in range(count)]


def _scaled_ratio(actual, expected, scale=1.0):
    """The FP32 elementwise tier for values of the size ``scale``, not of their common RMS."""
    assert (actual.dtype, actual.shape) == (FP32, expected.shape)
    kind = {"judgment": "forward_accuracy", "op_class": "elementwise"}
    tier = resolve_tolerance(CONTRACT, **kind, dtype=FP32)
    allowed = tier.atol * scale + tier.rtol * expected.abs()
    return ((actual.double() - expected).abs() / allowed).max().item()


def _angle_ratio(site, angles):
    """Grade each frequency on its own scale. The slots are f0 t, f0 h, f0 w, f1 t, and so on."""
    middle, max_pos = site.exact_middle(angles.device), site.rotary.max_pos
    axes, slots = len(max_pos), site.heads.width // 2
    grid = middle.new_tensor([float(x) for x in _exact_grid(site.rotary.theta, slots // axes)])
    expected, scale = middle.new_zeros(1, middle.shape[-1], slots), middle.new_ones(slots)
    for axis, size in enumerate(max_pos):
        own = slice(slots % axes + axis, None, axes)  # the padding comes first
        expected[..., own] = (2 * middle[:, axis, :, None] / size - 1) * grid
        scale[own] = grid
    return _scaled_ratio(angles, expected, scale)


def _table_ratios(site, table, angles):
    """Cos and sin against FP64 of the same angles. Against exact angles, correct code fails."""
    by_head = torch.stack(angles.double().chunk(site.heads.heads, dim=-1), 1)
    return [_scaled_ratio(table.cos, by_head.cos()), _scaled_ratio(table.sin, by_head.sin())]


def _check_base_grid(site):
    """Positions at ``max_pos`` have the fraction 1, so their angles are the grid itself."""
    theta, axes = site.rotary.theta, len(site.rotary.max_pos)
    middle = torch.tensor(site.rotary.max_pos, dtype=FP32)[None, :, None]
    angles = rotary_angles(middle, site.heads, site.rotary)[0, 0]
    exact, padding = _exact_grid(theta, len(angles) // axes), len(angles) % axes
    expected = torch.tensor([float(row03._fp32(Fraction(x))) for x in exact], dtype=FP32)
    assert not angles[:padding].any()
    assert _same_bits(angles[padding:], expected.repeat_interleave(axes))
    # The release uses this grid if the header does not ask for FP64. Only the bits show it.
    fp32_grid = theta ** torch.linspace(0, 1, len(exact), dtype=FP32) * math.pi / 2
    differing = int((fp32_grid != expected).sum())
    ratio = _scaled_ratio(fp32_grid, expected.double(), expected.double())
    _assert_in_tier(f"FP32 grid, {differing} of {len(exact)} values differ", [ratio])
    assert differing > len(exact) // 2


def _wrong_angles(site):
    """Each entry makes one mistake and keeps the shape of the angles."""
    time_only = rope.RotaryLayout(site.rotary.max_pos[:1], site.rotary.theta)

    def axis_after_axis(x):
        padding, angles = site.angles(x).tensor_split([2], dim=-1)
        return torch.cat([padding, angles.unflatten(-1, (-1, 3)).mT.flatten(-2)], -1)

    return {
        "H and W swapped": lambda x: site.angles(x[:, [0, 2, 1]]),
        "time only": lambda x: rotary_angles(middle_positions(x[:, :1]), site.heads, time_only),
        "H and W zero": lambda x: site.angles(torch.cat([x[:, :1], x[:, 1:] * 0], 1)),
        "start, not middle": lambda x: site.angles(x[..., :1].expand_as(x)),
        "padding at the end": lambda x: site.angles(x).roll(-2, -1),
        "axis after axis": axis_after_axis,
    }


def _check_table(device, site, wrong_angles):
    positions, exact = site.positions(device), site.exact_middle(device)
    middle, angles = middle_positions(positions), site.angles(positions)
    table = rotary_table(angles, site.heads, FP32)

    def ratios(scale):
        scaled = rope.RotaryTable(table.cos * scale, table.sin * scale)
        first = _scaled_ratio(middle * scale, exact), _angle_ratio(site, angles * scale)
        return [*first, *_table_ratios(site, scaled, angles)]

    _assert_in_tier("middle, angles, cos, sin", ratios(1))
    assert all(len(row11._missed(ratios(scale))) == 4 for scale in (0, 0.5, 1.1, float("nan")))
    wrong = {"start as the middle": [_scaled_ratio(positions[..., 0], exact)]}
    for name, make in wrong_angles.items():
        bad = make(positions)
        bad_table = rotary_table(bad, site.heads, FP32)
        wrong[name] = [_angle_ratio(site, bad), *_table_ratios(site, bad_table, angles)]
    _assert_all_fail(wrong)
    bf16, rounded = rotary_table(angles, site.heads, BF16), [x.bfloat16() for x in table]
    assert all(map(_same_bits, bf16, rounded))
    rounded_first = rotary_table(angles.bfloat16().float(), site.heads, BF16)
    assert not any(map(_same_bits, rounded_first, rounded))


def _check_wrong_table_fails_before_attention(device, site, wrong_angles):
    """The wrong tables have the right shape and dtype, so only their values can stop the run."""
    module, positions = _module(site, device, BF16), site.positions(device)
    hidden, _ = _inputs(site, device, BF16)

    def staged(make):
        angles = make(positions)
        ratios = _table_ratios(site, rotary_table(angles, site.heads, FP32), angles)
        if row11._missed([_angle_ratio(site, angles), *ratios]):
            raise row11._BoundaryFailure(ratios)
        module(hidden, rotary_table(angles, site.heads, BF16))

    with record_routes() as recorder:
        staged(site.angles)
    assert recorder.attention_batches == [1]
    for wrong in wrong_angles:
        with record_routes() as recorder, pytest.raises(row11._BoundaryFailure):
            staged(wrong)
        assert recorder.attention_batches == []


def test_base_grid_is_correctly_rounded():
    _check_base_grid(SITES["p0"])
    # One axis with another theta and max_pos, so that hard-coded values fail.
    _check_base_grid(Site(HeadLayout(30, 128), rope.RotaryLayout((4096,), 5000.0), ()))


@on_sites(["p0", "reduced"], ["p0", "reduced"])
def test_table_matches_fp64(device, site):
    _check_table(device, SITES[site], _wrong_angles(SITES[site]))


@on_sites(["small"], ["reduced"])
def test_wrong_axes_fail_before_attention(device, site):
    wrong = [_wrong_angles(SITES[site])[name] for name in ("H and W swapped", "time only")]
    _check_wrong_table_fails_before_attention(device, SITES[site], wrong)


# --- the rotation -------------------------------------------------------------------------------


def _oracle_rotation(x, table, heads):
    """Channel ``i`` and channel ``i + dim_head / 2`` of a head are one pair."""
    parts = []
    for head, channels in enumerate(x.split(heads.dim_head, -1)):
        first, second = channels.chunk(2, -1)
        cos, sin = table.cos[:, head].double(), table.sin[:, head].double()
        parts += [first * cos - second * sin, second * cos + first * sin]
    return torch.cat(parts, -1)


def _check_rotation(device, site, dtype, wrong_angles):
    heads, table = site.heads, site.table(device, dtype)
    hidden, cotangent = _inputs(site, device, dtype)
    oracle = functools.partial(_oracle_rotation, table=table, heads=heads)
    expected, tier = row11._widened(oracle, [hidden], cotangent), ("elementwise",) * 2

    def ratios(table, rotate=apply_rotary):
        actual = row11._run(lambda x: rotate(x, table, heads), [hidden], cotangent)
        return row11._ratios(actual, expected, tier)

    def adjacent_pairs(x, table, heads):
        halves = x.unflatten(-1, (heads.heads, -1, 2)).mT.flatten(-3)
        return apply_rotary(halves, table, heads).unflatten(-1, (heads.heads, 2, -1)).mT.flatten(-3)

    _assert_in_tier("value, gradient", ratios(table))
    row11._assert_tier_rejects_wrong_results(expected, dtype, tier)
    cos, sin = table
    # ``apply_split_rotary_emb`` at c3a7efb rounds twice. The tier also accepts a single rounding.
    first, second = hidden.unflatten(-1, (heads.heads, 2, -1)).transpose(1, 2).unbind(-2)
    pinned = (first * cos).addcmul(-sin, second), (second * cos).addcmul(sin, first)
    pinned = torch.stack(pinned, -2).transpose(1, 2).flatten(-3)
    assert _same_bits(apply_rotary(hidden, table, heads), pinned)
    wrong = {
        "no rotation": ratios(rope.RotaryTable(torch.ones_like(cos), torch.zeros_like(sin))),
        "sign of the sine": ratios(rope.RotaryTable(cos, -sin)),
        "adjacent pairs": ratios(table, adjacent_pairs),
        "heads reversed": ratios(rope.RotaryTable(cos.flip(1), sin.flip(1))),
        "wrong angles": ratios(rotary_table(wrong_angles(site.positions(device)), heads, dtype)),
    }
    _assert_all_fail(wrong)


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
@on_sites(["small"], ["reduced", "p0"])
def test_rotation_meets_its_tier(device, site, dtype):
    """For Gaussian values. Inside the module the cotangent comes from attention and has a few very
    large values. There the BF16 rotation gradient can miss this tier with correct code."""
    _check_rotation(device, SITES[site], dtype, _wrong_angles(SITES[site])["H and W swapped"])


@on_sites(["small"], ["reduced"])
def test_each_sample_uses_its_own_positions(device, site):
    """The second sample is one second later in its clip."""
    site = SITES[site]
    first = site.positions(device)
    later = first + first.new_tensor([1, 0, 0])[:, None, None]
    angles = site.angles(torch.cat([first, later]))
    assert _same_bits(angles, torch.cat([site.angles(first), site.angles(later)]))
    table = rotary_table(angles, site.heads, BF16)
    assert not _same_bits(*table.cos) and not _same_bits(*table.sin)
    hidden, _ = _inputs(site, device, BF16, batch=2)
    alone = [
        apply_rotary(x, rope.RotaryTable(cos, sin), site.heads)
        for x, cos, sin in zip(*(part.split(1) for part in (hidden, *table)))
    ]
    assert _same_bits(apply_rotary(hidden, table, site.heads), torch.cat(alone))

    # In the module, at one batch size: only the samples whose own table changed may change.
    module = _module(site, device, BF16)
    right = module(hidden, table)
    for i in range(2):
        output = module(hidden, rope.RotaryTable(*(part[[i, i]] for part in table)))
        assert [_same_bits(*pair) for pair in zip(output, right)] == [i == 0, i == 1]


# --- the module ---------------------------------------------------------------------------------


def _module(site, device, dtype, *, gated=True, bias=0.1):
    """BF16 weights that keep an RMS near 1, widened. ``bias`` scales that of Q, K and V."""
    with torch.device("meta"):
        module = SelfAttention(site.heads, eps=EPS, gated=gated)
    module, random = module.to_empty(device=device), row11._random(device, 3)
    scales = {"to_q.bias": bias, "to_k.bias": bias, "to_v.bias": bias}
    for name, weight in sorted(module.named_parameters()):
        noise = random(*weight.shape)
        if name.endswith("norm.weight"):
            noise = 1 + 0.2 * noise
        else:
            noise *= weight.shape[1] ** -0.5 if weight.ndim == 2 else scales.get(name, 0.1)
        weight.data.copy_(noise.bfloat16())
    return module.to(dtype)


def _inputs(site, device, dtype, batch=1):
    """The normalized and modulated hidden state, and a cotangent."""
    tokens, random = site.exact_middle("cpu").shape[-1], row11._random(device, 5)
    hidden, cotangent = (random(batch, tokens, site.heads.width).bfloat16() for _ in range(2))
    cotangent[:, 0] = -0.0
    return hidden.to(dtype), cotangent.to(dtype)


def _bias(site, device, dtype):
    """A fractional attention bias."""
    tokens, generator = site.exact_middle("cpu").shape[-1], torch.Generator(device).manual_seed(6)
    uniform = torch.rand(1, 1, tokens, tokens, generator=generator, device=device)
    return uniform.clamp(min=0.05).log().to(dtype)


def _outcome(call, weights, hidden, cotangent, **arguments):
    """The output and the gradients of the hidden state and of every weight, by name."""
    leaf, weights = hidden.detach().requires_grad_(), dict(sorted(weights))
    output, leaves = call(leaf, **arguments), [leaf, *weights.values()]
    gradients = torch.autograd.grad(output, leaves, cotangent, allow_unused=True)
    return dict(zip(["output", "hidden", *weights], [output.detach(), *gradients], strict=True))


def _module_outcome(module, hidden, cotangent, **arguments):
    return _outcome(module, module.named_parameters(), hidden, cotangent, **arguments)


def _oracle_outcome(module, heads, hidden, cotangent, table, mask=None, keep=None):
    """The same in FP64, one sample at a time. A perturbed sample never reaches Q and K."""
    weights = {n: x.detach().double().requires_grad_() for n, x in module.named_parameters()}

    def linear(name, x):
        return x @ weights[f"{name}.weight"].mT + weights[f"{name}.bias"]

    def rotated(name, x):
        normalized = row11._oracle_norm(linear(f"to_{name}", x), weights[f"{name}_norm.weight"])
        return _oracle_rotation(normalized, table, heads)

    def sample(x, kept):
        out = linear("to_v", x)
        if kept:
            out = row11._oracle_attention(rotated("q", x), rotated("k", x), out, heads, mask)
            if "to_gate_logits.weight" in weights:
                out = row11._oracle_gate(out, linear("to_gate_logits", x), heads)
        return linear("to_out.0", out)

    def call(hidden):
        return torch.cat(list(map(sample, hidden.split(1), keep or [1] * len(hidden))))

    return _outcome(call, weights.items(), hidden.double(), cotangent.double())


def _module_ratios(actual, expected):
    """The attention tier for each tensor of ``actual``. An unused weight has no gradient."""
    assert all((x is None) == (expected[name] is None) for name, x in actual.items())
    names = [name for name, x in actual.items() if x is not None]
    pairs = [[outcome[name] for name in names] for outcome in (actual, expected)]
    return dict(zip(names, row11._ratios(*pairs, ("attention",) * len(names)), strict=True))


def _output_ratio(expected, module, *args, **kwargs):
    with torch.no_grad():
        return list(_module_ratios({"output": module(*args, **kwargs)}, expected).values())


@contextlib.contextmanager
def _changed(module, name, change):
    """Replace the result of a projection by ``change(result, input)``."""
    hook = module.get_submodule(name).register_forward_hook(lambda _, x, y: change(y, x[0]))
    yield
    hook.remove()


@contextlib.contextmanager
def _swapped_norms(module):
    q, k = module.q_norm, module.k_norm
    q.weight, k.weight = k.weight, q.weight
    yield
    q.weight, k.weight = k.weight, q.weight


def _without_rotation(index):
    """Leave one of the two calls out. The module rotates Q first."""
    calls = itertools.count()
    skip = lambda x, *args: x if next(calls) == index else apply_rotary(x, *args)  # noqa: E731
    return mock.patch.object(self_attention, "apply_rotary", skip)


def _wrong_steps(module, site, hidden, wrong_angles, table, mask=None):
    """Yield each mistake and the arguments of the call that makes it."""
    angles = wrong_angles(site.positions(hidden.device))
    wrong_table = rotary_table(angles, site.heads, hidden.dtype)
    yield "wrong table", contextlib.nullcontext(), wrong_table, mask
    yield "Q not rotated", _without_rotation(0), table, mask
    yield "K not rotated", _without_rotation(1), table, mask
    rotated = _changed(module, "to_v", lambda v, _: apply_rotary(v, table, site.heads))
    yield "V rotated", rotated, table, mask
    yield "norm weights swapped", _swapped_norms(module), table, mask
    if "to_gate_logits.weight" in module.state_dict():
        yield "no gate", _changed(module, "to_gate_logits", lambda x, _: x * 0), table, mask
    if mask is not None:
        yield "no mask", contextlib.nullcontext(), table, None


def _check_module(device, site, dtype, wrong_angles, graded=(), printed=(), masked=False, **kind):
    module, table = _module(site, device, dtype, **kind), site.table(device, dtype)
    hidden, cotangent = _inputs(site, device, dtype)
    mask = _bias(site, device, dtype) if masked else None
    actual = _module_outcome(module, hidden, cotangent, table=table, mask=mask)
    expected = _oracle_outcome(module, site.heads, hidden, cotangent, table, mask)
    ratios = _module_ratios(actual, expected)
    print("\n", {name: f"{x:.3f}" for name, x in ratios.items()}, end="")
    graded = graded or list(expected)
    _assert_in_tier("graded", [ratios[name] for name in graded])
    for name in graded:
        row11._assert_tier_rejects_wrong_results([expected[name]], dtype, ["attention"])
    wrong = {}
    for name, change, *args in _wrong_steps(module, site, hidden, wrong_angles, table, mask):
        with change:
            wrong[name] = _output_ratio(expected, module, hidden, args[0], mask=args[1])
    print("\n  only printed:", {name: wrong.pop(name) for name in printed}, end="")
    _assert_all_fail(wrong)


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("gated", [True, False], ids=["gate", "no-gate"])
def test_module_meets_the_fp32_tier(gated, masked):
    wrong = _wrong_angles(SITES["small"])["H and W swapped"]
    _check_module("cpu", SITES["small"], FP32, wrong, gated=gated, masked=masked)


PROJECTIONS = ("to_q", "to_k", "to_v", "to_gate_logits", "to_out.0")


def _check_projections(site):
    """Each linear on the input and the cotangent that it received inside the module."""
    module, seen = _module(site, "cuda", BF16), {}
    hidden, cotangent = _inputs(site, "cuda", BF16)

    def own_input(linear, args):
        return (args[0].view_as(args[0]),)  # so that each linear has its own input gradient

    def keep(name, linear, args, output):
        seen[name] = [output, args[0], linear.weight, linear.bias]

    for name in PROJECTIONS:
        linear = module.get_submodule(name)
        linear.register_forward_pre_hook(own_input)
        linear.register_forward_hook(functools.partial(keep, name))
    output = module(hidden.requires_grad_(), site.table("cuda", BF16))
    tensors = [x for name in PROJECTIONS for x in seen[name]]
    gradients = iter(torch.autograd.grad(output, tensors, cotangent))
    tier, results = ("reduction",) * 4, {}
    for name in PROJECTIONS:
        own_cotangent, *actual = itertools.islice(gradients, 4)
        value, *inputs = seen[name]
        expected = row11._widened(lambda x, w, b: x @ w.mT + b, inputs, own_cotangent)
        results[name] = [value.detach(), *actual], expected
        _assert_in_tier(name, row11._ratios(*results[name], tier))
        row11._assert_tier_rejects_wrong_results(expected, BF16, tier)
    _assert_all_fail({"K as Q": row11._ratios(results["to_k"][0], results["to_q"][1], tier)[:3]})


@needs_approved_gpu
@pytest.mark.parametrize("site", ["reduced", "p0"])
def test_projections_meet_their_tier(site):
    """The BF16 value and gradients, also those of the weights."""
    _check_projections(SITES[site])


@needs_approved_gpu
@pytest.mark.parametrize("bias", [0.1, 1.0], ids=["small-bias", "large-bias"])
def test_cuda_module(bias):
    """The BF16 output and hidden-state gradient, as a check of these fixed inputs only.

    No tier is made for the roundings of a whole module, and other inputs can miss it. The docstring
    of ``self_attention.py`` has the numbers. The gradients of the weights are only printed, and
    some miss it here: ``test_projections_meet_their_tier`` grades those of the linears.

    With a V bias of 1 the tokens of V share a vector, which attention returns whatever its weights
    are. It raises the RMS before ``to_out`` from 0.11 to 1.08, so a mistake in Q or K changes the
    output by little, and swapped norm weights stay in the tier. There these mistakes are only
    printed. The small bias and the FP32 test catch them.
    """
    q_or_k = ("wrong table", "Q not rotated", "K not rotated", "norm weights swapped")
    wrong_angles = _wrong_angles(SITES["p0"])["H and W swapped"]
    checks = {"graded": ["output", "hidden"], "printed": q_or_k if bias == 1 else ()}
    _check_module("cuda", SITES["p0"], BF16, wrong_angles, **checks, bias=bias)


# --- the perturbed pass -------------------------------------------------------------------------


def _keep(perturbation, *passes):
    """Row 05's keep-mask of block 28 for these passes of the one-stage plan."""
    streams = guidance.ONE_STAGE_VIDEO_GUIDANCE, guidance.ONE_STAGE_AUDIO_GUIDANCE
    plan = guidance.plan_guidance(*streams, step_index=0)
    row = plan.keep_mask()[guidance.PERTURBATIONS.index(perturbation), 28]
    return row[[plan.pass_ids.index(name) for name in passes]]


def _wrong_perturbations(module, heads, keep):
    """Mistakes that reach the perturbed samples only."""
    perturbed = keep.view(-1, 1, 1) == 0

    def changed(name, change):
        def only_perturbed(y, x):
            return torch.where(perturbed.to(y.device), change(y, x), y)

        return _changed(module, name, only_perturbed)

    return {
        "V gated": changed("to_v", lambda v, x: head_gate(v, module.to_gate_logits(x), heads)),
        "hidden state, not V": changed("to_v", lambda v, x: x),
        "sublayer skipped": changed("to_out.0", lambda y, x: y * 0),
        "no output projection": changed("to_out.0", lambda y, x: x),
    }


def _check_perturbed(site, keep):
    module, table = _module(site, "cpu", FP32), site.table("cpu", FP32)
    mask = _bias(site, "cpu", FP32)
    hidden, cotangent = _inputs(site, "cpu", FP32, len(keep))
    with record_routes() as recorder:
        actual = _module_outcome(module, hidden, cotangent, table=table, mask=mask, keep=keep)
    assert recorder.attention_batches == ([len(keep)] if keep.any() else [])
    kept = keep.tolist()
    expected = _oracle_outcome(module, site.heads, hidden, cotangent, table, mask, kept)
    ratios = _module_ratios(actual, expected)
    passed = {"output", "hidden", "to_v.weight", "to_v.bias", "to_out.0.weight", "to_out.0.bias"}
    assert set(ratios) == (set(expected) if keep.any() else passed)
    _assert_in_tier(f"keep {kept}", list(ratios.values()))
    wrong = {
        "mask inverted": _output_ratio(expected, module, hidden, table, mask=mask, keep=1 - keep)
    }
    for name, change in _wrong_perturbations(module, site.heads, keep).items():
        with change:
            wrong[name] = _output_ratio(expected, module, hidden, table, mask=mask, keep=keep)
    _assert_all_fail(wrong)


@pytest.mark.parametrize("passes, keep", [(["ptb"], [0]), (["cond", "ptb"], [1, 0])], ids=str)
def test_perturbed_sample_passes_its_values(passes, keep):
    mask = _keep("video_self_attn_value_passthrough", *passes)
    assert mask.tolist() == keep
    _check_perturbed(SITES["small"], mask)


def _check_mixed_batch(device, site, dtype, zeros):
    module, table = _module(site, device, dtype), site.table(device, dtype)
    hidden, cotangent = _inputs(site, device, dtype, batch=2)
    projected = []
    # -0.0 in every seventh value of V. The sum of a mixed batch can turn it into 0.0.
    seventh = torch.arange(hidden.numel(), device=device).view_as(hidden) % 7 == 0

    def run(keep):
        negative = _changed(module, "to_v", lambda v, _: torch.where(seventh & zeros, -0.0, v))
        with negative, _changed(module, "to_out.0", lambda y, x: projected.append(x) or y):
            outcome = _module_outcome(module, hidden, cotangent, table=table, keep=keep)
        return outcome["output"], outcome["hidden"]

    def differing(actual, expected, sample):
        bits = [[row03._bits(x[sample]) for x in run] for run in (actual, expected)]
        return [int((x != y).sum()) for x, y in zip(*bits)]

    all_perturbed, unperturbed = run(torch.zeros(2)), run(None)
    assert zeros == bool(((projected[0] == 0) & projected[0].signbit()).any())
    for keep in (torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])):
        kept, perturbed = keep.argmax().item(), keep.argmin().item()
        mixed, inverted = run(keep), run(1 - keep)
        assert differing(mixed, all_perturbed, perturbed) == [0, 0]
        assert differing(mixed, unperturbed, kept) == [0, 0]
        with _wrong_perturbations(module, site.heads, keep)["V gated"]:
            gated = run(keep)
        wrong = {
            "V gated": differing(gated, all_perturbed, perturbed),
            "mask inverted": differing(inverted, all_perturbed, perturbed),
            "mask inverted, kept sample": differing(inverted, unperturbed, kept),
        }
        print(f"\n{keep.tolist()}, differing of {hidden[0].numel()}: {wrong}", end="")
        assert min(map(min, wrong.values())) > hidden[0].numel() // 2


@pytest.mark.parametrize("zeros", [False, True], ids=["plain", "negative-zeros"])
@on_sites(["small"], ["reduced", "p0"])
def test_mixed_batch_keeps_the_all_perturbed_bits(device, site, zeros):
    """The two runs: a batch of 2 with keep ``[1, 0]`` or ``[0, 1]``, against a batch of the same
    two samples with keep ``[0, 0]``. The perturbed sample has the same bits in both.

    The kept sample is compared with the same batch without a mask. No sample is compared with a
    run of that sample alone: the linears depend on the number of rows, so its bits can differ,
    also in the pinned code.
    """
    for dtype in DTYPES[device]:
        _check_mixed_batch(device, SITES[site], dtype, zeros)


def _check_all_kept(device, site, dtype, keep):
    module, table = _module(site, device, dtype), site.table(device, dtype)
    hidden, cotangent = _inputs(site, device, dtype, len(keep))
    expected = _module_outcome(module, hidden, cotangent, table=table)
    with record_routes() as recorder:
        actual = _module_outcome(module, hidden, cotangent, table=table, keep=keep)
    assert recorder.attention_batches == [len(keep)]
    assert all(_same_bits(x, expected[name]) for name, x in actual.items())


@pytest.mark.parametrize("batch", [1, 2])
@on_sites(["small"], ["reduced"])
def test_all_kept_is_the_unperturbed_pass(device, site, batch):
    """The output and every gradient have the bits of a run without ``keep``."""
    for dtype in DTYPES[device]:
        _check_all_kept(device, SITES[site], dtype, torch.ones(batch))


# --- the gated residual -------------------------------------------------------------------------


def _check_residual(device, site, dtype, gate_shape):
    """The second sample is perturbed, and its update is gated like any other."""
    hidden, cotangent = _inputs(site, device, BF16, batch=2)
    samplewise, random = gate_shape != hidden.shape[1:], row11._random(device, 8)
    keep = torch.tensor([1.0, 0.0])
    with torch.no_grad():
        update = _module(site, device, BF16)(hidden, site.table(device, BF16), keep=keep)
    state, gate = random(*hidden.shape).bfloat16(), random(2, *gate_shape).bfloat16()
    inputs = state, update, gate = [x.to(dtype) for x in (state, update, gate)]
    kept = keep.to(device, dtype).view(2, 1, 1)
    residual = functools.partial(gated_residual, samplewise=samplewise)

    # The gradient of a samplewise gate is a sum over the tokens.
    tier = ("elementwise",) * 3 + ("reduction" if samplewise else "elementwise",)
    # Copied from line 237 of ``ltx_core/model/transformer/transformer.py`` at c3a7efb.
    pinned = lambda s, u, g: s + u * g  # noqa: E731
    expected = row11._widened(pinned, inputs, cotangent)
    actual = row11._run(residual, inputs, cotangent)
    _assert_in_tier("value, state, update, gate", row11._ratios(actual, expected, tier))
    # For the gradient of a *reduction* the BF16 limit is 0.1 RMS + 0.02 |x|. The largest value is
    # at least the RMS, so its limit is at most 12 % of it, and a factor of 1.25 always misses.
    # 1.1 needs a value of about 1.25 RMS, but the gradient of a ``B 1 1`` gate has two values here.
    too_large = 1.25 if gate_shape == (1, 1) else 1.1
    row11._assert_tier_rejects_wrong_results(expected, dtype, tier, too_large)
    assert all(map(_same_bits, actual, row11._run(pinned, inputs, cotangent)))
    if samplewise:  # an audio-video sublayer, lines 311 to 320 of the same file
        residual_av = lambda s, u, g: gated_residual(s, u * g, kept, samplewise=True)  # noqa: E731
        skipped = row11._run(residual_av, inputs, cotangent)
        pinned_av = row11._run(lambda s, u, g: s + (u * g * kept), inputs, cotangent)
        assert all(map(_same_bits, skipped, pinned_av)) and torch.equal(skipped[0][1], state[1])
    wrong = {
        "no gate": (state, update, torch.ones_like(gate)),
        "perturbed sublayer skipped": (state, update * kept, gate),
        "gate of the first sample": (state, update, gate[:1].repeat(2, 1, 1)),
    }
    value = expected[:1], tier[:1]
    _assert_all_fail({k: row11._ratios([residual(*x)], *value) for k, x in wrong.items()})


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("gate", ["B T D", "B 1 D", "B 1 1"])
@on_sites(["small"], ["reduced", "p0"])
def test_gated_residual_meets_its_tier(device, site, gate, dtype):
    sizes = {"T": math.prod(GRIDS[site]), "D": VIDEO_HEADS.width, "1": 1}
    _check_residual(device, SITES[site], dtype, tuple(sizes[x] for x in gate.split()[1:]))


def _check_inputs_are_unchanged(device, site, keep):
    module, table = _module(site, device, BF16), site.table(device, BF16)
    hidden, state = _inputs(site, device, BF16, 1 if keep is None else len(keep))
    gate, mask = state.flip(-1) * 0.5, _bias(site, device, BF16)
    inputs = {"hidden": hidden, "state": state, "gate": gate, "mask": mask, "cos": table.cos}
    inputs |= {"sin": table.sin, **module.state_dict()}
    inputs |= {} if keep is None else {"keep": keep}

    def changed_or_shared(residual):
        """The inputs that a call changes, and those whose memory a result uses."""
        before = {name: x.clone() for name, x in inputs.items()}
        with torch.no_grad():
            update = module(hidden, table, mask=mask, keep=keep)
            results = update, residual(state, update, gate)
        storages = {x.untyped_storage().data_ptr() for x in results}
        changed = {name for name, x in inputs.items() if not _same_bits(x, before[name])}
        return changed, {n for n, x in inputs.items() if x.untyped_storage().data_ptr() in storages}

    assert changed_or_shared(gated_residual) == (set(), set())
    assert changed_or_shared(lambda s, u, g: s.add_(u * g)) == ({"state"}, {"state"})


@pytest.mark.parametrize("keep", [None, [0], [1, 0]], ids=str)
@on_sites(["small"], ["reduced"])
def test_callers_tensors_are_unchanged(device, site, keep):
    keep = None if keep is None else torch.tensor(keep, dtype=BF16)
    _check_inputs_are_unchanged(device, SITES[site], keep)


# --- the pinned code ----------------------------------------------------------------------------

# What the pinned configurator requires, and the head gate. Positions have their code defaults.
HEADER = {"num_layers": 1, "num_attention_heads": 32, "audio_num_attention_heads": 32}
HEADER |= {"dropout": 0.0, "num_vector_embeds": None, "num_embeds_ada_norm": 1000}
HEADER |= {"activation_fn": "gelu-approximate", "positional_embedding_type": "rope"}
HEADER |= dict.fromkeys(["standardization_norm", "qk_norm"], "rms_norm")
HEADER |= dict.fromkeys("attention_bias cross_attention_norm av_cross_ada_norm".split(), True)
HEADER |= dict.fromkeys("use_audio_video_cross_attention use_middle_indices_grid".split(), True)
HEADER |= dict.fromkeys("caption_proj_before_connector apply_gated_attention".split(), True)
HEADER |= dict.fromkeys("use_linear_projection only_cross_attention share_ff".split(), False)
HEADER |= dict.fromkeys("double_self_attention upcast_attention".split(), False)
HEADER["norm_elementwise_affine"] = False


def _pinned_table(stream, positions, dtype, **header):
    """The table that the pinned model makes for a checkpoint header."""
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    with torch.device("meta"):
        config = {"config": {"transformer": {**HEADER, **header}}}
        model = LTXModelConfigurator.from_metadata(config)
    make = getattr(model, f"{stream}_args_preprocessor").simple_preprocessor
    settings = make.inner_dim, make.max_pos, make.use_middle_indices_grid, make.num_attention_heads
    return make._prepare_positional_embeddings(positions, *settings, dtype)


def _check_table_bits(stream, device, site):
    positions = site.positions(device).repeat(2, 1, 1, 1)
    for dtype in (BF16, FP32):
        table = rotary_table(site.angles(positions), site.heads, dtype)
        pinned = _pinned_table(stream, positions, dtype, frequencies_precision="float64")
        assert all(map(_same_bits, table, pinned)), dtype
        fp32_grid = _pinned_table(stream, positions, dtype)
        assert not any(map(_same_bits, table, fp32_grid)), dtype


@needs_newer_torch
@on_sites(["small", "reduced"], ["reduced", "p0"])
def test_live_reference_matches_table_bits(ltx_ref, device, site):  # noqa: F811
    _check_table_bits("video", device, SITES[site])


def _check_module_bits(device, site, dtype, gated):
    """The output and all gradients. Row 20 covers real weights."""
    from ltx_core.model.transformer.attention import Attention

    module, table = _module(site, device, dtype, gated=gated), site.table(device, dtype)
    sizes = {"heads": site.heads.heads, "dim_head": site.heads.dim_head, "norm_eps": EPS}
    with torch.device("meta"):
        pinned = Attention(site.heads.width, apply_gated_attention=gated, **sizes)
    pinned = pinned.to(dtype).to_empty(device=device)
    pinned.load_state_dict(module.state_dict())
    if device == "cuda":
        strict_profile.pin_vendor_attention(pinned)
    masks = None, _bias(site, device, dtype)
    for keep, mask in itertools.product((None, [0], [0, 0], [1, 0], [0, 1]), masks):
        hidden, cotangent = _inputs(site, device, dtype, len(keep or [1]))
        ours = {"mask": mask, "keep": None if keep is None else torch.tensor(keep, dtype=dtype)}
        theirs = {"mask": mask, "pe": tuple(table), "all_perturbed": keep in ([0], [0, 0])}
        if keep and any(keep):
            theirs["perturbation_mask"] = ours["keep"].view(-1, 1, 1).to(device)
        for name, x in (("contiguous", hidden), ("transposed", hidden.mT.contiguous().mT)):
            actual = _module_outcome(module, x, cotangent, table=table, **ours)
            expected = _module_outcome(pinned, x, cotangent, **theirs)
            assert len(actual) == (14 if gated else 12) and actual.keys() == expected.keys()
            for tensor, value in actual.items():
                where = (dtype, keep, mask is not None, name, tensor)
                assert (value is None) == (expected[tensor] is None), where
                assert value is None or _same_bits(value, expected[tensor]), where


@needs_newer_torch
@pytest.mark.parametrize("gated", [True, False], ids=["gate", "no-gate"])
@on_sites(["small"], ["reduced", "p0"])
def test_live_reference_matches_bits(ltx_ref, device, site, gated):  # noqa: F811
    for dtype in DTYPES[device]:
        _check_module_bits(device, SITES[site], dtype, gated)


# --- recorded runs on the approved card ---------------------------------------------------------

LINEAR_ROUTES = ["linear_bias", "linear_bias.backward"]


def _check_recorded_run(site):
    """``run_probe`` also repeats each run. With only perturbed samples, no attention may run."""
    module, table = _module(site, "cuda", BF16), site.table("cuda", BF16)
    hidden, cotangent = _inputs(site, "cuda", BF16)
    weights = module.state_dict()
    passed = [name for name in weights if name.startswith(("to_v", "to_out"))]
    operators = LINEAR_ROUTES + row11.NORM_ROUTES + row11.UNMASKED_ROUTES
    cases = (None, list(weights), operators), (torch.zeros(1), passed, LINEAR_ROUTES)
    for keep, names, routes in cases:

        def call(hidden, *tensors):
            arguments = dict(zip(names, tensors)), (hidden, table), {"keep": keep}  # noqa: B023
            return torch.func.functional_call(module, *arguments)

        layouts = ["BTD"] + ["OI" if weights[name].ndim == 2 else "O" for name in names]
        inputs = [hidden, *(weights[name] for name in names)]
        with record_routes() as recorder:
            strict_probe.run_probe("module", call, inputs, layouts, cotangent, "BTD")
        runtime = recorder.runtime(**({} if keep is None else row07.DECLARED))
        check_strict_run(row07.manifest(runtime), routes)
        found = {key: value for key, value in runtime.items() if key.startswith("route.")}
        assert found == {f"route.{name}": row07.ROUTES[name] for name in routes}
    row07.rejected(runtime, "route.attention_unmasked", "is missing", operators)


@needs_approved_gpu
def test_cuda_run_records_its_kernels():
    _check_recorded_run(SITES["p0"])


# --- unsupported inputs -------------------------------------------------------------------------


def _assert_rejected(function, cases, name, error=ValueError, **kwargs):
    for args in cases:
        with pytest.raises(error, match=name):
            function(*args, **kwargs)


def test_rotary_inputs_are_checked():
    heads, time = HeadLayout(2, 16), rope.RotaryLayout((20,), 10000.0)
    bad = [([20], 1e4), ((), 1e4), ((0,), 1e4), ((-20,), 1e4), ((float("nan"),), 1e4), (20, 1e4)]
    bad += [((20,), theta) for theta in (None, 0.0, -1e4, float("nan"), float("inf"))]
    _assert_rejected(rope.RotaryLayout, bad, "max_pos|theta", rope.RotaryInputError)

    positions = SITES["small"].positions("cpu")
    middle = middle_positions(positions)
    bad = [None, positions.bfloat16(), positions.double(), positions.int(), positions[..., 0]]
    bad += [positions[..., :1], positions[0], positions[:, :, :0]]
    _assert_rejected(middle_positions, [(x,) for x in bad], "positions", rope.RotaryInputError)

    # One position per token, as in row 14.
    steps = torch.arange(5)[None, None]
    assert rotary_angles(steps.float(), HeadLayout(30, 128), time).shape == (1, 5, 1920)
    angles = rotary_angles(middle, heads, rope.VIDEO_ROTARY)
    bad = [None, middle.bfloat16(), middle.double(), positions, middle[0], middle[:, :, :0]]
    cases = [(x, heads, rope.VIDEO_ROTARY) for x in [*bad, middle[:, :1]]]
    cases += [(steps, heads, time), (middle, heads, time)]
    # An odd head width, and a layout with fewer pairs than axes.
    cases += [(middle, HeadLayout(*sizes), rope.VIDEO_ROTARY) for sizes in ((2, 15), (1, 4))]
    _assert_rejected(rotary_angles, cases, None, rope.RotaryInputError)

    bad = [None, angles.bfloat16(), angles.double(), angles[0], angles[..., 1:], angles[:, :0]]
    cases = [(x, heads, BF16) for x in bad] + [(angles, heads, x) for x in (None, torch.int32)]
    cases += [(angles[..., :14], HeadLayout(2, 15), BF16)]
    _assert_rejected(rotary_table, cases, "angles|dtype|dim_head", rope.RotaryInputError)

    x, table = torch.ones(2, 60, heads.width, dtype=BF16), rotary_table(angles, heads, BF16)
    cos, sin = table
    both = rope.RotaryTable(cos.repeat(2, 1, 1, 1), sin.repeat(2, 1, 1, 1))
    assert torch.equal(apply_rotary(x, table, heads), apply_rotary(x, both, heads))
    narrow = HeadLayout(2, 8)
    audio = rotary_table(rotary_angles(middle[:, :1], narrow, time), narrow, BF16)
    bad = [(None, table), (x[0], table), (x[..., :16], table), (x.float(), table), (x, audio)]
    bad += [(x[:, :59], table), (x.repeat(2, 1, 1)[:3], both), (x.to("meta"), table)]
    tables = rope.RotaryTable(cos, sin.float()), rope.RotaryTable(cos.float(), sin), (cos, sin)
    unequal = rope.RotaryTable(both.cos, sin), rope.RotaryTable(cos, both.sin)
    bad += [(x, wrong) for wrong in (*tables, *unequal)]
    _assert_rejected(apply_rotary, [(*args, heads) for args in bad], None, rope.RotaryInputError)


def test_module_inputs_are_checked():
    heads = HeadLayout(2, 16)
    for given in ({"eps": EPS}, {"gated": True}):
        _assert_rejected(SelfAttention, [(heads,)], "missing", TypeError, **given)
    for wrong in (None, 0, 1):
        _assert_rejected(SelfAttention, [(heads,)], "gated", eps=EPS, gated=wrong)
    for wrong in (None, 0.0, -1e-6, float("nan"), float("inf")):
        _assert_rejected(SelfAttention, [(heads,)], "eps", eps=wrong, gated=True)
    gated, ungated = (SelfAttention(heads, eps=EPS, gated=x) for x in (True, False))
    for target, source in ((ungated, gated), (gated, ungated)):
        weights = source.state_dict()
        _assert_rejected(target.load_state_dict, [(weights,)], "to_gate_logits", RuntimeError)
    linears = {f"{name}.{kind}" for name in PROJECTIONS for kind in ("weight", "bias")}
    assert set(gated.state_dict()) == linears | {"q_norm.weight", "k_norm.weight"}

    small = Site(heads, rope.VIDEO_ROTARY, SITES["small"].latent)
    inputs = hidden, _ = torch.ones(2, 60, heads.width), small.table("cpu", FP32)
    keep = torch.tensor([1.0, 0.0])
    assert gated(*inputs, keep=keep).shape == hidden.shape
    norm = mock.Mock(wraps=self_attention.projected_rms_norm)
    with mock.patch.object(self_attention, "projected_rms_norm", norm):
        SelfAttention(heads, eps=0.5, gated=True)(*inputs)
    assert [call.kwargs["eps"] for call in norm.call_args_list] == [0.5, 0.5]
    bad = [None, hidden[0], hidden[..., :16], hidden.int(), hidden[:, :0]]
    for given in (None, torch.zeros(2)):  # without attention, no later check sees the shape
        _assert_rejected(gated, [(x, inputs[1]) for x in bad], "hidden", keep=given)
    bad = [keep / 2, keep * float("nan"), keep * 2, -keep, keep.view(-1, 1, 1), keep[:1]]
    for wrong in [*bad, keep.repeat(2), keep.to("meta"), [1.0, 0.0], torch.tensor(1.0)]:
        _assert_rejected(gated, [inputs], "keep", keep=wrong)


def test_residual_inputs_are_checked():
    x = torch.ones(2, 3, 4, dtype=BF16)
    for gate in (x[:, :1], x[:, :1, :1]):
        assert gated_residual(x, x, gate, samplewise=True).shape == x.shape
    _assert_rejected(gated_residual, [(None, x, x)], "state")
    bad = [None, x.float(), x.to("meta"), x[:, :1], x[:1], x[..., :1]]
    _assert_rejected(gated_residual, [(x, update, x) for update in bad], "update")
    _assert_rejected(gated_residual, [(x, x, gate) for gate in bad], "gate")
    bad = [x, x[:1, :1], x[..., :1], x[:, 0], x[:, :1, :2], x[:, :1].float()]
    _assert_rejected(gated_residual, [(x, x, gate) for gate in bad], "gate", samplewise=True)
