# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 audio-video cross-attention (RFC #1208 row 16).

An FP64 oracle grades one direction on the states that it received: the FP32 output and all 19
gradients on the CPU, and each BF16 step on the approved GPU, at the shapes of the first milestone.
The negative controls run the code under test with one mistake. Set ``LTX2_REF`` to also compare
bits with the pinned block. ``-s`` shows the ratios. All inputs are drawn on the CPU, so that every
GPU model gets the same ones.

Correct BF16 code can miss the tier for the gradients of Q and K in attention, of the rotation
behind it, and of the states, the modulation values and the weights through the whole direction, so
these are only printed.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
from dataclasses import dataclass, replace
from unittest import mock

import pytest
import torch

from rl_engine.models.ltx import (
    adaln,
    av_attention,
    guidance,
    rope,
    self_attention,
    strict_probe,
    strict_profile,
)
from rl_engine.models.ltx.adaln import AdaLNInputError, ShiftScaleGate
from rl_engine.models.ltx.attention import AUDIO_HEADS, VIDEO_HEADS, AttentionInputError
from rl_engine.models.ltx.av_attention import AVInput, CrossAttention, av_residual, time_table
from rl_engine.models.ltx.checkpoint_identity import COMPONENTS
from rl_engine.models.ltx.rope import RotaryInputError, RotaryTable
from tests.models.ltx import test_attention_qk_gate as row11
from tests.models.ltx import test_audio_self_attention as row13
from tests.models.ltx import test_strict_cuda_profile as row07
from tests.models.ltx import test_timestep_adaln as row10
from tests.models.ltx import test_video_self_attention as row12
from tests.models.ltx.test_attention_qk_gate import BF16, EPS, FP32, _environment  # noqa: F401
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio
from tests.models.ltx.test_strict_cuda_profile import needs_approved_gpu, needs_newer_torch

HEADER = COMPONENTS["transformer"]["metadata"]["config"]["transformer"]
WIDTHS = {"video": VIDEO_HEADS.width, "audio": AUDIO_HEADS.width}
AUDIO_TOKENS = {"p0": 126, "reduced": 51, "small": 18}  # and 6,144, 672 and 60 video tokens
# The stream that receives, and the one that serves as context.
DIRECTIONS = {"audio_to_video": ("video", "audio"), "video_to_audio": ("audio", "video")}
OTHER = dict(zip(DIRECTIONS, reversed(DIRECTIONS)))
# The inputs that must get a gradient. The names of the context start with ``c_``.
INPUTS = ("state", "shift", "scale", "gate", "c_state", "c_shift", "c_scale")
every_direction = pytest.mark.parametrize("direction", DIRECTIONS)
every_stream = pytest.mark.parametrize("stream", WIDTHS)
every_dtype = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
on_every_site = row12.on_sites(["small"], ["reduced", "p0"])
on_cuda = row12.on_sites([], ["reduced", "p0"])


# --- inputs and oracle --------------------------------------------------------------------------


class TimeSite(row12.Site):
    """The time axis of a stream, with the heads of both directions."""

    def positions(self, device):
        return super().positions(device)[:, :1]

    def exact_middle(self, device):
        return super().exact_middle(device)[:, :1]


def _time_site(stream, site):
    shapes = {"video": (1, 128, *row12.GRIDS[site]), "audio": (1, 8, AUDIO_TOKENS[site], 16)}
    return TimeSite(AUDIO_HEADS, rope.TIME_ROTARY, shapes[stream])


def _positions(stream, site, device, batch=1):
    """All axes of the stream. Each sample is one second later in its clip than the one before."""
    first = row12.Site.positions(_time_site(stream, site), device)
    second = first.new_tensor([1, 0, 0][: first.shape[1]])[:, None, None]
    return torch.cat([first + i * second for i in range(batch)])


def _normal(shape, seed, device="cpu", dtype=BF16):
    """BF16 values, also for an FP32 run."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return x.bfloat16().to(device, dtype)


def _module(direction, device, dtype, bias=0.1, eps=EPS):
    """Weights that keep an RMS near 1. ``bias`` scales that of Q, K and V."""
    widths = dict(zip(("query_width", "context_width"), map(WIDTHS.get, DIRECTIONS[direction])))
    with torch.device("meta"):
        module = CrossAttention(AUDIO_HEADS, **widths, eps=eps, gated=True)
    module, scales = module.to(dtype).to_empty(device=device), {f"to_{x}.bias": bias for x in "qkv"}
    for i, (name, weight) in enumerate(sorted(module.named_parameters())):
        noise = _normal(weight.shape, 100 + 20 * list(DIRECTIONS).index(direction) + i).float()
        scale = weight.shape[1] ** -0.5 if weight.ndim == 2 else scales.get(name, 0.1)
        noise = 1 + 0.2 * noise if "norm" in name else noise * scale
        weight.data.copy_(noise.bfloat16())
    return module


def _av_inputs(x):
    """The receiver and the source."""
    values = (ShiftScaleGate(*(x[p + n] for n in ("shift", "scale", "gate"))) for p in ("", "c_"))
    return [AVInput(x[f"{p}state"], v, x[f"{p}table"]) for p, v in zip(("", "c_"), values)]


@dataclass(frozen=True)
class Case:
    """One direction: its module, its inputs by name, and the cotangent of its output."""

    module: CrossAttention
    inputs: dict
    cotangent: torch.Tensor

    def run(self, keep=None, **changed):
        return av_residual(self.module, *_av_inputs(self.inputs | changed), keep=keep)

    def _outcome(self, output, leaves):
        """The output and all 19 gradients, by name: 2 states, 5 values and 12 weights."""
        given = list(leaves.values()), self.cotangent.to(output.dtype)
        gradients = torch.autograd.grad(output, *given, allow_unused=True)
        return {"output": output.detach(), **dict(zip(leaves, gradients, strict=True))}

    def actual(self, keep=None):
        leaves = {name: self.inputs[name].detach().requires_grad_() for name in INPUTS}
        output = self.run(keep, **leaves)
        return self._outcome(output, leaves | dict(self.module.named_parameters()))

    def expected(self, keep=None):
        """In FP64, one sample at a time and without any function of the model."""
        tensors = {n: self.inputs[n] for n in INPUTS} | self.module.state_dict()
        leaves = {name: x.double().requires_grad_() for name, x in tensors.items()}
        kept = [1] * len(self.cotangent) if keep is None else keep.tolist()
        norm = functools.partial(row11._oracle_norm, eps=self.module.eps)

        def linear(name, x):
            return x @ leaves[f"{name}.weight"].mT + leaves[f"{name}.bias"]

        def rotated(name, x, table):
            projected = norm(linear(f"to_{name}", x), leaves[f"{name}_norm.weight"])
            return row12._oracle_rotation(projected, table, AUDIO_HEADS)

        def sample(i):
            state, shift, scale, gate, c_state, c_shift, c_scale = (leaves[n][[i]] for n in INPUTS)
            if not kept[i]:
                return state
            tables = (RotaryTable(*(x[[i]] for x in self.inputs[n])) for n in ("table", "c_table"))
            hidden = norm(state, 1.0) * (1 + scale) + shift
            context = norm(c_state, 1.0) * (1 + c_scale) + c_shift
            q, k = (rotated(*x) for x in zip("qk", (hidden, context), tables))
            out = row11._oracle_attention(q, k, linear("to_v", context), AUDIO_HEADS)
            out = row11._oracle_gate(out, linear("to_gate_logits", hidden), AUDIO_HEADS)
            return state + linear("to_out.0", out) * gate

        return self._outcome(torch.cat([sample(i) for i in range(len(kept))]), leaves)


def _cases(site, device, dtype, batch=1, **weights):
    """Both directions, on the same two states. The energy of a state changes along its tokens."""
    streams, cases, normal = {}, {}, functools.partial(_normal, device=device, dtype=dtype)
    for i, (stream, width) in enumerate(WIDTHS.items()):
        positions = _positions(stream, site, device, batch)
        spread = torch.linspace(0.5, 2, positions.shape[2])[:, None]
        state = _normal((batch, len(spread), width), i).float() * spread
        streams[stream] = state.bfloat16().to(device, dtype), time_table(positions, dtype)
    for i, (direction, pair) in enumerate(DIRECTIONS.items(), 1):
        x = {}
        for part, stream, seed in zip(("", "c_"), pair, (10 * i, 10 * i + 5)):
            x[f"{part}state"], x[f"{part}table"] = state, _ = streams[stream]
            x[f"{part}shift"] = normal(state.shape, seed) * 0.5
            x[f"{part}scale"] = normal(state.shape, seed + 1) * 0.5
            x[f"{part}gate"] = normal((batch, 1, state.shape[2]), seed + 2)
        x["c_gate"] *= float("nan")  # nothing may read it
        cotangent = normal(x["state"].shape, 30 + i)
        cotangent[:, 0] = -0.0
        cases[direction] = Case(_module(direction, device, dtype, **weights), x, cotangent)
    return cases


def _assert_wrong(outputs, expected, printed=()):
    """Each of these outputs must leave the tier."""
    ratios = {name: [_tier_ratio(x, expected, "attention")] for name, x in outputs.items()}
    print("\n  only printed:", {name: ratios.pop(name) for name in printed}, end="")
    row12._assert_all_fail(ratios)


# Each mistake changes the full positions of a stream and keeps their shape.
WRONG_TIMES = {
    "start": lambda x: x[..., :1].expand_as(x),
    "token index": lambda x: torch.ones_like(x).cumsum(2) - x.new_tensor([1, 0]),
}
WRONG_TIMES = {
    "video": WRONG_TIMES | {"height": lambda x: x[:, [1, 0, 2]]},
    "audio": WRONG_TIMES | {"one token late": row13._of_previous_token},
}


@row12.on_sites(["reduced", "p0"], ["reduced", "p0"])
@every_stream
def test_time_tables_match_fp64(device, site, stream):
    graded, positions = _time_site(stream, site), _positions(stream, site, device)
    wrong = {name: change(positions) for name, change in WRONG_TIMES[stream].items()}
    angles = {name: lambda _, x=x: graded.angles(x[:, :1]) for name, x in wrong.items()}
    row12._check_table(device, graded, angles)
    for dtype in (BF16, FP32):  # ``time_table`` gives the table that is graded above
        table = time_table(positions, dtype)
        assert all(map(_same_bits, table, graded.table(device, dtype)))
        assert not any(
            _same_bits(*x) for y in wrong.values() for x in zip(time_table(y, dtype), table)
        )


@every_dtype
@on_every_site
def test_rotation_meets_its_tier(monkeypatch, device, site, dtype):
    """The video side, for Gaussian values as in row 12, which draws them on the device. Row 13 has
    the audio side."""
    random = lambda _, seed: lambda *shape: _normal(shape, seed, device, FP32)  # noqa: E731
    monkeypatch.setattr(row11, "_random", random)
    graded, start = _time_site("video", site), WRONG_TIMES["video"]["start"]
    row12._check_rotation(device, graded, dtype, lambda x: graded.angles(start(x)))


def test_constants_match_the_pinned_header():
    """The pinned model takes the larger ``max_pos`` of the two streams for this attention."""
    longest = "positional_embedding_max_pos", "audio_positional_embedding_max_pos"
    ours = {"norm_eps": EPS, "positional_embedding_theta": rope.TIME_ROTARY.theta}
    ours |= {"frequencies_precision": "float64", "use_middle_indices_grid": True}
    ours |= {"apply_gated_attention": True, "audio_cross_attention_dim": AUDIO_HEADS.width}
    for part, heads in (("", VIDEO_HEADS), ("audio_", AUDIO_HEADS)):
        ours[f"{part}num_attention_heads"] = heads.heads
        ours[f"{part}attention_head_dim"] = heads.dim_head

    def matches(**changed):
        header = HEADER | changed
        same = all(header[name] == value for name, value in ours.items())
        return same and (max(header[x][0] for x in longest),) == rope.TIME_ROTARY.max_pos

    assert matches() and not any(matches(**{name: None}) for name in ours)
    assert not any(matches(**{name: [40]}) for name in longest)


# --- one direction ------------------------------------------------------------------------------


def _wrong_outputs(cases, direction, site):
    """The output of each mistake: a wrong input, or one changed step."""
    case, other = cases[direction], cases[OTHER[direction]].inputs
    x, zero = case.inputs, torch.zeros_like
    wrong = {"no gate": {"gate": torch.ones_like(x["gate"])}, "skipped": {"keep": torch.zeros(1)}}
    for (part, opposite), stream in zip((("", "c_"), ("c_", "")), DIRECTIONS[direction]):
        table, shift, scale = (part + name for name in ("table", "shift", "scale"))
        cos, sin = x[table]
        wrong[f"{table}: not rotated"] = {table: RotaryTable(torch.ones_like(cos), zero(sin))}
        for name, change in WRONG_TIMES[stream].items():
            positions = change(_positions(stream, site, cos.device))
            wrong[f"{table}: {name}"] = {table: time_table(positions, cos.dtype)}
        wrong[f"{shift} and {scale} swapped"] = {shift: x[scale], scale: x[shift]}
        wrong[f"no {shift}, {scale}"] = {shift: zero(x[shift]), scale: zero(x[scale])}
        values = other[f"{opposite}shift"], other[f"{opposite}scale"]  # of the same stream
        wrong[f"{shift}, {scale}: other direction"] = dict(zip((shift, scale), values))
    yield from ((name, case.run(**changed)) for name, changed in wrong.items())
    with row12._changed(case.module, "to_gate_logits", lambda y, _: y * 0):
        yield "no head gate", case.run()
    with row12._swapped_norms(case.module):
        yield "norm weights swapped", case.run()
    with mock.patch.object(av_attention, "state_rms_norm", lambda y, eps: y):
        yield "no state norm", case.run()


def _check_direction(site, device, dtype, direction, printed=(), **weights):
    """Return the exact results and the ratios of the output and of all gradients."""
    cases = _cases(site, device, dtype, **weights)
    expected = cases[direction].expected()
    ratios = row12._module_ratios(cases[direction].actual(), expected)
    print(f"\n{direction} {site}", {n: f"{x:.3f}" for n, x in ratios.items()}, end="")
    with torch.no_grad():
        wrong = dict(_wrong_outputs(cases, direction, site))
    if "eps" in weights:
        wrong["eps 1e-6"] = _cases(site, device, dtype)[direction].run().detach()
    _assert_wrong(wrong, expected["output"], printed)
    return expected, ratios


@pytest.mark.parametrize("weights", [{}, {"bias": 1.0}, {"eps": 0.25}], ids=str)
@every_direction
def test_direction_meets_the_fp32_tier(direction, weights):
    """The output and all 19 gradients. An ``eps`` of 0.25 shows that all four norms take the one of
    the module, which these states hide at 1e-6."""
    expected, ratios = _check_direction("small", "cpu", FP32, direction, **weights)
    row12._assert_in_tier("all", list(ratios.values()))
    assert len(ratios) == 20
    for x in expected.values():
        row11._assert_tier_rejects_wrong_results([x], FP32, ["attention"])


@on_cuda
@every_direction
def test_cuda_direction(device, site, direction):
    """The BF16 output, as a check of these fixed inputs only.

    No tier is made for the roundings of a whole chain, and other inputs can miss it. The gradients
    are only printed, and some miss it here. Swapped norm weights are only printed too, because
    their ratio can be close to 1.
    """
    _, ratios = _check_direction(site, device, BF16, direction, ["norm weights swapped"])
    row12._assert_in_tier("output", [ratios["output"]])


# For each function: how many of its arguments get a gradient, its tiers and its oracle.
STEPS = {
    "state_rms_norm": (1, ("reduction",) * 2, lambda x, eps: row11._oracle_norm(x, 1.0, eps)),
    "apply_shift_scale": (3, ("elementwise",) * 4, lambda x, a, b: x * (1 + b) + a),
    "linear": (3, ("reduction",) * 4, lambda x, weight, bias: x @ weight.mT + bias),
    "projected_rms_norm": (2, row11.NORM_TIER, lambda x, w, _, eps: row11._oracle_norm(x, w, eps)),
    "apply_rotary": (1, ("elementwise",) * 2, row12._oracle_rotation),
    "head_attention": (3, row11.ATTENTION_TIER, row11._oracle_attention),
    "head_gate": (2, row11.GATE_TIER, row11._oracle_gate),
    # The gate has one value for all tokens, so its gradient is a sum.
    "gated_residual": (3, ("elementwise",) * 3 + ("reduction",), lambda x, u, g, **_: x + u * g),
}
CALLS = dict(zip(STEPS, (2, 2, 5, 2, 2, 1, 1, 1), strict=True))
PRINTED = {"head_attention": (1, 2), "apply_rotary": (1,)}  # see the module docstring


@on_cuda
@every_direction
def test_each_step_meets_its_tier(device, site, direction):
    """In BF16, on the tensors and the cotangent that each step received inside the direction."""
    case, steps, linears = _cases(site, device, BF16)[direction], [], []

    def recorded(name, function, *args, **kwargs):
        count, _, oracle = STEPS[name]
        inputs = [x.view_as(x) for x in args[:count]]  # so that each step has its own gradients
        output = function(*inputs, *args[count:], **kwargs)
        exact = lambda *x: oracle(*x, *args[count:], **kwargs)  # noqa: E731
        steps.append((name, exact, inputs, output))
        return output

    with contextlib.ExitStack() as patches:
        homes = av_attention, self_attention, torch.nn.functional
        for name, home in itertools.product(STEPS, homes):
            if hasattr(home, name):
                wrapped = functools.partial(recorded, name, getattr(home, name))
                patches.enter_context(mock.patch.object(home, name, wrapped))
        output = case.run(**{name: case.inputs[name].requires_grad_() for name in INPUTS})
    names = [step[0] for step in steps]
    assert {name: names.count(name) for name in STEPS} == CALLS
    tensors = [x for *_, inputs, value in steps for x in (value, *inputs)]
    gradients = iter(torch.autograd.grad(output, tensors, case.cotangent))
    for name, exact, inputs, value in steps:
        tier, printed = STEPS[name][1], PRINTED.get(name, ())
        cotangent, *own = itertools.islice(gradients, len(tier))
        expected = row11._widened(exact, inputs, cotangent)
        ratios = row11._ratios([value.detach(), *own], expected, tier)
        print(f"\n{direction} {site} {name}: {[f'{x:.3f}' for x in ratios]}, {printed=}", end="")
        assert set(row11._missed(ratios)) <= set(printed), (name, ratios)
        row11._assert_tier_rejects_wrong_results(expected, BF16, tier)
        linears += [(value.detach(), expected[0])] if name == "linear" else []
    pairs = [(x, y) for (x, _), (_, y) in itertools.permutations(linears, 2) if x.shape == y.shape]
    assert pairs  # at least K and V
    row12._assert_all_fail({"another linear": [_tier_ratio(*x, "reduction") for x in pairs]})


def _exchange(cases, keep=None, order=tuple(DIRECTIONS), updated=False):
    """Both directions, as row 18 will call them. ``keep`` has a row for each. With ``updated``, the
    second direction reads the new state of the first one, which is the mistake of the RFC row."""
    keep, outputs = dict(zip(DIRECTIONS, torch.ones(2, 1) if keep is None else keep)), {}
    for direction in order:
        context = {"c_state": outputs[OTHER[direction]]} if updated and outputs else {}
        outputs[direction] = cases[direction].run(keep[direction], **context).detach()
    return [outputs[direction] for direction in DIRECTIONS]


@on_every_site
def test_skip_masks(device, site):
    """Rows 2 and 3 of row 05's mask for all four passes, and masks that skip one direction."""
    plan = guidance.plan_guidance(*row13.ONE_STAGE, step_index=0)
    mask = plan.keep_mask()[2:, 28]
    assert guidance.PERTURBATIONS[2:] == ("skip_a2v_cross_attn", "skip_v2a_cross_attn")
    assert (plan.pass_ids, mask.tolist()) == (("cond", "uncond", "ptb", "mod"), [[1, 1, 1, 0]] * 2)
    for dtype in row12.DTYPES[device]:
        cases = _cases(site, device, dtype)
        states, new = [x.inputs["state"] for x in cases.values()], _exchange(cases)
        assert all((x != y).double().mean() > 0.5 for x, y in zip(states, new))

        def ran(keep):
            """Which directions ran. A state that did not change keeps its bits."""
            results = [*zip(_exchange(cases, keep), states, new)]  # noqa: B023
            assert all(_same_bits(x, old) != _same_bits(x, new) for x, old, new in results)
            return [_same_bits(x, new) for x, _, new in results]

        assert [ran(keep) for keep in mask.split(1, 1)] == [[True, True]] * 3 + [[False, False]]
        assert ran(1 - mask[:, :1]) == [False, False] and ran(1 - mask[:, 3:]) == [True, True]
        # The sensitivity case: a bypass that turns off one direction changes the other stream. The
        # mask of the other direction shows too.
        for on in range(2):
            keep = mask[:, 3:].clone()
            keep[on] = 1
            assert ran(keep) == [on == 0, on == 1] and ran(keep.flip(0)) == [on == 1, on == 0]


@on_every_site
@every_direction
def test_updated_state_fails_at_the_second_direction(device, site, direction):
    """The sensitivity case of the row. ``av_residual`` cannot know that a state is already updated,
    so a comparison must find it, first at the context that the second direction gets."""
    order, second = (OTHER[direction], direction), list(DIRECTIONS).index(direction)
    for dtype in row12.DTYPES[device]:
        cases, contexts = _cases(site, device, dtype), []
        case = cases[direction]
        state, shift, scale = (case.inputs[f"c_{x}"].double() for x in ("state", "shift", "scale"))
        exact = row11._oracle_norm(state, 1.0) * (1 + scale) + shift, case.expected()["output"]
        case.module.register_forward_pre_hook(lambda _, args: contexts.append(args[1].detach()))
        outputs = [_exchange(cases, order=order, updated=x)[second] for x in (False, True)]
        tiers = "elementwise", "attention"
        pairs = zip(contexts, outputs, strict=True)
        right, wrong = ([_tier_ratio(*x) for x in zip(pair, exact, tiers)] for pair in pairs)
        print(f"\n{device} {site} {dtype} {direction}, context and output: {right}", end="")
        assert _same_bits(outputs[0], case.run().detach())  # the other direction changed nothing
        assert dtype == BF16 or not row11._missed(right)
        row12._assert_all_fail({"updated state": wrong})


@pytest.mark.parametrize("keep", [None, [1, 1], [1, 0], [0, 1], [0, 0]], ids=str)
@every_direction
def test_each_sample_uses_its_own_inputs(direction, keep):
    """Two samples with their own states, values, positions and skip flags, against the oracle."""
    case = _cases("small", "cpu", FP32, batch=2)[direction]
    keep = None if keep is None else torch.tensor(keep, dtype=BF16)
    expected = case.expected(keep)
    ratios = row12._module_ratios(case.actual(keep), expected)
    # If all are skipped, only the receiver's state gets a gradient.
    assert len(ratios) == (20 if keep is None or keep.any() else 2)
    row12._assert_in_tier(f"keep {keep}", list(ratios.values()))
    if keep is None or keep[1]:
        wrong = {name: case.inputs[name][[0, 0]] for name in INPUTS}
        for name in ("table", "c_table"):
            wrong[name] = RotaryTable(*(x[[0, 0]] for x in case.inputs[name]))
        wrong = {name: case.run(keep, **{name: x}).detach() for name, x in wrong.items()}
        if keep is not None and not keep[0]:
            wrong["mask inverted"] = case.run(1 - keep).detach()
        _assert_wrong(wrong, expected["output"])


@on_every_site
@every_direction
def test_mixed_batch(device, site, direction):
    """At one batch size, a kept sample has the bits of a run without a mask, also in the gradients
    of its inputs. A skipped one keeps its values and passes its cotangent on."""
    for dtype in row12.DTYPES[device]:
        case = _cases(site, device, dtype, batch=2)[direction]
        case.inputs["state"][..., ::7] = -0.0  # the sum can turn it into 0.0: compare values
        passed = dict.fromkeys(INPUTS, torch.zeros(2, 1, 1, device=device))
        passed = {"output": case.inputs["state"], **passed, "state": case.cotangent}
        unmasked = case.actual()

        def wrong(kept, keep):
            """The tensors that are wrong for the kept sample, and for the skipped one."""
            run, skipped = case.actual(keep), 1 - kept  # noqa: B023
            missed = {n for n in passed if not _same_bits(run[n][kept], unmasked[n][kept])}  # noqa
            return missed, {n for n, x in passed.items() if (run[n][skipped] != x[skipped]).any()}

        for kept, keep in enumerate((torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))):
            assert wrong(kept, keep) == (set(), set())
            assert wrong(kept, 1 - keep) == (set(passed), set(passed))


@pytest.mark.parametrize("keep", [None, [0], [1, 0]], ids=str)
@row12.on_sites(["small"], ["reduced"])
@every_direction
def test_callers_tensors_are_unchanged(device, site, direction, keep):
    keep = None if keep is None else torch.tensor(keep, dtype=BF16)
    case = _cases(site, device, BF16, 1 if keep is None else len(keep))[direction]
    tables = {name: x for name, x in case.inputs.items() if "table" in name}
    inputs = {name: x for name, x in case.inputs.items() if name not in tables}
    inputs |= {(name, i): x for name, pair in tables.items() for i, x in enumerate(pair)}
    inputs |= case.module.state_dict() | {"keep": torch.ones(1) if keep is None else keep}

    def changed_and_shared():
        """The inputs that a call changes, and those whose memory the result uses."""
        before = {name: x.clone() for name, x in inputs.items()}
        with torch.no_grad():
            own = case.run(keep).untyped_storage().data_ptr()
        changed = {name for name, x in inputs.items() if not _same_bits(x, before[name])}
        return changed, {n for n, x in inputs.items() if x.untyped_storage().data_ptr() == own}

    skipped = keep is not None and not keep.any()  # then the result is the state itself
    assert changed_and_shared() == (set(), {"state"} if skipped else set())
    in_place = lambda x, update, gate, **_: x.add_(update * gate)  # noqa: E731
    with mock.patch.object(av_attention, "gated_residual", in_place):
        assert skipped or changed_and_shared() == ({"state"}, {"state"})


# --- the pinned code ----------------------------------------------------------------------------


def _pinned_model(cases, tables):
    """The pinned model of the released header with one block, our weights and row 10's embedders.
    Only self-attention, text attention and feed-forward are replaced, by zeros."""
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    with torch.device("meta"):
        config = {"transformer": {**HEADER, "num_layers": 1}}
        model = LTXModelConfigurator.from_metadata({"config": config})
    (block,), like = model.transformer_blocks, tables["video"]
    for name, x in list(block.named_parameters(recurse=False)):
        setattr(block, name, torch.nn.Parameter(like.new_zeros(x.shape)))
    for name in ("attn1", "attn2", "ff", "audio_attn1", "audio_attn2", "audio_ff"):
        delattr(block, name)
        setattr(block, name, lambda x, **_: torch.zeros_like(x))
    for stream, table in tables.items():
        setattr(block, f"scale_shift_table_a2v_ca_{stream}", table)
        make, own = getattr(model, f"{stream}_args_preprocessor"), vars(
            row10._embedders(stream, like.device.type, like.dtype)
        )
        pinned = {name: row10._pinned_embedder(embedder) for name, embedder in own.items()}
        make.cross_scale_shift_adaln = pinned["av_scale_shift"]
        make.cross_gate_adaln, make = pinned["av_gate"], make.simple_preprocessor
        make.adaln, make.prompt_adaln = pinned["block"], pinned["prompt"]
        make.patchify_proj = torch.nn.Identity()
    for direction, case in cases.items():  # the same parameters, not copies
        weights = case.module.state_dict(keep_vars=True)
        getattr(block, f"{direction}_attn").load_state_dict(weights, assign=True)
    if like.is_cuda:
        strict_profile.pin_vendor_attention(block)
    return model


def _prepared(model, stream, state, positions):
    """What the pinned ``prepare`` gives a stream, and row 10's rows for the same inputs. The sigmas
    of the streams differ. Two samples have their own sigmas and mask values."""
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.helpers import modality_from_latent_state

    masks = [(1.0,)] if len(state) == 1 else [(0.3, 1.0), (1.0, 0.3)]
    mask = DenoiseMask(row10._mask(state.shape[1], *masks)).compact(state.device)
    samples = torch.arange(1.0, 1 + len(state), device=state.device)
    sigma, other_sigma = (row10.SIGMAS[s] / samples for s in (stream, row10.OTHER[stream]))
    latent, text = LatentState(state, mask, positions, state), state[:, :3]
    modality = modality_from_latent_state(latent, text, sigma)
    make = getattr(model, f"{stream}_args_preprocessor")
    made = make.prepare(modality, replace(modality, sigma=other_sigma))
    names = "timestep_scale_multiplier", "av_ca_timestep_scale_multiplier"
    scales = dict(zip(row10.SCALES, (HEADER[name] for name in names)))
    rows = row10._stream(stream, state.device.type, *masks, dtype=state.dtype, scales=scales)
    assert torch.equal(rows.index, made.timestep_embedding.token_indices)
    pinned = made.cross_scale_shift_timestep.flatten(0, 1), made.cross_gate_timestep.flatten(0, 1)
    if len(state) == 1:  # with more rows in one call, the bits can differ, which row 10 grades
        assert all(map(_same_bits, (rows.av_scale_shift, rows.av_gate), pinned))
    return made, replace(rows, av_scale_shift=pinned[0])


@needs_newer_torch
@pytest.mark.parametrize("batch", [1, 2])
@on_every_site
def test_live_reference_matches_bits(ltx_ref, monkeypatch, device, site, batch):  # noqa: F811
    """The real configurator with the header of the release, its ``prepare`` and its block."""
    monkeypatch.setattr(row10, "_normal", _normal)
    tokens = {stream: _positions(stream, site, "cpu").shape[2] for stream in WIDTHS}
    monkeypatch.setitem(row10.SIZES, device, {s: (WIDTHS[s], n) for s, n in tokens.items()})
    for dtype in row12.DTYPES[device]:
        _check_pinned_bits(device, site, batch, dtype)


def _check_pinned_bits(device, site, batch, dtype):
    """For every pair of skip flags, with one backward through both directions, as in the block."""
    from ltx_core.guidance import perturbations as pinned

    cases = _cases(site, device, dtype, batch)
    tables = {s: torch.nn.Parameter(row10._table(s, "av", device, dtype)) for s in WIDTHS}
    model, made, rows, times, x = _pinned_model(cases, tables), {}, {}, {}, {}
    for case, (s, _) in zip(cases.values(), DIRECTIONS.values()):
        positions, state = _positions(s, site, device, batch), case.inputs["state"]
        (made[s], rows[s]), times[s] = _prepared(model, s, state, positions), time_table(
            positions, dtype
        )
        assert all(map(_same_bits, times[s], made[s].cross_positional_embeddings))
        x |= {s: state.requires_grad_(), f"{s} gate": made[s].cross_gate_timestep.requires_grad_()}

    def native(keep):
        for direction, row in zip(DIRECTIONS, keep):
            inputs = []
            for s in DIRECTIONS[direction]:
                stream = replace(rows[s], av_gate=x[f"{s} gate"].flatten(0, 1))
                inputs += [AVInput(x[s], adaln.av_values(tables[s], stream, direction), times[s])]
            yield av_residual(cases[direction].module, *inputs, keep=row)

    def reference(keep):
        kinds = list(pinned.PerturbationType)[2:]
        skips = [
            [pinned.Perturbation(k, None) for k, on in zip(kinds, y) if not on] for y in keep.T
        ]
        skips = [pinned.PerturbationConfig(sample) for sample in skips]
        skips = pinned.BatchedPerturbationConfig(skips, 1, device, dtype)
        args = [replace(made[s], x=x[s]) for s in WIDTHS]
        yield from (stream.x for stream in model._process_transformer_blocks(*args, skips))

    named = x | {f"{s} table": tables[s] for s in tables}
    named |= {(d, n): y for d in cases for n, y in cases[d].module.named_parameters()}
    flags = list(itertools.product((1.0, 0.0), repeat=batch))
    for keep in map(torch.tensor, itertools.product(flags, flags)):
        results = []
        for outputs in (list(native(keep)), list(reference(keep))):
            given = outputs, [*named.values()], [case.cotangent for case in cases.values()]
            results.append([*outputs, *torch.autograd.grad(*given, allow_unused=True)])
        assert len(results[0]) == 32  # and the gradients of 2 states, 2 gates, 2 tables, 24 weights
        for name, *pair in zip([*cases, *named], *results, strict=True):
            same = pair[0] is pair[1] if None in pair else _same_bits(*pair)
            assert same, (dtype, keep.tolist(), name)


@needs_approved_gpu
@every_direction
def test_cuda_run_records_its_kernels(direction):
    """``run_probe`` also repeats each run. The attention module is recorded alone too, because the
    norm of the states takes the same route as that of Q and K, and would hide a missing one."""
    case = _cases("p0", "cuda", BF16)[direction]
    module, x, weights = case.module, case.inputs, case.module.state_dict()
    routes = row12.LINEAR_ROUTES + row11.NORM_ROUTES + row11.UNMASKED_ROUTES

    def runtime(names, function):
        def call(*tensors):
            own = dict(zip(weights, tensors[len(names) :], strict=True))
            with torch.nn.utils.stateless._reparametrize_module(module, own):
                return function(*tensors[: len(names)])

        layouts = ["BTD"] * len(names) + ["OI" if w.ndim == 2 else "O" for w in weights.values()]
        inputs = [*(x[name] for name in names), *weights.values()]
        with strict_profile.record_routes() as recorder:
            strict_probe.run_probe("run", call, inputs, layouts, case.cotangent, "BTD")
        return recorder.runtime()

    alone = ("state", "c_state"), lambda *states: module(*states, x["table"], x["c_table"])
    whole = INPUTS, lambda *tensors: case.run(**dict(zip(INPUTS, tensors)))
    for run in (alone, whole):
        found = runtime(*run)
        strict_profile.check_strict_run(row07.manifest(found), routes)
        seen = {key: value for key, value in found.items() if key.startswith("route.")}
        assert seen == {f"route.{name}": row07.ROUTES[name] for name in routes}
    unfused = lambda y, weight, heads, eps: row11._oracle_norm(y, weight, eps)  # noqa: E731
    with mock.patch.object(self_attention, "projected_rms_norm", unfused):
        row07.rejected(runtime(*alone), "route.rms_norm", "is missing", routes)
        strict_profile.check_strict_run(row07.manifest(runtime(*whole)), routes)  # hidden
    with strict_profile.record_routes() as recorder:
        case.run(torch.zeros(1))
    assert not [k for k in recorder.runtime(**row07.DECLARED) if k.startswith("route.")]


# --- unsupported inputs -------------------------------------------------------------------------


def test_table_and_module_inputs_are_checked():
    x, rejects = _positions("video", "small", "cpu"), row12._assert_rejected
    bad = [None, x.bfloat16(), x.double(), x[:, :2], x[..., 0], x[..., :1], x[0], x[:, :, :0]]
    rejects(time_table, [(y, BF16) for y in bad], "positions", RotaryInputError)
    rejects(time_table, [(x, None), (x, torch.int32)], "dtype", RotaryInputError)
    good = {"query_width": 4096, "context_width": 2048, "eps": EPS, "gated": True}
    build = functools.partial(rejects, CrossAttention, [(AUDIO_HEADS,)])
    for name in good:
        build(name, TypeError, **{key: value for key, value in good.items() if key != name})
    bad = [{"eps": x} for x in (None, 0.0, -1e-6, float("nan"))]
    for wrong in bad + [{"gated": x} for x in (None, 0, 1)]:
        build(*wrong, AttentionInputError, **good | wrong)
    a2v, v2a = (_module(direction, "cpu", BF16) for direction in DIRECTIONS)
    ungated, weights = CrossAttention(AUDIO_HEADS, **good | {"gated": False}), a2v.state_dict()
    linears = {f"{name}.{kind}" for name in row12.PROJECTIONS for kind in ("weight", "bias")}
    assert set(weights) == linears | {"q_norm.weight", "k_norm.weight"}
    rejects(a2v.load_state_dict, [(v2a.state_dict(),)], "size mismatch", RuntimeError)
    rejects(v2a.load_state_dict, [(weights,)], "size mismatch", RuntimeError)
    rejects(ungated.load_state_dict, [(weights,)], "to_gate_logits", RuntimeError)


@every_direction
def test_direction_inputs_are_checked(direction):
    """Every accidental swap of the two streams is among the wrong inputs."""
    cases, off = _cases("small", "cpu", BF16, batch=2), torch.zeros(2)
    case, x = cases[direction], cases[direction].inputs

    def rejects(name, message, *wrong, error=AttentionInputError, keep=None):
        """Also another rank, width, dtype and token count, and the tensor of the other stream."""
        y, swapped = x[name], x[name[2:] if name.startswith("c_") else f"c_{name}"]
        if isinstance(y, torch.Tensor):
            wrong += y[0], y[..., :-1], y.int(), y[:, :0]
        for value in (None, swapped, *wrong):
            with pytest.raises(error, match=message):
                case.run(keep, **{name: value})

    def unlike(y):
        return y[:1], y.float(), y.to("meta")  # the batch, dtype and device of the receiver

    for keep in (None, off):
        rejects("state", "receiver.state", keep=keep)
    unread = dict.fromkeys(set(x) - {"state"})  # if all are skipped, only the state is looked at
    assert case.run(off, **unread) is x["state"]
    rejects("c_state", "source.state", *unlike(x["c_state"]))
    gate = x["gate"]
    rejects("gate", "receiver.values.gate", gate.expand_as(x["state"]), *unlike(gate))
    for part, name in itertools.product(("", "c_"), ("shift", "scale")):
        y = x[part + name]
        rejects(part + name, name, y[:, :1], *unlike(y), error=AdaLNInputError)
    for name in ("table", "c_table"):
        cos, sin = x[name]
        wrong = [RotaryTable(y, sin) for y in (cos[:, :, 1:], *unlike(cos))]
        rejects(name, "cos|sin|table", (cos, sin), *wrong, error=RotaryInputError)
    wrong = [torch.tensor(y) for y in ([0.5, 1], [float("nan"), 1], [2.0, 0], [-1.0, 0], [1.0])]
    wrong += [off[:, None, None], torch.zeros(3), off.to("meta"), torch.tensor(1.0), [1.0, 0.0]]
    for keep in wrong:
        with pytest.raises(AttentionInputError, match="keep"):
            case.run(keep)

    (receiver, source), module, other = _av_inputs(x), case.module, cases[OTHER[direction]].module
    for message, *args in (
        ("attention", None, receiver, source),
        ("receiver.state", other, receiver, source),
        ("receiver", module, tuple(receiver), source),
        ("source", module, receiver, tuple(source)),
        ("receiver.values", module, receiver._replace(values=tuple(receiver.values)), source),
        ("source.values", module, receiver, source._replace(values=tuple(source.values))),
    ):
        row12._assert_rejected(av_residual, [args], message, AttentionInputError)
    states, tables = (x["state"], x["c_state"]), (x["table"], x["c_table"])
    for name, state in zip(("context", "hidden"), states):
        row12._assert_rejected(module, [(state, state, *tables)], name, AttentionInputError)
    row12._assert_rejected(module, [(*states, *tables[::-1])], "cos", RotaryInputError)
