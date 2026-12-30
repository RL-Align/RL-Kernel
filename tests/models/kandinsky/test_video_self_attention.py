# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Kandinsky 6.0 Lite attention and its video self-attention (RFC #1209 row 14).

References written from the formulas, with their own angles, grade each operation on the tensors
that it received, and the FP32 module and sublayer from their inputs, for the value and every
gradient. In BF16 the roundings of a whole module add up, so its ratios are only printed, except
for the LoRA gradients, and its bits are compared with the pinned operators. Two tests need
Diffusers at the pinned commit. ``-s`` shows the ratios (see ``test_stream_mlp``). Random inputs are
drawn on the CPU, so every device gets the same ones. Rows 15 and 17 build their own ``Call``; their
modules need the ``pytestmark`` below.
"""

from __future__ import annotations

from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.contracts.numerical import resolve_tolerance
from rl_engine.models.kandinsky.attention import (
    QK_NORM_EPS,
    AttentionInputError,
    KandinskyAttention,
    record_attention_kernels,
    self_attention_residual,
)
from rl_engine.models.kandinsky.av_rope import KandinskyAVRoPE, apply_rotary
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.lora_target_map import LORA_TARGETS, add_lora
from rl_engine.models.kandinsky.strict_cuda_profile import (
    LITE_STRICT_CUDA_PROFILE,
    QUALIFIED_CUDA_PROFILES,
    collect_cuda_runtime,
    validate_strict_cuda_runtime,
)
from rl_engine.models.kandinsky.time_modulation import (
    KandinskyDecoderBlockModulation,
    ModulationParams,
    TimeModulationError,
    modulated_norm,
)
from tests.models.kandinsky.test_stream_mlp import (
    BF16,
    CONTRACT,
    FP32,
    _judge,
    _judge_wrong,
    _normal,
    _oracle_norm,
    _oracle_residual,
    _ratio,
    _run,
    _same_bits,
    every_device,
    every_dtype,
    needs_cuda,
)

pytestmark = pytest.mark.usefixtures("strict_when_cuda")

FP64 = torch.float64
# The BF16 RMSNorm and math attention kernel of PyTorch 2.4.1 can miss a tier that 2.13.0 meets.
# The boundary is that of the norm's default ``eps``: 2.6.0 has another one than 2.8.0.
OLD_TORCH = tuple(map(int, torch.__version__.split(".")[:2])) < (2, 8)
HEAD, SAMPLES = 64, 2
LINEARS, NORMS = ("to_query", "to_key", "to_value", "out_layer"), ("query_norm", "key_norm")
# Frames without the image tail, rows and columns. No grid is square, which would hide a swap.
SMALL, OTHER, REDUCED, RELEASED = (3, 4, 5), (2, 3, 4), (7, 8, 12), (31, 30, 54)
# The GPU runs have the released width.
every_case = pytest.mark.parametrize(
    "device, width, grid",
    [("cpu", 256, SMALL), ("cpu", 256, OTHER)]
    + [pytest.param("cuda", 1792, REDUCED, marks=needs_cuda)],
    ids=["cpu-3x4x5+1", "cpu-2x3x4+1", "cuda-7x8x12+1"],
)


# --- references ---------------------------------------------------------------------------------


def _axis_angles(positions, dim, scale=1.0):
    frequencies = 10000.0 ** (-torch.arange(dim // 2, dtype=FP64) / (dim // 2))
    return torch.outer(positions.double().cpu(), frequencies) * scale


def _video_angles(positions):
    """The angles of (frame, row, column) for each token. The column changes fastest."""
    axes = torch.cartesian_prod(*(x.cpu() for x in positions)).unbind(1)
    parts = zip(axes, (16, 24, 24), (1.0, 0.5, 0.5), strict=True)
    return torch.cat([_axis_angles(*part) for part in parts], 1)


def _oracle_linear(x, weight, bias):
    return x @ weight.mT + bias


def _oracle_rms_norm(x, weight, dims=(-1,)):
    """Other ``dims`` than the values of one head give a wrong norm."""
    return x / (x.square().mean(dims, keepdim=True) + 2.0**-23).sqrt() * weight


def _oracle_rotation(x, angles):
    first, second = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = (f(angles)[:, None].to(x) for f in (torch.cos, torch.sin))
    return torch.stack([first * cos - second * sin, second * cos + first * sin], -1).flatten(-2)


def _oracle_attention(query, key, value, mask=None):
    """Tensors are ``[B, T, heads, 64]``, and ``mask`` is ``[B, Tk]``."""
    scores = torch.einsum("bqhd,bkhd->bhqk", query, key) / query.shape[-1] ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask[:, None, None], -torch.inf)
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), value)


def _reference(oracle, inputs, cotangent):
    """FP32 for BF16 results, FP64 for FP32 results."""
    wide = FP32 if cotangent.dtype == BF16 else FP64
    return _run(oracle, [x.to(wide) for x in inputs], cotangent.to(wide))


@dataclass(frozen=True)
class Call:
    """One call of an attention module, with the exact angles of its tables."""

    module: KandinskyAttention
    inputs: tuple[Tensor, ...]  # hidden, or hidden and context
    ropes: tuple[Tensor, Tensor] | None  # of Q and of K
    angles: tuple[Tensor, Tensor] | None
    cotangent: Tensor
    mask: Tensor | None = None

    def __post_init__(self):
        strict = torch.are_deterministic_algorithms_enabled() or not self.cotangent.is_cuda
        assert strict, "use the fixture strict_when_cuda and a parameter named device"

    @property
    def weights(self):
        return dict(self.module.named_parameters())

    def run(self, *inputs):
        query_rope, key_rope = self.ropes or (None, None)
        inputs = inputs or self.inputs
        return self.module(*inputs, query_rope=query_rope, key_rope=key_rope, mask=self.mask)

    def results(self):
        """The output, and the gradients of the inputs and of the weights."""
        return _run(self.run, self.inputs, self.cotangent, self.weights.values())

    def reference(self):
        return _reference(self.oracle, [*self.inputs, *self.weights.values()], self.cotangent)

    def pinned_results(self):
        return _run(self.pinned, [*self.inputs, *self.weights.values()], self.cotangent)

    def oracle(self, *tensors):
        """The module from the formulas. It gets the inputs and then the weights."""
        hidden, source, linear, norm = self._split(tensors, _oracle_linear, _oracle_rms_norm)
        query, key = norm("query_norm", "to_query", hidden), norm("key_norm", "to_key", source)
        if self.angles:
            query, key = map(_oracle_rotation, (query, key), self.angles)
        value = linear("to_value", source).unflatten(-1, (-1, HEAD))
        out = _oracle_attention(query, key, value, self.mask)
        return linear("out_layer", out.flatten(-2))

    def pinned(self, *tensors):
        """The operators of ``Kandinsky6AttnProcessor`` at ef7ba9b2, in its order and dtypes."""

        def rms_norm(x, weight):
            return F.rms_norm(x, (HEAD,), weight, eps=2.0**-23)

        def rotate(x, rope):
            pairs = x.reshape(*x.shape[:-1], -1, 1, 2).float()
            return (rope * pairs).sum(-1).reshape(x.shape).to(x.dtype)

        hidden, source, linear, norm = self._split(tensors, F.linear, rms_norm)
        query, key = norm("query_norm", "to_query", hidden), norm("key_norm", "to_key", source)
        value = linear("to_value", source).unflatten(-1, (-1, HEAD))
        if self.ropes:
            query, key = map(rotate, (query, key), self.ropes)
        mask = None if self.mask is None else self.mask[:, None, None]
        heads = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        out = F.scaled_dot_product_attention(*heads, attn_mask=mask).permute(0, 2, 1, 3)
        return linear("out_layer", out.flatten(-2))

    def _split(self, tensors, linear, norm):
        count = len(self.inputs)
        weights = dict(zip(self.weights, tensors[count:], strict=True))

        def project(name, x):
            return linear(x, weights[f"{name}.weight"], weights[f"{name}.bias"])

        def normalize(name, projection, x):
            return norm(project(projection, x).unflatten(-1, (-1, HEAD)), weights[f"{name}.weight"])

        return tensors[0], tensors[count - 1], project, normalize


# --- fixtures -----------------------------------------------------------------------------------


def _attention(width, device, dtype, context_width=None):
    """Random weights, with biases of RMS 0.1 and norm weights from 0.6 to 2.1. The RMS of the
    released norm weights is 0.60 to 2.38, and their values spread wider. The heads of Q and K have
    an RMS from 0.4 to 1.5, so that a norm over a wrong axis shows."""
    with torch.device("meta"):
        module = KandinskyAttention(width, HEAD, context_width=context_width)
    energy, weights = torch.linspace(0.4, 1.5, width // HEAD).repeat_interleave(HEAD), {}
    for seed, (name, x) in enumerate(sorted(module.state_dict().items()), 100):
        if name.endswith("norm.weight"):
            x = 0.6 + 1.5 * torch.rand(HEAD, generator=torch.Generator().manual_seed(seed))
        else:
            x = _normal(x.shape, seed, "cpu", FP32, x.shape[1] ** -0.5 if x.ndim == 2 else 0.1)
        if name.startswith(("to_query", "to_key")):
            x = (x.movedim(0, -1) * energy).movedim(-1, 0)
        weights[name] = x.to(device, dtype)
    module.load_state_dict(weights, assign=True)
    return module.requires_grad_()


def _positions(grid, device, tail=0):
    """The frame, row and column indices. The image tail is one more frame, at position 0."""
    frames, rows, columns = grid
    axes = [*range(frames), tail], range(rows), range(columns)
    return tuple(torch.tensor([*axis], device=device) for axis in axes)


def _video_table(positions):
    return KandinskyAVRoPE().video_table(positions)


def _video_call(device, dtype, width, grid, samples=SAMPLES):
    positions = _positions(grid, device)
    table, angles = _video_table(positions), _video_angles(positions)
    hidden, cotangent = (
        _normal((samples, len(table), width), seed, device, dtype) for seed in (1, 9)
    )
    module = _attention(width, device, dtype)
    return Call(module, (hidden,), (table, table), (angles, angles), cotangent)


def _context_call(device, dtype, width, context_width, grid, length=21):
    """Q from the video with its table, K and V from the audio with its table and a mask."""
    call, times = _video_call(device, dtype, width, grid), torch.arange(length, device=device)
    context = _normal((SAMPLES, length, context_width), 2, device, dtype)
    generator = torch.Generator().manual_seed(3)
    mask = (torch.rand(SAMPLES, length, generator=generator) < 0.6).to(device)
    mask[:, 0] = True  # every sample keeps a key
    return Call(
        _attention(width, device, dtype, context_width),
        (*call.inputs, context),
        (call.ropes[0], KandinskyAVRoPE().audio_table(times)),
        (call.angles[0], _axis_angles(times, HEAD, 0.144)),
        call.cotangent,
        mask,
    )


def _output(call, hooks=None, **changes):
    """The output with other fields of the call, or with changed results of submodules."""
    hooks = [
        call.module.get_submodule(name).register_forward_hook(hook)
        for name, hook in (hooks or {}).items()
    ]
    try:
        with torch.no_grad():
            return replace(call, **changes).run()
    finally:
        for hook in hooks:
            hook.remove()


def _operations(call):
    """One run of the module. For each operation: the value and the gradients, the reference on the
    tensors that it received, and the class of its tier."""
    seen, hooks, sdpa = {}, [], F.scaled_dot_product_attention

    def before(name, args):
        seen[name] = [args[0].view_as(args[0])]  # so that each operation has its own gradient
        return tuple(seen[name])

    def attend(*qkv, **kwargs):
        assert "attention" not in seen
        seen["attention"] = [*qkv, sdpa(*qkv, **kwargs)]
        return seen["attention"][-1]

    for name in (*LINEARS, *NORMS):
        module = call.module.get_submodule(name)
        hooks += [
            module.register_forward_pre_hook(lambda _, args, name=name: before(name, args)),
            module.register_forward_hook(lambda _, args, y, name=name: seen[name].append(y)),
        ]
    with mock.patch.object(F, "scaled_dot_product_attention", attend):
        value = call.run(*(x.detach().requires_grad_() for x in call.inputs))
    for hook in hooks:
        hook.remove()
    weights = call.weights
    tensors = [x for received in seen.values() for x in received]
    flat = iter(torch.autograd.grad(value, [*tensors, *weights.values()], call.cotangent))
    grads = {name: [next(flat) for _ in received] for name, received in seen.items()}
    of_weights = dict(zip(weights, flat, strict=True))
    for group in (seen, grads):  # to [B, T, heads, 64]
        group["attention"] = [x.transpose(1, 2) for x in group["attention"]]

    operations = {}

    def grade(name, oracle, inputs, output, gradients, cotangent, op_class):
        reference = _reference(oracle, [x.detach() for x in inputs], cotangent)
        operations[name] = [output, *gradients], reference, op_class

    for name, ((x, y), (dx, dy)) in ((n, (seen[n], grads[n])) for n in (*LINEARS, *NORMS)):
        own = [key for key in weights if key.startswith(f"{name}.")]
        inputs, gradients = [x, *map(weights.get, own)], [dx, *map(of_weights.get, own)]
        oracle = _oracle_linear if name in LINEARS else _oracle_rms_norm
        grade(name, oracle, inputs, y, gradients, dy, "reduction")
    (*inputs, y), (*gradients, dy) = seen["attention"], grads["attention"]
    for i, name in enumerate(NORMS if call.angles else ()):
        received, gradient = seen[name][1:], grads[name][1:]
        oracle = partial(_oracle_rotation, angles=call.angles[i])
        label = f"rotation after {name}"
        grade(label, oracle, received, inputs[i], gradient, gradients[i], "elementwise")
    oracle = partial(_oracle_attention, mask=call.mask)
    grade("attention", oracle, inputs, y, gradients, dy, "attention")
    return operations


# --- the module ---------------------------------------------------------------------------------


def _wrong_steps(call):
    """The outputs with one step changed. Rows 15 and 17 use them with their own calls."""
    identity = [torch.eye(2, device=x.device).expand_as(x) for x in call.ropes]
    query, key = (call.module.get_submodule(name).weight for name in NORMS)

    def rotate(_, args, y):
        return apply_rotary(y.unflatten(-1, (-1, HEAD)), call.ropes[1]).flatten(-2)

    swapped = (lambda _, args, y: y / query * key), (lambda _, args, y: y / key * query)
    return {
        "Q not rotated": _output(call, ropes=(identity[0], call.ropes[1])),
        "K not rotated": _output(call, ropes=(call.ropes[0], identity[1])),
        "V rotated": _output(call, {"to_value": rotate}),
        "norm weights swapped": _output(call, dict(zip(NORMS, swapped))),
    }


def _wrong_norm_axes(call):
    def norm_over(dims):
        def hook(module, args, y):
            assert args[0].shape[-2:] == (call.module.width // HEAD, HEAD)
            return _oracle_rms_norm(args[0].float(), module.weight.float(), dims).to(y)

        return dict.fromkeys(NORMS, hook)

    axes = {"over the heads": (-2,), "all heads together": (-2, -1), "over the tokens": (1,)}
    return {name: _output(call, norm_over(dims)) for name, dims in axes.items()}


def _judge_call(label, call, wrong):
    """Every result of the module, only printed in BF16, and the wrong outputs."""
    dtype, expected = call.cotangent.dtype, call.reference()
    _judge(label, call.results(), expected, "attention", held=dtype == FP32)
    ratios = {name: _ratio(y, expected[0], dtype, "attention") for name, y in wrong.items()}
    _judge_wrong(label, ratios)


def _check_pinned_bits(call):
    """The BF16 tiers hide a wrong cast. Except for norm weights of 1, only this and the LoRA test's
    bound grade the Q and K gradients of the approved BF16 kernels. So exchanging those must show
    here."""
    names = [*"xy"[: len(call.inputs)], *call.weights]
    actual, pinned = (
        dict(zip(["output", *names], results, strict=True))
        for results in (call.results(), call.pinned_results())
    )

    def differing(results):
        return {name for name, x in results.items() if not _same_bits(x, pinned[name])}

    assert differing(actual) == set()
    pairs = {f"to_query.{x}": f"to_key.{x}" for x in ("weight", "bias")}
    pairs["query_norm.weight"] = "key_norm.weight"
    exchanged = {a: actual[b] for q, k in pairs.items() for a, b in ((q, k), (k, q))}
    assert differing({**actual, **exchanged}) == {*exchanged}


@every_dtype
@every_case
def test_module_meets_the_fp32_tier(device, width, grid, dtype):
    call = _video_call(device, dtype, width, grid)
    _judge_call(f"module, {device} {grid} {dtype}", call, _wrong_steps(call))
    _check_pinned_bits(call)


@every_dtype
@every_case
def test_wrong_positions_fail_at_the_output(device, width, grid, dtype):
    """The tail has position 0. Without ``visual_rope_pos`` the pinned transformer would use the
    next index. The tail and the first frame have equal rows, so exchanging them shows nothing."""
    call, tail = _video_call(device, dtype, width, grid), grid[1] * grid[2]
    table = call.ropes[0]
    not_rotated = table.clone()
    not_rotated[-tail:] = torch.eye(2, device=device)
    tables = {
        "tail at the next index": _video_table(_positions(grid, device, tail=grid[0])),
        "tail at 1": _video_table(_positions(grid, device, tail=1)),
        "tail not rotated": not_rotated,
        "tail rows first": table.roll(tail, 0),
    }
    wrong = {name: _output(call, ropes=(bad, bad)) for name, bad in tables.items()}
    _judge_call(f"positions, {device} {grid} {dtype}", call, wrong)


@every_dtype
@every_case
def test_wrong_norm_axis_fails_at_the_output(device, width, grid, dtype):
    call = _video_call(device, dtype, width, grid)
    _judge_call(f"norm axis, {device} {grid} {dtype}", call, _wrong_norm_axes(call))


@every_dtype
@every_device
def test_context_with_two_tables_and_a_mask(device, dtype):
    """The calls of rows 16 and 17 in one: another width, length and table for K, and a mask."""
    width, context_width, grid = (256, 128, SMALL) if device == "cpu" else (1792, 896, REDUCED)
    call = _context_call(device, dtype, width, context_width, grid)
    for one in (call, replace(call, ropes=None, angles=None)):
        _check_pinned_bits(one)
    masks = {"no mask": None, "mask inverted": ~call.mask, "first mask": call.mask[[0, 0]]}
    wrong = {name: _output(call, mask=mask) for name, mask in masks.items()}
    wrong |= {**_wrong_steps(call), **_wrong_norm_axes(call)}
    _judge_call(f"context, {device} {dtype}", call, wrong)


# --- each operation -----------------------------------------------------------------------------


def _judge_operations(label, call, held=True, gradients=False):
    """Every operation in its tier, or only printed if not ``held``. In BF16 the approved attention
    kernels can miss it for the Q, K and V gradients with correct code, so those are held only with
    ``gradients``. Their output, and the output and gradients of the math kernel on the same call,
    are held in every BF16 case. An old PyTorch can miss the tier for the norms and the math kernel.
    """
    with sdpa_kernel(SDPBackend.MATH):  # first, so that only one set of references is kept
        math_attention = _operations(call)["attention"]
    operations, bf16 = _operations(call), call.cotangent.dtype == BF16
    operations["math attention"] = math_attention
    holds = dict.fromkeys(operations, held)
    if bf16:
        actual, expected, op_class = operations["attention"]
        operations["attention output"] = actual[:1], expected[:1], op_class
        holds |= {"attention": gradients, "attention output": True, "math attention": True}
        holds |= dict.fromkeys(OLD_TORCH * (*NORMS, "math attention"), False)
    for name, (actual, expected, op_class) in operations.items():
        assert {x.dtype for x in actual} == {call.cotangent.dtype}
        _judge(f"{label}, {name}", actual, expected, op_class, holds[name])


@every_dtype
@every_device
@pytest.mark.parametrize(
    "case", ["independent", "unit-norms", "large-norms", "shift", "one-vector"]
)
def test_each_operation_meets_its_tier(device, dtype, case):
    """At the released width. ``unit-norms`` has norm weights of 1; there the approved BF16 kernels
    are held to the tier for the Q, K and V gradients too, as in row 11 of RFC #1208.
    ``large-norms`` has an RMS of 2.1; the largest released is 2.38. ``shift`` adds an AdaLN shift
    of released size, for which the other BF16 operations are printed. In ``one-vector`` the tokens
    share a large vector, as released video states can do, and their gradients cancel. Some true
    values are then near zero, so FP32 can miss too, also with the math kernel."""
    call, shared = _video_call(device, dtype, 1792, REDUCED), _normal((2, 1, 1792), 4, device, FP32)
    noise, cotangent = _normal(call.inputs[0].shape, 1, device, FP32), call.cotangent.float()
    if case == "unit-norms":
        for name in NORMS:
            call.module.get_submodule(name).weight.data.fill_(1.0)
    elif case == "large-norms":
        for name in NORMS:
            weight = call.module.get_submodule(name).weight.data
            weight *= 2.1 / weight.float().square().mean().sqrt()
    elif case == "shift":
        call = replace(call, inputs=((noise + 0.3 * shared).to(dtype),))
    elif case == "one-vector":
        cotangent = (cotangent - cotangent.mean(1, keepdim=True)).to(dtype)
        call = replace(call, inputs=((0.05 * noise + shared).to(dtype),), cotangent=cotangent)
    held = case != "one-vector" and (case != "shift" or dtype == FP32)
    _judge_operations(f"{case}, {device} {dtype}", call, held, gradients=case == "unit-norms")
    _check_pinned_bits(call)


@every_dtype
@every_device
def test_norm_eps_on_low_energy_inputs(device, dtype):
    """At an RMS of 3e-4, ``eps`` decides the result. PyTorch 2.4 uses 2^-7 for BF16 by default."""
    module = _attention(256, device, dtype)
    x, cotangent = (_normal((SAMPLES, 9, 4, HEAD), seed, device, dtype) for seed in (5, 6))
    x = x * 3e-4
    assert QK_NORM_EPS == 2.0**-23
    for name in NORMS:
        norm = module.get_submodule(name)
        expected = _reference(_oracle_rms_norm, [x, norm.weight], cotangent)
        _judge(f"eps, {device} {dtype} {name}", _run(norm, [x], cotangent, [norm.weight]), expected)
        wrong = {}
        for eps in (0.0, 2.0**-7, 1e-5, 1e-6):
            norm.eps = eps
            for i, y in enumerate(_run(norm, [x], cotangent, [norm.weight])):
                judgment = "gradient_accuracy" if i else "forward_accuracy"
                wrong[f"{eps:.2g} {i}"] = _ratio(y, expected[i], dtype, judgment=judgment)
        _judge_wrong(f"eps, {device} {dtype} {name}", wrong)


# --- the sublayer -------------------------------------------------------------------------------


def _judge_sublayer(label, call):
    """The sublayer around the module and the table of a self-attention call, and wrong variants.
    The state has an RMS of 2, because the norm hardly changes one of 1."""
    (hidden,), dtype = call.inputs, call.cotangent.dtype
    x = _normal(hidden.shape, 1, hidden.device, dtype, 2.0)
    values = [
        _normal((len(x), x.shape[2]), seed, x.device, dtype, rms)
        for seed, rms in ((6, 0.3), (7, 0.3), (8, 1))
    ]

    def sublayer(x, *values):
        return self_attention_residual(x, ModulationParams(*values), call.module, call.ropes[0])

    def oracle(x, shift, scale, gate, *weights):
        return _oracle_residual(x, call.oracle(_oracle_norm(x, shift, scale), *weights), gate)

    def pinned(x, shift, scale, gate, *weights):
        normed = F.layer_norm(x.float(), x.shape[-1:], eps=1e-5)
        hidden = normed * (scale[:, None].float() + 1.0) + shift[:, None].float()
        out = call.pinned(hidden.to(dtype), *weights)
        return (x.float() + gate[:, None].float() * out.float()).to(dtype)

    actual = _run(sublayer, [x, *values], call.cotangent, call.weights.values())
    inputs = [x, *values, *call.weights.values()]
    expected = _reference(oracle, inputs, call.cotangent)
    _judge(label, actual, expected, "attention", held=dtype == FP32)
    # The norm, the modulation and the gated residual run in FP32, with one rounding each.
    assert all(map(_same_bits, actual, _run(pinned, inputs, call.cotangent)))

    shift, scale, gate = values
    with torch.no_grad():
        modulated = modulated_norm(x, ModulationParams(*values))
        wrong = {
            "no gate": sublayer(x, shift, scale, torch.ones_like(gate)),
            "shift and gate swapped": sublayer(x, gate, scale, shift),
            "shift and scale swapped": sublayer(x, scale, shift, gate),
            "no modulation": sublayer(x, shift * 0, scale * 0, gate),
            "residual from the modulated state": actual[0] - x + modulated,
            "values of the first sample": sublayer(x, *(v[[0, 0]] for v in values)),
        }
    ratios = {name: _ratio(y, expected[0], dtype, "attention") for name, y in wrong.items()}
    _judge_wrong(label, ratios)


@every_dtype
@every_case
def test_sublayer_meets_the_fp32_tier(device, width, grid, dtype):
    call = _video_call(device, dtype, width, grid)
    _judge_sublayer(f"sublayer, {device} {grid} {dtype}", call)


# --- the pinned code ----------------------------------------------------------------------------


def _pinned_module():
    if OLD_TORCH:
        pytest.skip("the pinned RMSNorm has another default eps for BF16 before PyTorch 2.8")
    return pytest.importorskip(
        "diffusers.models.transformers.transformer_kandinsky6",
        reason="needs Diffusers with Kandinsky 6, at commit ef7ba9b2",
    )


@every_dtype
@every_case
@pytest.mark.parametrize("samples", [1, 2])
def test_live_reference_matches_bits(device, width, grid, dtype, samples):
    """The real paired block, video path only. Hooks take the output of its self-attention and the
    state after the residual; the gradients start at that state."""
    time, reference = 32, _pinned_module()
    with torch.device("meta"):
        block = reference.Kandinsky6FusedTransformerDecoderBlock(
            *(width, time, 128, HEAD, 128, time, 128, HEAD),
            ca_rope=True,
            cross_gates=True,
            fix_modulation=True,
        )
        modulation = KandinskyDecoderBlockModulation(width, time)
    video, call = block.video_dec_block, _video_call(device, dtype, width, grid, samples)
    weights = {f"self_attention.{name}": x for name, x in call.weights.items()}
    for seed, (name, x) in enumerate(video.state_dict().items(), 200):
        noise = _normal(x.shape, seed, device, dtype, x.shape[-1] ** -0.5)
        weights.setdefault(name, torch.nn.Parameter(noise))
    video.load_state_dict(weights, assign=True)  # both sides share the parameters
    own = {n: x for n, x in weights.items() if n.startswith("visual_modulation.")}
    modulation.load_state_dict(own, assign=True)
    outputs, states = [], []
    for module in (video.self_attention, call.module):
        module.register_forward_hook(lambda _, args, y: outputs.append(y))
    video.cross_attention_norm.register_forward_pre_hook(lambda _, args: states.append(args[0]))
    text, table = _normal((samples, 3, width), 41, device, dtype), call.ropes[0]

    def pinned(x, t):
        block(x, None, text, None, (t, None), table, None)
        return states.pop()

    def native(x, t):
        params = ModulationParams(*modulation.visual_modulation(t).chunk(9, -1)[:3])
        return self_attention_residual(x, params, call.module, table).float()

    t = _normal((samples, time), 42, device, dtype)
    leaves = {n: weights[n] for n in weights if n.startswith(("self_attention.", *own))}
    for layout in (lambda x: x, lambda x: x.mT.contiguous().mT):
        inputs = [layout(call.inputs[0]), t]
        results = [
            _run(run, inputs, call.cotangent.float(), leaves.values()) for run in (pinned, native)
        ]
        pairs = zip(*([outputs.pop(0), *result] for result in results), strict=True)
        same = [_same_bits(*pair) for pair in pairs]
        names = ["output", "state", "x", "t", *leaves]
        assert len(same) == 16 and all(same), dict(zip(names, same))


def test_live_reference_table():
    """The table that block 0 of the pinned transformer receives for the positions with the tail."""
    sizes = {"in_text_dim": 8, "in_text_dim2": 8, "time_dim": 16, "model_dim": 128, "ff_dim": 16}
    counts = {"num_text_blocks": 1, "num_visual_blocks": 1, "axes_dims": (16, 24, 24)}
    model = _pinned_module().Kandinsky6Transformer3DModel(**sizes, **counts)
    tables, (frames, rows, columns) = [], SMALL
    model.visual_transformer_blocks[0].register_forward_pre_hook(lambda _, x: tables.append(x[5]))
    latent = torch.ones(1, frames + 1, 2 * rows, 2 * columns, 33)
    text, time = (torch.ones(1, 2, 8), torch.ones(1, 8)), torch.ones(1)
    for positions in (_positions(SMALL, "cpu"), None):
        with torch.no_grad():
            model(latent, *text, time, visual_rope_pos=positions)
    expected = [_video_table(_positions(SMALL, "cpu", tail)) for tail in (0, frames)]
    assert all(map(_same_bits, tables, expected)) and not _same_bits(*tables)


# --- names and kernels --------------------------------------------------------------------------


def test_names_match_the_manifest():
    """All 196 attention layers of the checkpoint. The norm weights are FP32 in the file."""
    layers = {}
    for file in load_lite_manifest().component("transformer").files.values():
        for name, value in (file.tensors or {}).items():
            prefix, found, suffix = name.partition(".attn." if ".attn." in name else "_attention.")
            if found:
                layers.setdefault(prefix + found, {})[suffix] = value
    assert len(layers) == 6 * 32 + 4
    for pinned in layers.values():
        width, context_width = (pinned[f"{name}.weight"][1][1] for name in LINEARS[:2])
        with torch.device("meta"):
            module = KandinskyAttention(width, HEAD, context_width=context_width)
        assert (module.width, module.context_width, module.head_dim) == (width, context_width, HEAD)
        state = module.state_dict().items()
        kinds = {n: ("F32" if "norm" in n else "BF16", tuple(x.shape)) for n, x in state}
        assert pinned == kinds


@every_dtype
def test_lora_wraps_the_projections(dtype):
    """Each factor of the four projections gets a gradient, and nothing else does."""
    call, block = _video_call("cpu", dtype, 256, SMALL), torch.nn.Module()
    block.self_attention, before = call.module, _output(call)
    targets = [f"self_attention.{name}" for name in LINEARS]
    assert all(map(LORA_TARGETS.fullmatch, targets))
    with pytest.raises(AttributeError):
        add_lora(block, ["self_attention.to_q"])
    add_lora(block, targets, rank=4, alpha=4)
    assert _same_bits(_output(call), before)  # B starts at zero
    for name in LINEARS:
        torch.nn.init.normal_(block.self_attention.get_submodule(name).lora_b.weight)
    assert not _same_bits(_output(call), before)
    call.run().backward(call.cotangent)
    trained = {name for name, x in block.named_parameters() if x.grad is not None and x.grad.any()}
    assert trained == {f"{name}.lora_{x}.weight" for name in targets for x in "ab"}
    for name in ("base", "lora_a"):  # a part that was not loaded
        call.module.to_key.get_submodule(name).to("meta")
        with pytest.raises(AttentionInputError, match=f"to_key.{name}.weight"):
            call.run()
        call.module.to_key.get_submodule(name).to_empty(device="cpu")
    for name in ("lora_a", "lora_b"):  # factors that were cast with the model
        for other in (BF16, torch.float16, FP64):
            call.module.to_value.get_submodule(name).to(other)
            with pytest.raises(AttentionInputError, match=f"to_value.{name}.weight"):
                call.run()
        call.module.to_value.get_submodule(name).to(FP32)
    call.run()


def _lora_call(call, rank=32, alpha=48):
    """The call with LoRA factors on its four projections, the factors, and the FP64 gradients of
    the factors and the inputs."""
    plain, block = replace(call, module=deepcopy(call.module)), torch.nn.Module()
    block.self_attention, device = call.module, call.cotangent.device
    add_lora(block, [f"self_attention.{name}" for name in LINEARS], rank, alpha)
    factors = {n: x for n, x in call.weights.items() if ".lora_" in n}
    for seed, (name, x) in enumerate(factors.items(), 300):
        rms = 0.01 if "lora_b" in name else x.shape[1] ** -0.5
        x.data = _normal(x.shape, seed, device, FP32, rms)

    def oracle(*tensors):
        inputs, wide = tensors[: len(call.inputs)], dict(zip(factors, tensors[len(call.inputs) :]))
        weights = {name: x.detach().to(FP64) for name, x in plain.weights.items()}
        for name in LINEARS:
            a, b = (wide[f"{name}.lora_{x}.weight"] for x in "ab")
            weights[f"{name}.weight"] = weights[f"{name}.weight"] + b @ a * (alpha / rank)
        return plain.oracle(*inputs, *weights.values())

    wide = [x.detach().to(FP64) for x in (*call.inputs, *factors.values())]
    names = [*("x", "y")[: len(call.inputs)], *factors]
    return factors, dict(zip(names, _run(oracle, wide, call.cotangent.to(FP64))[1:], strict=True))


def _regression_ratio(actual, expected, dtype):
    """The relative L2 error, divided by the largest that a gradient inside its tier can have. This
    is a regression bound for the approved BF16 kernels, which can miss the tier; it is no tier."""
    tier = resolve_tolerance(
        CONTRACT, judgment="gradient_accuracy", op_class="attention", dtype=dtype
    )
    error = (actual.double() - expected).norm() / expected.norm()
    return (error / (tier.atol + tier.rtol)).item()


@every_dtype
@every_case
@pytest.mark.parametrize("case", ["video", "shift", "context", "masked"])
def test_lora_gradients_follow_fp64(device, width, grid, dtype, case):
    """The gradients that train the factors and that go on to the block before. In FP32 all meet
    their tier. In BF16 those of the V and output factors do with the math kernel, and all have a
    regression bound. Neither holds for tokens that share a large vector (``one-vector``)."""
    call = _video_call(device, dtype, width, grid)
    if case == "shift":
        noise, shared = (
            _normal((SAMPLES, n, width), seed, device, FP32)
            for n, seed in ((call.inputs[0].shape[1], 1), (1, 4))
        )
        call = replace(call, inputs=((noise + 0.3 * shared).to(dtype),))
    elif case in ("context", "masked"):
        # As many keys as queries, so that the tables can be swapped.
        call = _context_call(device, dtype, width, width // 2, grid, call.inputs[0].shape[1])
        call = call if case == "masked" else replace(call, mask=None)
    factors, expected = _lora_call(call)
    label = f"LoRA {case}, {device} {grid} {dtype}"

    def ratios(measure, call=call):
        results = _run(call.run, call.inputs, call.cotangent, factors.values())[1:]
        return {
            name: measure(x, y, dtype)
            for (name, y), x in zip(expected.items(), results, strict=True)
        }

    def show(kind, found):
        print(f"\n{label}, {kind}:", *(f"{n} {x:.3g}" for n, x in found.items()), end="")

    def check(kind, found):
        show(kind, found)
        assert all(ratio <= 1 for ratio in found.values()), (label, kind, found)

    tier = partial(_ratio, op_class="attention", judgment="gradient_accuracy")
    with sdpa_kernel(SDPBackend.MATH):
        found = ratios(tier)
    if dtype == BF16:
        found = {n: x for n, x in found.items() if n.startswith(("to_value.", "out_layer."))}
    (show if OLD_TORCH and dtype == BF16 else check)("tier, math kernel", found)
    if dtype == FP32:
        check("tier", ratios(tier))
    check("regression bound", ratios(_regression_ratio))

    def lose_head(_, args):
        return (args[0] * (torch.arange(width, device=device) >= HEAD),)

    wrong = {"no rotation": ratios(_regression_ratio, replace(call, ropes=None))}
    if len(call.inputs) == 2:
        wrong["tables swapped"] = ratios(_regression_ratio, replace(call, ropes=call.ropes[::-1]))
    hook = call.module.out_layer.register_forward_pre_hook(lose_head)
    wrong["one head lost"] = ratios(_regression_ratio)
    hook.remove()
    for name in LINEARS:
        call.module.get_submodule(name).scale *= 1.1
    scaled = ratios(_regression_ratio)
    wrong["factor scale"] = {name: scaled[name] for name in factors}
    for kind, found in wrong.items():
        show(f"wrong, {kind}", found)
        assert all(ratio > 1 for ratio in found.values()), (label, kind, found)


def _repeated(call):
    """The names of the kernels in two runs with equal bits, and the output."""
    names, results = [], []
    for _ in range(2):
        with record_attention_kernels() as recorded:
            results.append(call.results())
        names.append(recorded)
    assert all(map(_same_bits, *results))
    return names, results[0][0]


def test_recorder():
    """The list is filled at the end, and is empty without a call."""
    call = _video_call("cpu", FP32, 256, SMALL)
    with record_attention_kernels() as names:
        call.results()
        assert names == []
    assert [name.endswith("_backward") for name in names] == [False, True]
    with record_attention_kernels() as names:
        pass
    assert names == []
    with torch.profiler.profile(), pytest.raises(RuntimeError, match="cannot start"):
        with record_attention_kernels():
            pass


@pytest.mark.parametrize(
    "other", ["waits", "becomes active", "ends", "starts", "ends, starts", "pauses"]
)
def test_recorder_raises_if_names_are_lost(other):
    """Another profiler acts between two calls. PyTorch itself does not report every loss."""
    call = _video_call("cpu", FP32, 256, SMALL)
    profiler = partial(torch.profiler.profile, activities=[torch.profiler.ProfilerActivity.CPU])
    outer = profiler(schedule=torch.profiler.schedule(wait=1, warmup=1, active=1))
    with profiler() as finished:
        pass
    if other == "pauses" and not hasattr(finished, "toggle_collection_dynamic"):
        pytest.skip("this PyTorch cannot pause a profiler")

    def record():
        with record_attention_kernels() as names:
            _output(call)
            if other == "becomes active":
                outer.step(), outer.step()
            if "ends" in other:
                with profiler():
                    pass
            if other == "pauses":
                finished.toggle_collection_dynamic(False, finished.activities)
            if "starts" in other:
                profiler().start()
            _output(call)
        return names

    outer.start()
    if other == "waits":
        assert len(record()) == 2
    else:
        # Some versions, such as 2.4 and 2.10, raise their own error in one case.
        with pytest.raises(RuntimeError, match="lost" if other != "ends" else "lost|Kineto"):
            record()
    with suppress(RuntimeError):  # 2.4 can raise, and 2.13 can crash later if this is left out
        outer.stop()


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=needs_cuda)])
def test_cuda_run_records_its_kernel(device):
    """At the released size. The record of a GPU with a profile is validated."""
    profiles = {profile.qualified_sku: profile for profile in QUALIFIED_CUDA_PROFILES.profiles}
    profile = profiles.get(torch.cuda.get_device_name(0))
    if profile:
        runtime = collect_cuda_runtime(profile=profile)
        validate_strict_cuda_runtime(runtime, profile)
        print("\n", runtime.to_dict(), end="")
    call = _video_call(device, BF16, 1792, RELEASED, samples=1)
    assert call.inputs[0].shape[1] == 51_840
    torch.cuda.reset_peak_memory_stats()
    names, output = _repeated(call)
    print(f"\n{names}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", end="")
    assert names == [["flash", "flash_backward"]] * 2
    for mode in (torch.no_grad, torch.inference_mode):
        with mode(), record_attention_kernels() as recorded:
            assert _same_bits(call.run(), output)
        assert recorded == ["flash"]
    names, _ = _repeated(_context_call(device, BF16, 1792, 896, REDUCED))  # with a mask
    assert names == [["mem_efficient", "mem_efficient_backward"]] * 2
    approved = (profile or LITE_STRICT_CUDA_PROFILE).attention_kernels
    assert {name.removesuffix("_backward") for name in names[0]} <= set(approved)
    small = _video_call(device, BF16, 1792, REDUCED)
    torch.use_deterministic_algorithms(False)  # else cuDNN refuses; the environment restores it
    kernels = {"MATH": ["math"], "CUDNN_ATTENTION": ["cudnn", "cudnn_backward"]}
    for backend, expected in kernels.items():
        with sdpa_kernel(getattr(SDPBackend, backend)), record_attention_kernels() as recorded:
            small.results()
        assert recorded == expected and expected[0] not in approved


# --- wrong inputs -------------------------------------------------------------------------------


def test_inputs_are_checked():
    """Each wrong input is rejected before a projection runs."""
    call, ran = _context_call("cpu", BF16, 256, 128, SMALL), []
    module, (hidden, context) = call.module, call.inputs
    (video, audio), mask = call.ropes, call.mask
    module.to_query.register_forward_pre_hook(lambda *_: ran.append(1))
    good = {"context": context, "query_rope": video, "key_rope": audio, "mask": mask}

    def rejected(name, hidden=hidden, module=module, **changes):
        for call in (module, module.check_inputs):
            with pytest.raises(AttentionInputError, match=name):
                call(hidden, **{**good, **changes})
        assert not ran

    def wrong(x):
        """Other dimensions, sizes, dtypes and devices, and no tensor. Some would broadcast."""
        others = [x[0], x[None], x[:1], x[:, :1], x[..., :1], x[:0], x[:, :0], torch.cat([x, x], 1)]
        others = [y for y in others if y.shape != x.shape]
        return [*others, x.int(), x.half(), x.double(), x.to("meta"), "x", None]

    for x in [*wrong(hidden), hidden.float()]:
        rejected("hidden|context|rope", x)  # some are a hidden state for another context or table
    alone = {"module": _attention(256, "cpu", BF16), **dict.fromkeys(good)}
    for x in (hidden[:, :0], hidden[:0]):  # nothing else would reject these
        rejected("non-empty", x, **alone)
    for x in [*wrong(context), hidden, context.float()]:
        rejected("context|key_rope", context=x)  # one token is a context without its table
    for name, table, other in (("query_rope", video, audio), ("key_rope", audio, video)):
        # The first 60 of 80 rows are a video table without its tail.
        others = [table[:-20], table.unflatten(0, (-1, 1)), table.to(BF16), other]
        for x in [*wrong(table), *others]:
            rejected("rope", **{name: x})
    for x in [*wrong(mask)[:-1], mask.to(BF16), mask.float(), mask[:, None, None], mask[:, :-1]]:
        rejected("mask", mask=x)
    one_key = torch.zeros_like(mask)
    one_key[0, 0] = one_key[1, -1] = True
    for empty in ([0], [1], [0, 1]):
        for some in (mask, one_key):
            rows = torch.tensor([[row not in empty] for row in range(SAMPLES)])
            rejected("mask", mask=some & rows)
    on_meta = [x.to("meta") for x in (hidden, context, mask)]
    _attention(256, "meta", BF16, 128).check_inputs(*on_meta[:2], mask=on_meta[2])
    for name, weight in module.state_dict().items():
        # A tensor that was not loaded, and the FP32 norm weights of the file without the cast.
        for bad in (weight.to("meta"), weight.float()):
            broken = _attention(256, "cpu", BF16, 128)
            broken.load_state_dict({**broken.state_dict(), name: bad}, assign=True)
            broken.to_query.register_forward_pre_hook(lambda *_: ran.append(1))
            rejected(name, module=broken)
    module.check_inputs(hidden, **good)
    assert not ran
    assert module(hidden, **good).shape == hidden.shape and ran == [1]
    kept = module.to_value(context)[[0, 1], [0, -1]][:, None].expand_as(hidden)
    output = module(hidden, **{**good, "mask": one_key})
    assert _ratio(output, module.out_layer(kept), BF16, "attention") <= 1
    sizes = [(100, 64), (126, 63), (0, 64), (True, 1), (256, 0), (256, -64), (256.0, 64), (None, 2)]
    for size in sizes:
        with pytest.raises(AttentionInputError):
            KandinskyAttention(*size)
    for size in (0, -1, True, 128.0):
        with pytest.raises(AttentionInputError, match="context_width"):
            KandinskyAttention(256, 64, context_width=size)


def test_sublayer_inputs_are_checked():
    """A wrong gate or table is rejected before the attention runs. Row 18 tests other values."""
    call, ran = _video_call("cpu", BF16, 256, SMALL), []
    call.module.to_query.register_forward_pre_hook(lambda *_: ran.append(1))
    x, table, value = call.inputs[0], call.ropes[0], torch.ones(SAMPLES, 256, dtype=BF16)
    params = ModulationParams(value, value, value)
    with pytest.raises(TimeModulationError, match="gate"):
        self_attention_residual(x, params._replace(gate=value[:1]), call.module, table)
    for bad in (table[:1], table[:-20], table.to(BF16), None):  # without a table, nothing rotates
        with pytest.raises(AttentionInputError, match="rope|table"):
            self_attention_residual(x, params, call.module, bad)
    assert not ran
