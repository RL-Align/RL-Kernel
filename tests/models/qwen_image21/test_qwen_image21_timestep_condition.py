# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the timestep condition of Qwen-Image 2.1 (RFC #1475 row 05)."""

from __future__ import annotations

import hashlib
import inspect
import math

import pytest
import torch

import rl_engine.models.qwen_image21.timestep_condition as module
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.qwen_image21.timestep_condition import model_timestep, timestep_condition
from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]
_WIDTH = 4096

# Scheduler of Diffusers 423ab905 with the published scheduler config: 10 steps, 1,024 image
# tokens (512 x 512). Next to each FP32 timestep: 1,000 times the BF16 value that the model gets.
_SCHEDULE = [
    (1000.0, 1000.0),
    (928.9696044921875, 929.6875),
    (851.4848022460938, 851.5625),
    (766.6238403320312, 769.53125),
    (673.2808837890625, 671.875),
    (570.1172485351562, 570.3125),
    (455.49725341796875, 455.078125),
    (327.400146484375, 328.125),
    (183.3004913330078, 182.6171875),
    (19.999980926513672, 20.01953125),
]
# The same after a division in FP32 before the first rounding, at the two steps where it matters.
_DIVIDED_FIRST = {3: 765.625, 8: 183.59375}

_LIVE_CLASS_SHA256 = "a500e2f484efd4c46ab7b6fc2920c721a6d86679f3787ef7b5e455bd5de9eec0"


def _fp32(values, device="cpu"):
    return torch.tensor(values, dtype=torch.float32, device=device)


def _bf16_values(last, device="cpu"):
    """Every BF16 value from 0 to ``last``."""
    end = int(torch.tensor(last, dtype=torch.bfloat16).view(torch.int16))
    return torch.arange(end + 1, dtype=torch.int16).view(torch.bfloat16).to(device)


def _round_bf16(x):
    """FP64 values rounded once to 8 significant bits, ties to even. Stays in FP64."""
    exponent = torch.frexp(x)[1].clamp(min=-125)
    quantum = torch.ldexp(torch.ones_like(x), exponent - 8)
    return torch.round(x / quantum) * quantum


def _features_fp64(factored):
    """BF16 features from the definition, for FP64 values that contain the factor 1,000."""
    frequencies = torch.tensor([10000.0 ** (-k / 128) for k in range(128)], dtype=torch.float64)
    angles = factored[:, None] * frequencies.to(factored.device)
    return _round_bf16(torch.cat([angles.cos(), angles.sin()], dim=-1))


def _mlp_fp64(features, weight_in, weight_out):
    first = _round_bf16(features @ weight_in.double().T)
    hidden = _round_bf16(first * torch.sigmoid(first))
    return _round_bf16(hidden @ weight_out.double().T)


def _ratio(actual, expected, op_class):
    """Largest error over its BF16 forward limit, with the reference scaled to RMS 1."""
    limit = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class=op_class, dtype=torch.bfloat16
    )
    actual, expected = actual.detach().double(), expected.double()
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    scale = 1.0 / expected.pow(2).mean().sqrt()
    error = (actual - expected).abs() * scale
    return (error / (limit.atol + limit.rtol * (expected * scale).abs())).max().item()


def _same_bits(actual, expected):
    integer = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    return torch.equal(
        actual.detach().contiguous().view(integer), expected.detach().contiguous().view(integer)
    )


def _weights(seed=0, width=_WIDTH):
    generator = torch.Generator("cuda").manual_seed(seed)

    def draw(rows, columns, gain):
        values = torch.randn(rows, columns, device="cuda", generator=generator)
        return (values * math.sqrt(gain / columns)).bfloat16()

    return draw(width, 256, 2.0), draw(width, width, 2.6)


@pytest.fixture
def seen(monkeypatch):
    """What the code hands to the two shared operators, and what the features are."""
    record = {}

    def features(values, **kwargs):
        record.update(values=values, **kwargs)
        record["fp32"] = module_features(values, **kwargs)
        return record["fp32"]

    def mlp(bf16, *weights):
        record["bf16"] = bf16
        return module_mlp(bf16, *weights)

    module_features, module_mlp = module.timestep_features, module.bf16_timestep_mlp
    monkeypatch.setattr(module, "timestep_features", features)
    monkeypatch.setattr(module, "bf16_timestep_mlp", mlp)
    return record


@pytest.mark.parametrize("device", _DEVICES)
def test_model_timestep_all_values(device):
    every = _bf16_values(1000.0, device)
    assert every.numel() == 17531 and every[-1] == 1000
    generator = torch.Generator().manual_seed(1)
    drawn = (torch.rand(50000, generator=generator) * 1000).to(device)
    for timesteps in (every.float(), drawn, _fp32([t for t, _ in _SCHEDULE], device)):
        actual = model_timestep(timesteps)
        assert actual.dtype == torch.bfloat16 and actual.device == timesteps.device
        expected = _round_bf16(_round_bf16(timesteps.double()) / 1000)
        assert torch.equal(actual.double(), expected)

        divided_first = _round_bf16(timesteps.double() / 1000)
        # On BF16 timesteps the two orders are the same thing.
        assert torch.equal(actual.double(), divided_first) == (timesteps.numel() == every.numel())


@pytest.mark.parametrize("device", _DEVICES)
def test_schedule(device):
    timesteps = _fp32([t for t, _ in _SCHEDULE], device)
    assert (1000 * model_timestep(timesteps).double()).tolist() == [x for _, x in _SCHEDULE]

    divided_first = (1000 * (timesteps / 1000).bfloat16().double()).tolist()
    assert divided_first == [_DIVIDED_FIRST.get(i, x) for i, (_, x) in enumerate(_SCHEDULE)]


@_needs_cuda
def test_factor_is_exact(seen):
    q = _bf16_values(1.0, "cuda")
    assert q.numel() == 16257
    timestep_condition(q, *_weights(width=8), zero_row=False)
    assert seen["values"].dtype == torch.float32
    assert torch.equal(seen["values"].double(), 1000 * q.double())
    # The frequencies of the pinned model come from the CPU.
    assert torch.device(seen["table_device"]).type == "cpu"

    # One more rounding, as FLUX.3 has it, gives another value at the step of 766.624.
    at = (q == 0.76953125).nonzero().item()
    assert seen["values"][at].item() == 769.53125
    assert (1000 * q.float()).bfloat16()[at].item() == 768.0


@_needs_cuda
def test_output_against_fp64(seen):
    weights = _weights(seed=1)
    q = model_timestep(_fp32([t for t, _ in _SCHEDULE], "cuda"))
    output = timestep_condition(q, *weights)
    assert output.dtype == torch.bfloat16 and output.shape == (len(_SCHEDULE) + 1, _WIDTH)

    factored = torch.tensor([x for _, x in _SCHEDULE] + [0.0], dtype=torch.float64, device="cuda")
    features = _features_fp64(factored)
    expected = _mlp_fp64(features, *weights)
    ratios = _ratio(seen["bf16"], features, "elementwise"), _ratio(output, expected, "reduction")
    print("features / output, largest error over the limit: %.4f / %.4f" % ratios)
    assert ratios[0] < 1
    assert ratios[1] < 1
    for factor in (0.0, 0.5, 0.9, 1.1):
        assert _ratio(output * factor, expected, "reduction") > 1


@_needs_cuda
@pytest.mark.parametrize("step", sorted(_DIVIDED_FIRST))
def test_wrong_timestep_paths_fail(seen, step):
    weights = _weights(seed=2)
    timestep = _fp32([_SCHEDULE[step][0]], "cuda")
    features = _features_fp64(torch.tensor([_SCHEDULE[step][1]], dtype=torch.float64).cuda())
    expected = _mlp_fp64(features, *weights)

    def ratios(output):
        return _ratio(seen["bf16"], features, "elementwise"), _ratio(output, expected, "reduction")

    right = ratios(timestep_condition(model_timestep(timestep), *weights, zero_row=False))
    assert right[0] < 1 and right[1] < 1
    # The order of the trainer: divided in FP32, then rounded once.
    divided_first = ratios(
        timestep_condition((timestep / 1000).bfloat16(), *weights, zero_row=False)
    )
    unrounded = ratios(_condition_from_factored(timestep, weights))
    first_rounding_only = ratios(_condition_from_factored(timestep.bfloat16().float(), weights))
    print("step", step, "right", right, "divided first", divided_first)
    print("no rounding", unrounded, "only the first rounding", first_rounding_only)
    for wrong in (divided_first, unrounded, first_rounding_only):
        assert wrong[0] > 1
        assert wrong[1] > 1


def _condition_from_factored(factored, weights):
    features = module.timestep_features(factored, table_device="cpu")
    return module.bf16_timestep_mlp(features.bfloat16(), *weights)


@_needs_cuda
def test_zero_row(seen):
    weights = _weights(seed=3)
    q = model_timestep(_fp32([766.6238403320312, 183.3004913330078], "cuda"))
    joint = timestep_condition(q, *weights)
    zero_features = seen["bf16"][-1]
    assert zero_features.tolist() == [1.0] * 128 + [0.0] * 128
    assert joint.shape == (3, _WIDTH)

    alone = timestep_condition(q.new_zeros(1), *weights, zero_row=False)
    assert _same_bits(joint[-1:], alone)
    assert _same_bits(joint[:-1], timestep_condition(q, *weights, zero_row=False))
    other = timestep_condition(q.new_tensor([0.02001953125]), *weights)
    assert _same_bits(other[-1:], alone)
    # A zero row in front, or made from a real timestep, is outside the tier.
    for wrong in (joint[:1], joint[1:2], other[:1]):
        assert _ratio(wrong, alone, "reduction") > 1


@_needs_cuda
def test_sample_alone_has_the_bits_of_the_batch():
    weights = _weights(seed=4)
    q = model_timestep(_fp32([t for t, _ in _SCHEDULE], "cuda"))
    batch = timestep_condition(q, *weights)
    assert len({tuple(row) for row in batch.tolist()}) == len(_SCHEDULE) + 1
    for size in (1, 2, 5):
        for start in range(0, len(_SCHEDULE), size):
            part = timestep_condition(q[start : start + size], *weights)
            assert _same_bits(part[:-1], batch[start : start + size])
            assert _same_bits(part[-1:], batch[-1:])


@_needs_cuda
def test_gradients_reach_both_weights_from_every_row(seen):
    q = model_timestep(_fp32([766.6238403320312, 183.3004913330078], "cuda"))
    generator = torch.Generator("cuda").manual_seed(6)
    grad_out = torch.randn(3, _WIDTH, device="cuda", generator=generator).bfloat16()
    for row in (None, 0, 1, 2):
        grad = grad_out.clone()
        if row is not None:
            grad[torch.arange(3) != row] = 0
        weights = [w.requires_grad_() for w in _weights(seed=5)]
        timestep_condition(q, *weights).backward(grad)
        # The operator grades its own gradients against FP64; here they must arrive unchanged.
        direct = [w.requires_grad_() for w in _weights(seed=5)]
        bf16_timestep_mlp(seen["bf16"].detach(), *direct).backward(grad)
        for actual, expected in zip(weights, direct):
            assert actual.grad.count_nonzero() > 0
            assert _same_bits(actual.grad, expected.grad)


@_needs_cuda
def test_autocast_and_default_dtype_do_not_change_the_bits():
    weights = _weights(seed=7)
    timesteps = _fp32([766.6238403320312, 20.0], "cuda")
    expected = timestep_condition(model_timestep(timesteps), *weights)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert _same_bits(timestep_condition(model_timestep(timesteps), *weights), expected)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        assert _same_bits(timestep_condition(model_timestep(timesteps), *weights), expected)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("device", _DEVICES)
def test_compiled_timestep_has_the_eager_bits(device):
    """The default ``torch.compile`` drops the BF16 rounding before the division."""
    timesteps = _fp32([t for t, _ in _SCHEDULE], device)
    for call in (model_timestep, lambda t: model_timestep(t)):
        try:
            compiled = torch.compile(call)(timesteps)
        except torch._dynamo.exc.BackendCompilerFailed:  # no C++ compiler or setuptools
            pytest.skip("torch.compile cannot build code here")
        assert _same_bits(compiled, model_timestep(timesteps))
        torch.compiler.reset()  # an earlier compiled version would be used again
        with pytest.raises(torch._dynamo.exc.TorchDynamoException):
            torch.compile(call, fullgraph=True)(timesteps)


@_needs_cuda
def test_compiled_condition_has_the_eager_bits():
    timesteps = _fp32([t for t, _ in _SCHEDULE], "cuda")
    cotangent = torch.randn(11, _WIDTH, generator=torch.Generator().manual_seed(5))

    def condition(timesteps, *weights):
        return timestep_condition(model_timestep(timesteps), *weights)

    results = []
    for call in (condition, torch.compile(condition)):
        weights = [w.detach().clone().requires_grad_() for w in _weights()]
        output = call(timesteps, *weights)
        output.backward(cotangent.to("cuda", torch.bfloat16))
        results.append([output, *(w.grad for w in weights)])
    assert all(map(_same_bits, *results))


def _call(name, values):
    if name == "model_timestep":
        return model_timestep(values)
    weights = torch.zeros(8, 256, dtype=torch.bfloat16), torch.zeros(8, 8, dtype=torch.bfloat16)
    return timestep_condition(values, *weights)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("name", ["model_timestep", "timestep_condition"])
def test_wrong_inputs_are_rejected(name, device):
    dtype, last = {
        "model_timestep": (torch.float32, 1000.0),
        "timestep_condition": (torch.bfloat16, 1.0),
    }[name]
    for other in (torch.float32, torch.bfloat16, torch.float16, torch.float64, torch.int64):
        if other != dtype:
            with pytest.raises(TypeError, match=str(dtype)):
                _call(name, torch.ones(2, dtype=other, device=device))
    good = torch.tensor([0.5, last], dtype=dtype, device=device)
    for shape in ((), (0,), (1, 1)):
        with pytest.raises(ValueError, match=r"\[B\]"):
            _call(name, torch.ones(shape, dtype=dtype, device=device))
    for bad in (math.nan, math.inf, -math.inf, -0.25, last * 1.01):
        for position in (0, 1):
            values = good.clone()
            values[position] = bad
            with pytest.raises(ValueError, match="must lie in"):
                _call(name, values)
    with pytest.raises(ValueError, match="gradient"):
        _call(name, good.clone().requires_grad_())


@_needs_cuda
def test_scheduler_timestep_and_trainer_quotient_are_rejected():
    weights = _weights(width=8)
    timestep = _fp32([766.6238403320312], "cuda")
    with pytest.raises(TypeError, match="torch.bfloat16"):
        timestep_condition(timestep / 1000, *weights)
    with pytest.raises(ValueError, match="must lie in"):
        timestep_condition(timestep.bfloat16(), *weights)
    with pytest.raises(ValueError, match="CUDA"):
        timestep_condition(torch.ones(1, dtype=torch.bfloat16), *(w.cpu() for w in weights))


@_needs_cuda
def test_live_diffusers(seen):
    transformer = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
    live_class = transformer.QwenImage21TemporalTimesteps
    digest = hashlib.sha256(inspect.getsource(live_class).encode()).hexdigest()
    if digest != _LIVE_CLASS_SHA256:
        pytest.skip(f"QwenImage21TemporalTimesteps has source {digest}, not that of 423ab905")
    q = _bf16_values(1.0, "cuda")
    live = live_class(timestep_dim=256)(q)
    timestep_condition(q, *_weights(width=8), zero_row=False)
    assert _same_bits(seen["fp32"], live)
    assert _same_bits(seen["bf16"], live.bfloat16())
    assert not _same_bits(live.roll(128, dims=-1), live)
