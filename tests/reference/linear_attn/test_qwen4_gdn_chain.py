# SPDX-License-Identifier: Apache-2.0
"""Packed QW4-14 convolution -> QW4-18 training and boundary gradients."""

import json
import os

import pytest
import torch
import torch.nn.functional as F

from rl_engine.ops import linear_attn
from rl_engine.ops.linear_attn import qwen4_gdn_backward as training
from rl_engine.reference.linear_attn.causal_conv1d import CausalConv1dUpdateOp
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence
from tests.reference.linear_attn.qwen4_gdn_oracle import (
    accuracy,
    assert_bits,
    fixture,
    policy_oracle,
)


def test_launch_boundaries():
    c, _ = fixture(torch.float32, torch.float32, (16, 32, 128, 128), tokens=0)
    training._check_launch(c, 2047, 2**31 - 1)
    with pytest.raises(ValueError, match="grid.y"):
        training._check_launch(c, 2048, 1)
    with pytest.raises(ValueError, match="grid.x"):
        training._check_launch(c, 1, 2**31)
    training._check_conv_offsets((0, 65535 * 64), 8192)
    # A partial tile in each request counts separately, even at the same total length.
    with pytest.raises(ValueError, match="weight partials"):
        training._check_conv_offsets((0, 1, 65535 * 64), 8192)
    with pytest.raises(ValueError, match="grid.y"):
        training._check_conv_offsets((0, 1), 32 * 65535 + 1)


def _cpu_conv(x, weight, bank, slots, bounds, *, activation):
    assert slots.is_contiguous()
    # Only the legacy one-token API reserves slot zero.
    step = CausalConv1dUpdateOp()
    padded = torch.cat((bank.new_zeros(1, *bank.shape[1:]), bank))
    rows = []
    for i, slot in enumerate(slots):
        for t in range(bounds[i], bounds[i + 1]):
            row, padded = step(
                x[t : t + 1],
                padded,
                weight.reshape(-1, 4),
                slot.reshape(1) + 1,
                activation=activation,
            )
            rows.append(row)
    return torch.cat(rows) if rows else x[:0], padded[1:]


def _cpu_recurrence(*args, contract, gradient_policy, checkpoint_interval):
    assert gradient_policy == training.POLICY
    assert args[5].dtype == torch.float32
    return gated_delta_rule_sequence(*args, contract=contract)


def _gold(args, slots, bounds, c):
    x, w, history, a, b, al, bias, initial = args
    bank = list(history.unbind())
    rows = []
    for i, slot in enumerate(slots.tolist()):
        tokens = x[bounds[i] : bounds[i + 1]].T
        window = torch.cat((bank[slot], tokens), dim=1)
        if tokens.shape[1]:
            taps = window.unfold(1, 4, 1)
            rows.append(F.silu((taps * w.reshape(-1, 1, 4)).sum(-1)).T)
        bank[slot] = window[:, -3:]
    mixed = torch.cat(rows)
    out, final = policy_oracle((mixed, a, b, al, bias, initial), slots, bounds, c)
    return out, torch.stack(bank), final


def _case(dtype, geometry, lengths):
    c, base = fixture(dtype, torch.float32, geometry, tokens=sum(lengths))
    x, *rest = base
    gen = torch.Generator().manual_seed(418)

    def draw(shape):
        return (torch.randn(shape, generator=gen) * 0.25).to(dtype).requires_grad_()

    args = [x, draw((x.shape[1], 1, 4)), draw((4, x.shape[1], 3)), *rest]
    return c, args, torch.tensor([2, 0, 3]), torch.tensor([0, *lengths]).cumsum(0)


def _apply(args, slots, bounds, c):
    return training.qwen4_gdn_conv_training(
        *args, slots, bounds, contract=c, gradient_policy=training.POLICY, checkpoint_interval=8
    )


def _split(args, slots, bounds, c):
    # Cut each logical request separately, retaining both state edges.
    ids = [list(range(a, b)) for a, b in zip(bounds.tolist(), bounds.tolist()[1:], strict=False)]
    conv, state = args[2], args[7]
    joined, order = [], []
    for group in ([r[:2] for r in ids], [r[2:] for r in ids]):
        idx = [j for r in group for j in r]
        parts = [args[0][idx], args[1], conv, args[3][idx], args[4][idx], args[5], args[6], state]
        cu = torch.tensor([0, *map(len, group)]).cumsum(0)
        y, conv, state = _apply(parts, slots, cu, c)
        joined.append(y)
        order.extend(idx)
    return torch.cat(joined)[torch.tensor(order).argsort()], conv, state


def _check_chain(device, dtype, geometry, lengths, *, extremes=False):
    c, cpu, slots, bounds = _case(dtype, geometry, lengths)
    if extremes:
        with torch.no_grad():
            # Zero Q/K exercises the normalization epsilon. Straddle the
            # softplus cutoff and drive both tails of the sigmoid.
            width = 2 * c.num_k_heads * c.key_dim
            cpu[0][:, :width].zero_()
            cpu[2][:, :width].zero_()
            cpu[3].copy_(torch.tensor([-80.0, 19.99, 20.0, 20.01]))
            cpu[4].copy_(torch.tensor([80.0, -80.0, 0.0, 1.0]))
            cpu[6].zero_()
    gold_args = [x.detach().float().requires_grad_() for x in cpu]
    with torch.autocast("cpu", enabled=False):
        expected = _gold(gold_args, slots, bounds.tolist(), c)
        gen = torch.Generator().manual_seed(923)
        seeds = [
            torch.randn(x.shape, generator=gen).to(d)
            for x, d in zip(expected, (dtype, torch.float32, torch.float32), strict=True)
        ]
        gold_grads = torch.autograd.grad(expected, gold_args, [x.float() for x in seeds])
    inputs = [x.detach().to(device).clone().requires_grad_() for x in cpu]
    slots = slots.to(device).repeat_interleave(2)[::2]
    names = (
        "out",
        "conv_final",
        "final",
        "x",
        "weight",
        "history",
        "a",
        "b",
        "A_log",
        "dt_bias",
        "state",
    )
    metrics = {}
    baseline = None
    for fn in (_apply, _split):
        result = fn(inputs, slots, bounds, c)
        if baseline is None:
            baseline = tuple(x.detach().clone() for x in result)
        else:
            for whole, split in zip(baseline, result, strict=True):
                assert_bits(whole, split)
        assert tuple(t.dtype for t in result) == (dtype, torch.float32, torch.float32)
        grads = torch.autograd.grad(result, inputs, [s.to(device) for s in seeds])
        for i, (name, got, want) in enumerate(
            zip(names, (*result, *grads), (*expected, *gold_grads), strict=True)
        ):
            metric = accuracy(name, got, want, gradient=i >= len(result))
            metrics[f"{fn.__name__}/{name}"] = metric
            assert metric["violations"] == 0, (fn.__name__, name, metric)
        for i, j in ((1, 2), (2, 7)):
            assert_bits(result[i][1].cpu(), cpu[j][1].float())
            assert_bits(grads[j][1].cpu(), seeds[i][1].to(cpu[j].dtype))
        for original, current in zip(cpu, inputs, strict=True):
            assert_bits(original, current.cpu())
    return metrics


@pytest.mark.parametrize(
    "geometry,lengths",
    [((2, 4, 3, 5), (1, 0, 5)), ((2, 4, 3, 5), (65, 2, 0)), ((16, 32, 128, 128), (3, 0, 5))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_chain(monkeypatch, geometry, lengths, dtype):
    monkeypatch.setattr(linear_attn, "causal_conv1d_sequence", _cpu_conv, raising=False)
    monkeypatch.setattr(training, "qwen4_gdn", _cpu_recurrence)
    _check_chain("cpu", dtype, geometry, lengths)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cuda_or_cpu_chain_extremes(monkeypatch, device):
    if device == "cpu":
        monkeypatch.setattr(linear_attn, "causal_conv1d_sequence", _cpu_conv, raising=False)
        monkeypatch.setattr(training, "qwen4_gdn", _cpu_recurrence)
    elif not torch.cuda.is_available() or not hasattr(linear_attn, "causal_conv1d_sequence"):
        pytest.skip("requires CUDA and shared convolution")
    _check_chain(device, torch.float32, (2, 4, 3, 5), (1, 0, 5), extremes=True)


def test_chain_benchmark_reference():
    from scripts import benchmark_qwen4_gdn_backward as bench

    lengths = (1, 0, 3)
    args, seeds = bench.chain_inputs(*bench.inputs(lengths, torch.float32, "cpu"))
    result = bench.eager_chain(args, lengths)
    grads = torch.autograd.grad(result, args, seeds)
    expected = _gold(args, torch.arange(3), [0, 1, 1, 4], bench.C)
    expected = (expected[0].bfloat16(), *expected[1:])
    gold_grads = torch.autograd.grad(expected, args, seeds)
    errors = bench.compare((*result, *grads), (*expected, *gold_grads), bench.CHAIN_NAMES)
    assert len(errors) == 11
    for got, want in zip((*result, *grads), (*expected, *gold_grads), strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(
    "geometry,lengths",
    [((2, 4, 3, 5), (1, 0, 5)), ((2, 4, 3, 5), (65, 2, 0)), ((16, 32, 128, 128), (3, 0, 5))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_chain(geometry, lengths, dtype):
    if not hasattr(linear_attn, "causal_conv1d_sequence"):
        pytest.skip("requires shared convolution from #919 or #1022")
    metrics = _check_chain("cuda", dtype, geometry, lengths)
    print(json.dumps(dict(geometry=geometry, lengths=lengths, dtype=str(dtype), metrics=metrics)))


@pytest.mark.skipif(os.environ.get("QW418_LONG") != "1", reason="opt-in long CUDA validation")
@pytest.mark.parametrize("lengths", [(2048, 0, 0), (128, 384, 1536)])
def test_long_chain(lengths):
    metrics = _check_chain("cuda", torch.bfloat16, (16, 32, 128, 128), lengths)
    print(json.dumps(dict(lengths=lengths, metrics=metrics)))


@pytest.mark.parametrize("invalid", ["weight", "history", "slots", "provider"])
def test_chain_validation(monkeypatch, invalid):
    c, args, slots, cu = _case(torch.float32, (2, 4, 3, 5), (1, 0, 2))
    monkeypatch.delattr(linear_attn, "causal_conv1d_sequence", raising=False)
    if invalid == "weight":
        args[1] = args[1][..., :3]
    elif invalid == "history":
        args[2] = args[2][1:]
    elif invalid == "slots":
        slots[0] = slots[1]
    if invalid == "provider":
        with pytest.raises(RuntimeError, match="causal_conv1d_sequence"):
            _apply(args, slots, cu, c)
    else:
        with pytest.raises(ValueError, match="weight|conv_state|unique"):
            _apply(args, slots, cu, c)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("lengths", [(0, 0, 0), (1, 0, 4)])
def test_cuda_or_cpu_chain_history_only(monkeypatch, device, lengths):
    if device == "cpu":
        monkeypatch.setattr(linear_attn, "causal_conv1d_sequence", _cpu_conv, raising=False)
        monkeypatch.setattr(training, "qwen4_gdn", _cpu_recurrence)
    elif not torch.cuda.is_available() or not hasattr(linear_attn, "causal_conv1d_sequence"):
        pytest.skip("requires CUDA and shared convolution")
    c, args, slots, cu = _case(torch.bfloat16, (2, 4, 3, 5), lengths)
    args = [x.detach().to(device).requires_grad_() for x in args]
    y, history, state = _apply(args, slots.to(device), cu, c)
    assert y.shape[0] == sum(lengths)
    if not sum(lengths):
        assert_bits(state, args[7])
        assert_bits(history, args[2].float())
    dx, dw, dh, *unused = torch.autograd.grad(history.sum(), args, allow_unused=True)
    assert all(g is None for g in unused)
    assert dw is None or not dw.count_nonzero()
    expected = torch.ones_like(args[2])
    for slot, length in zip(slots.tolist(), lengths, strict=True):
        expected[slot, :, :length] = 0
    assert_bits(dh, expected)
    if sum(lengths):
        expected_x = torch.ones_like(args[0])
        expected_x[1] = 0  # Only the last three of four rows survive in slot 3.
        assert_bits(dx, expected_x)
