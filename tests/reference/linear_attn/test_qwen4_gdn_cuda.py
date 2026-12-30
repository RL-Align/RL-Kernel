# SPDX-License-Identifier: Apache-2.0
"""Policy oracle and optional GPU qualification; CPU skips are not GPU evidence."""

import json

import pytest
import torch

from rl_engine.ops.linear_attn.qwen4_gdn_backward import (
    POLICY,
    checkpoint_plan,
    qwen4_gdn,
    qwen4_gdn_training,
    supports_ordered_replay,
)
from rl_engine.reference.linear_attn.sequence import gated_delta_rule_sequence
from tests.reference.linear_attn.qwen4_gdn_oracle import (
    accuracy,
    assert_bits,
    fixture,
    fp32_reference,
    policy_oracle,
    rounded_ste,
)

NAMES = ("out", "final", "mixed_qkv", "a", "b", "A_log", "dt_bias", "state")


def test_replay_qualification():
    from scripts.benchmark_qwen4_gdn_backward import C

    other, _ = fixture(torch.float32, torch.float32)
    assert supports_ordered_replay(torch.bfloat16, C, (9, 0), "3.4.0")
    assert supports_ordered_replay(torch.float32, C, (9, 0), "3.4.0")
    assert not supports_ordered_replay(torch.float16, C, (9, 0), "3.4.0")
    assert not supports_ordered_replay(torch.bfloat16, other, (9, 0), "3.4.0")
    assert not supports_ordered_replay(torch.bfloat16, C, (8, 0), "3.4.0")
    assert not supports_ordered_replay(torch.bfloat16, C, (9, 0), "3.5.0")


def test_accuracy_uses_explicit_role():
    x = torch.ones(1)
    assert accuracy("state", x, x, gradient=False)["judgment"] == "forward_accuracy"
    assert accuracy("state", x, x, gradient=True)["judgment"] == "gradient_accuracy"


def test_checkpoint_plan():
    assert checkpoint_plan((0, 0, 5, 7), 3) == ([0, 0, 2], 3)
    assert checkpoint_plan((0,), 32) == ([], 0)


@pytest.mark.parametrize("interval", [0, -1, 65, True, 1.5])
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        checkpoint_plan((0, 3), interval)


def test_rounding_vjp_is_identity():
    x = torch.tensor([1.003, -0.333], requires_grad=True)
    y = rounded_ste(x, torch.bfloat16)
    assert torch.equal(y, x.bfloat16().float())
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_policy_oracle_cpu(dtype, state_dtype):
    c, args = fixture(dtype, state_dtype)
    y, final = policy_oracle(args, torch.tensor([2, 0, 3]), [0, 3, 3, 7], c)
    grads = torch.autograd.grad(y.float().sum() + final.float().sum(), args)
    assert y.dtype == dtype and final.dtype == state_dtype
    assert all(
        g.dtype == x.dtype and torch.isfinite(g).all() for g, x in zip(grads, args, strict=False)
    )
    assert torch.equal(grads[-1][1], torch.ones_like(grads[-1][1]))


def accuracy_case(dtype, state_dtype, geometry):
    c, cpu = fixture(dtype, state_dtype, geometry, tokens=35)
    slots, bounds = torch.tensor([2, 0, 3]), torch.tensor([0, 33, 33, 35])
    expected = policy_oracle(cpu, slots, bounds.tolist(), c)
    gen = torch.Generator().manual_seed(19)
    cotangents = [torch.randn(o.shape, generator=gen).to(o.dtype) for o in expected]
    reference = fp32_reference(cpu, slots, bounds.tolist(), c, cotangents)
    policy = (*expected, *torch.autograd.grad(expected, cpu, cotangents))
    return c, cpu, slots, bounds, cotangents, reference, policy


def test_bf16_state_rounding_ablation():
    """Keep inputs, cotangents, output casts and backward policy fixed."""
    c, args, slots, bounds, cot, gold, recurrent = accuracy_case(
        torch.bfloat16, torch.bfloat16, (16, 32, 128, 128)
    )
    boundaries = bounds.tolist()
    terminal = policy_oracle(args, slots, boundaries, c, round_intermediate=False)
    terminal_grads = torch.autograd.grad(terminal, args, cot)
    # With no intermediate rounding, each boundary cast must be the sole
    # difference from the widened graph, including the six returned gradients.
    for value, ref in zip((*terminal, *terminal_grads), gold, strict=True):
        assert_bits(value, ref.to(value.dtype))
    # Each sequence starts from identical storage. Compare before output rounding.
    widened = [x.detach().float() for x in args[:-1]] + [args[-1].detach()]
    out, _ = policy_oracle(widened, slots, boundaries, c)
    assert_bits(out[[0, 33]], gold[0][[0, 33]])
    assert (out[1] != gold[0][1]).any()
    print(
        json.dumps(
            dict(first_changed_token=1, token_one_max_abs=(out[1] - gold[0][1]).abs().max().item())
        )
    )
    for mode, seeds in (
        ("output", (cot[0], torch.zeros_like(cot[1]))),
        ("final_state", (torch.zeros_like(cot[0]), cot[1])),
        ("both", cot),
    ):
        pairs = []
        for rounding in (False, True):
            outputs = policy_oracle(args, slots, boundaries, c, round_intermediate=rounding)
            pairs.append(torch.autograd.grad(outputs, args[3:5], seeds))
        for i, name in enumerate(("A_log", "dt_bias")):
            if mode == "both":
                assert_bits(pairs[0][i], gold[5 + i])
                assert_bits(pairs[1][i], recurrent[5 + i])
            row = accuracy(name, pairs[1][i], pairs[0][i], gradient=True)
            print(json.dumps(dict(loss=mode, **row)))
            assert torch.isfinite(pairs[1][i]).all()


def report(source, geometry, dtype, state_dtype, results, reference):
    rows = [
        accuracy(n, g, w, gradient=i >= 2)
        for i, (n, g, w) in enumerate(zip(NAMES, results, reference, strict=True))
    ]
    print(
        json.dumps(
            dict(
                source=source,
                geometry=geometry,
                activation=str(dtype),
                state=str(state_dtype),
                op_class="attention",
                metrics=rows,
            )
        )
    )
    return rows


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("geometry", [(2, 4, 3, 5), (16, 32, 128, 128)])
def test_cpu_policy_drift(dtype, state_dtype, geometry):
    # Preserve the per-token BF16 drift diagnostic even though training rejects it.
    *_, reference, policy = accuracy_case(dtype, state_dtype, geometry)
    rows = report("cpu_policy_vs_fp32", geometry, dtype, state_dtype, policy, reference)
    assert all(torch.isfinite(t).all() for t in (*reference, *policy))
    if state_dtype == torch.float32:
        assert not any(r["violations"] for r in rows), rows


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("geometry", [(2, 4, 3, 5), (16, 32, 128, 128)])
def test_reject_per_token_bf16_state(dtype, geometry):
    c, args = fixture(dtype, torch.bfloat16, geometry, tokens=35)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with pytest.raises(ValueError, match="FP32 recurrent state.*qwen4_gdn_training"):
        qwen4_gdn(
            *[x.to(device) for x in args],
            torch.tensor([2, 0, 3], device=device),
            torch.tensor([0, 33, 33, 35]),
            contract=c,
            gradient_policy=POLICY,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("geometry", [(2, 4, 3, 5), (16, 32, 128, 128)])
def test_cuda_policy_and_replay(dtype, geometry):
    state_dtype = torch.float32
    c, cpu, slots, bounds, cotangents, reference, policy = accuracy_case(
        dtype, state_dtype, geometry
    )
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    previous = None
    for interval in (1, 2, 3, 32):
        actual = qwen4_gdn(
            *gpu,
            slots.cuda(),
            bounds,
            contract=c,
            gradient_policy=POLICY,
            checkpoint_interval=interval,
        )
        grads = torch.autograd.grad(actual, gpu, [g.cuda() for g in cotangents])
        results = (*actual, *grads)
        if previous is None:
            rows = report("cuda_vs_fp32", geometry, dtype, state_dtype, results, reference)
            policy_rows = report(
                "cuda_vs_policy", geometry, dtype, state_dtype, results, [v.float() for v in policy]
            )
        if previous is not None:
            for x, y in zip(results, previous, strict=True):
                assert_bits(x, y)
        previous = [x.detach().clone() for x in results]
    for x, y in zip(gpu, cpu, strict=True):
        assert_bits(x.cpu(), y)
    failures = [r for r in rows + policy_rows if r["violations"]]
    assert not failures, failures


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("sequences", [0, 2])
def test_cuda_empty(sequences):
    c, cpu = fixture(torch.bfloat16, torch.bfloat16, tokens=0)
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    out, final = qwen4_gdn_training(
        *gpu,
        torch.arange(sequences, device="cuda"),
        torch.zeros(sequences + 1, dtype=torch.int64),
        contract=c,
        gradient_policy=POLICY,
    )
    assert out.shape == (0, 4, 5)
    assert_bits(final, gpu[-1].float())
    grads = torch.autograd.grad(final.sum(), gpu)
    assert all(torch.count_nonzero(g) == 0 for g in grads[:-1])
    assert torch.equal(grads[-1], torch.ones_like(gpu[-1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("target", [0, 1])
def test_cuda_single_output_and_repeat(target):
    from dataclasses import replace

    c, cpu = fixture(torch.float32, torch.float32)
    c = replace(c, use_qk_l2norm=False)
    slots, bounds = torch.tensor([0]), torch.tensor([0, 7])
    expected = policy_oracle(cpu, slots, bounds.tolist(), c)
    ref = torch.autograd.grad(expected[target].sum(), cpu)
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    actual = qwen4_gdn(*gpu, slots.cuda(), bounds, contract=c, gradient_policy=POLICY)
    first = torch.autograd.grad(actual[target].sum(), gpu, retain_graph=True)
    second = torch.autograd.grad(actual[target].sum(), gpu)
    for got, repeat, want in zip(first, second, ref, strict=True):
        assert_bits(got, repeat)
        row = accuracy("gradient", got, want, gradient=True)
        assert not row["violations"], row


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("geometry", [(2, 4, 3, 5), (16, 32, 128, 128)])
def test_cuda_training_seed_and_continuation(device, dtype, geometry):
    c, args, slots, bounds, cot, gold, _ = accuracy_case(dtype, torch.bfloat16, geometry)
    inputs = [x.detach().to(device).requires_grad_() for x in args]
    indices = slots.to(device)

    def run(start, end, state, lengths):
        tensors = [x[start:end] for x in inputs[:3]] + inputs[3:5]
        if device == "cpu":
            # Independent repository reference for the FP32 training contract.
            return gated_delta_rule_sequence(*tensors, state.float(), indices, lengths, contract=c)
        return qwen4_gdn_training(
            *tensors,
            state,
            indices,
            lengths,
            contract=c,
            gradient_policy=POLICY,
            checkpoint_interval=8,
        )

    full = run(0, 35, inputs[-1], bounds)
    assert full[1].dtype == torch.float32
    grads = torch.autograd.grad(full, inputs, [g.to(device) for g in cot])
    assert grads[-1].dtype == torch.bfloat16
    rows = report(device + "_training_seed", geometry, dtype, torch.float32, (*full, *grads), gold)
    assert not any(row["violations"] for row in rows), rows
    first, bank = run(0, 17, inputs[-1], torch.tensor([0, 17, 17, 17]))
    last, final = run(17, 35, bank, torch.tensor([0, 16, 16, 18]))
    joined = torch.cat((first, last))
    assert_bits(joined, full[0])
    assert_bits(final, full[1])
    split_grads = torch.autograd.grad((joined, final), inputs, [g.to(device) for g in cot])
    for i in (0, 1, 2, 5):
        assert_bits(split_grads[i], grads[i])
    # Across calls PyTorch combines two independently reduced parameter gradients.
    for i in (3, 4):
        metric = accuracy(NAMES[i + 2], split_grads[i], gold[i + 2], gradient=True)
        assert not metric["violations"], metric


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_cuda_small_softplus_is_not_lost():
    c, args = fixture(torch.float32, torch.float32, tokens=1)
    with torch.no_grad():
        args[1].fill_(-18)
        args[3].fill_(18)
        args[4].zero_()
    slots, bounds = torch.tensor([0]), torch.tensor([0, 1])
    gold = policy_oracle(args, slots, bounds.tolist(), c)
    gpu = [x.detach().cuda().requires_grad_() for x in args]
    actual = qwen4_gdn(*gpu, slots.cuda(), bounds, contract=c, gradient_policy=POLICY)
    for name, x, y in zip(("out", "final"), actual, gold, strict=True):
        metric = accuracy(name, x, y, gradient=False)
        assert not metric["violations"], metric


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("interval", [7, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_public_backward_matches_one_warp(interval, dtype):
    from rl_engine.backends.shared.triton.linear_attn import qwen4_gdn_backward as backend

    c, args = fixture(dtype, torch.float32, (16, 32, 128, 128), tokens=45)
    gpu = [x.detach().cuda().requires_grad_() for x in args]
    bounds = torch.tensor([0, 0, 9, 45])
    slots = torch.tensor([1, 3, 0], device="cuda")
    outputs = qwen4_gdn_training(
        *gpu, slots, bounds, contract=c, gradient_policy=POLICY, checkpoint_interval=interval
    )
    gen = torch.Generator(device="cuda").manual_seed(123)
    seeds = [torch.randn(x.shape, device="cuda", generator=gen).to(x.dtype) for x in outputs]
    actual = torch.autograd.grad(outputs, gpu, seeds)
    offsets, count = checkpoint_plan(bounds.tolist(), interval)
    metadata = (slots, bounds.cuda(), torch.tensor(offsets, device="cuda"))
    with torch.no_grad():
        _, _, saved = backend.forward(gpu, *metadata, count, c, interval)
        expected = backend.backward(
            gpu, metadata, saved, *seeds, c, interval, ordered=False, midpoint=False
        )
    for got, want in zip(actual, expected, strict=True):
        assert_bits(got, want)


def test_raw_bits_and_accuracy_are_distinct():
    with pytest.raises(AssertionError, match="bytes differ"):
        assert_bits(torch.tensor([0.0]), torch.tensor([-0.0]))
    ref = torch.tensor([1.0, 0.0, 2.0])
    row = accuracy("out", torch.tensor([1.0, 0.5, float("nan")]), ref, gradient=False)
    assert row["violations"] == 2
    assert accuracy("a", ref.bfloat16(), ref, gradient=True)["violations"] == 0


def test_fp32_gold_preserves_precision_and_same_source():
    c, args = fixture(torch.bfloat16, torch.bfloat16)
    slots, bounds = torch.tensor([0]), [0, 7]
    cotangents = [torch.ones((7, 4, 5), dtype=torch.bfloat16), torch.ones_like(args[-1])]
    gold = fp32_reference(args, slots, bounds, c, cotangents)
    assert all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in gold)
    for x in (gold[0], gold[2]):
        assert (x != x.bfloat16().float()).any()
    assert_bits(gold[1][1:], args[-1][1:].float())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
        ),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_transformations(device, state_dtype, dtype):
    c, args = fixture(dtype, state_dtype, geometry=(2, 4, 7, 35), tokens=11)
    gen = torch.Generator().manual_seed(918)
    dy = torch.randn((11, 4, 35), generator=gen).to(dtype)
    ds = torch.randn(args[-1].shape, generator=gen).to(state_dtype)
    requests = {2: list(range(4)), 0: list(range(4, 11)), 3: []}

    def run(order, padded=False):
        ids = [t for slot in order for t in requests[slot]]
        bounds = [0]
        for slot in order:
            bounds.append(bounds[-1] + len(requests[slot]))
        slots = torch.tensor(order, device=device)
        inputs = []
        for i, source in enumerate(args):
            value = (source[ids] if i < 3 else source).detach().to(device)
            if padded:
                value = torch.stack((value, torch.full_like(value, float("nan"))), -1)[..., 0]
                assert not value.is_contiguous()
            inputs.append(value.requires_grad_())
        if device == "cuda":
            outputs = qwen4_gdn_training(
                *inputs,
                slots,
                torch.tensor(bounds),
                contract=c,
                gradient_policy=POLICY,
                checkpoint_interval=3,
            )
        else:
            outputs = policy_oracle([*inputs[:-1], inputs[-1].float()], slots, bounds, c)
        grads = torch.autograd.grad(outputs, inputs, (dy[ids].to(device), ds.float().to(device)))
        return tuple(x.detach().cpu() for x in (*outputs, *grads))

    canonical = run([2, 0])
    for order, padded in [([2, 3, 0], True), ([0, 2], False), ([0], False), ([2], False)]:
        actual = run(order, padded)
        ids = [t for slot in order for t in requests[slot]]
        for i in (0, 2, 3, 4):
            assert_bits(actual[i], canonical[i][ids])
        for i in (1, 7):
            assert_bits(actual[i][order], canonical[i][order])
        unused = sorted(set(range(4)) - set(order))
        assert_bits(actual[1][unused], args[-1][unused].float())
        assert_bits(actual[7][unused], ds[unused])
        # Only compare aggregate gradients for the same set of contributing tokens.
        # Eager autograd does not promise canonical parameter accumulation order.
        if device == "cuda" and len(ids) == 11:
            for i in (5, 6):
                assert_bits(actual[i], canonical[i])
