# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check the two BF16 boundaries independently of the WS1 elementwise tolerance."""

from argparse import Namespace
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.activation.swiglu_two_roundings import (
    SWIGLU_BACKWARD,
    SWIGLU_FORWARD,
    swiglu_two_roundings,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.reference.activation.swiglu_two_roundings import SwiGLUTwoRoundingsReference
from rl_engine.validation.operators.operator_specs import make_candidate, make_operator_case

pytestmark = pytest.mark.ws1


def _inputs(width, device):
    gen = torch.Generator().manual_seed(1475)
    # Strided views exercise packed projections, non-contiguous dy and a partial last tile.
    # At this scale the product and both gradients have RMS close to one.
    values = (1.25 * torch.randn(2, 7, 3 * width, generator=gen)).to(device, torch.bfloat16)
    gate, up, dy = values.chunk(3, dim=-1)
    return gate.requires_grad_(), up.requires_grad_(), dy


def _fp64(gate, up, dy):
    g, u = (v.detach().double().requires_grad_() for v in (gate, up))
    product = F.silu(g).bfloat16().double() * u
    return product, *torch.autograd.grad(product, (g, u), dy.double())


def _changed(actual, gold):
    assert actual.numel() >= 10_000
    return (actual != gold.bfloat16()).sum().item() / actual.numel()


@pytest.mark.parametrize("width", [769, 12288])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_output_and_both_gradients(width, device):
    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip):
        pytest.skip("requires NVIDIA CUDA")
    op = (
        SwiGLUTwoRoundingsReference()
        if device == "cpu"
        else partial(swiglu_two_roundings, width=width)
    )
    gate, up, dy = _inputs(width, device)
    y = op(gate, up)
    grads = torch.autograd.grad(y, (gate, up), dy)
    for i, (actual, gold) in enumerate(zip((y, *grads), _fp64(gate, up, dy), strict=True)):
        assert actual.dtype == torch.bfloat16
        limit = resolve_tolerance(
            load_contract(),
            judgment="forward_accuracy" if i == 0 else "gradient_accuracy",
            op_class="elementwise",
            dtype=actual.dtype,
        )
        torch.testing.assert_close(actual.double(), gold, atol=limit.atol, rtol=limit.rtol)
        assert _changed(actual, gold) <= 0.01

    if device == "cuda":
        from rl_engine.backends.cuda.activation import swiglu_two_roundings_kernels as kernels

        assert SWIGLU_FORWARD == f"{kernels.__name__}.{kernels._forward.fn.__name__}"
        assert SWIGLU_BACKWARD == f"{kernels.__name__}.{kernels._backward.fn.__name__}"
        assert snapshot_backward_runtime()["swiglu"]["kernel_id"] == SWIGLU_BACKWARD
        # Compare the same rows across layouts, including both gradient paths.
        g, u = gate[0], up[0]
        result = op(g, u)
        small_grads = torch.autograd.grad(result, (g, u), dy[0])
        for a, b in zip((result, *small_grads), (y, *grads), strict=True):
            assert torch.equal(a.view(torch.int16), b[0].view(torch.int16))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dgate_rounds_before_silu_backward(device):
    # Adapted from @Andzy324's B200 reproducer:
    # https://github.com/RL-Align/RL-Kernel/pull/1718#issuecomment-8221781640
    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip):
        pytest.skip("requires NVIDIA CUDA")
    op = SwiGLUTwoRoundingsReference() if device == "cpu" else swiglu_two_roundings
    limit = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype=torch.bfloat16
    )
    rng = torch.Generator(device=device).manual_seed(1718)
    for width in (704, 3072, 9728):
        gate, up, dy = [
            torch.randn(32, width, device=device, generator=rng, dtype=torch.bfloat16)
            for _ in range(3)
        ]
        gate.requires_grad_()
        (dgate,) = torch.autograd.grad(op(gate, up), gate, dy)
        (eager,) = torch.autograd.grad(F.silu(gate) * up, gate, dy)
        torch.testing.assert_close(dgate, eager, atol=limit.atol, rtol=limit.rtol)
        _, gold, _ = _fp64(gate, up, dy)

        # Backprop through the SiLU output cast rounds dy * up before the derivative.
        x = gate.detach().double()
        sig = x.sigmoid()
        derivative = sig * (1 + x * (1 - sig))
        prod = dy.double() * up.double()
        rounded = (prod.bfloat16().double() * derivative).bfloat16()
        unrounded = (prod * derivative).bfloat16()
        assert torch.equal(rounded, gold.bfloat16()), width
        assert _changed(dgate, gold) <= 0.01, width
        assert _changed(unrounded, gold) > 0.01, width


def test_cuda_launcher_reuse_and_unaligned_views():
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires NVIDIA CUDA")

    def run(g, u, dy):
        g, u = g.detach().requires_grad_(), u.detach().requires_grad_()
        h = swiglu_two_roundings(g, u)
        return h, *torch.autograd.grad(h, (g, u), dy)

    # A contiguous slice can still have a two-byte offset. Reuse the same shape
    # with new operands on a side stream, then compare with regular dispatch.
    shape = (17, 769)
    gen = torch.Generator(device="cuda").manual_seed(1475)
    data = torch.randn(3, 17 * 769 + 1, generator=gen, device="cuda", dtype=torch.bfloat16)
    views = [row[1:].view(shape) for row in data]
    assert all(t.is_contiguous() and t.data_ptr() % 16 for t in views)
    aligned = [t.clone() for t in views]
    run(*reversed(aligned))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cached = run(*aligned)
        regular = run(*views)
        with torch.no_grad():
            inference = swiglu_two_roundings(*aligned[:2])
    torch.cuda.current_stream().wait_stream(stream)
    for a, b in zip(cached, regular, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert torch.equal(inference.view(torch.int16), cached[0].view(torch.int16))


def test_one_rounding_fails():
    gate, up, dy = _inputs(12288, "cpu")
    once = (F.silu(gate.float()) * up.float()).bfloat16()
    grads = torch.autograd.grad(once, (gate, up), dy)
    for wrong, gold in zip((once, *grads), _fp64(gate, up, dy), strict=True):
        assert _changed(wrong, gold) > 0.01


def test_operator_harness():
    args = Namespace(
        op="swiglu_two_roundings",
        batch=1,
        seq=2,
        input_mode="random",
        seed=1475,
        candidate="pytorch",
        arch_key=None,
    )
    case = make_operator_case(args, torch.bfloat16, torch.device("cpu"))
    assert case.op_class == "elementwise" and case.grad_input_names == ("gate", "up")
    assert case.inputs["gate"].shape == (1, 2, 12288)
    assert case.gold_fn(**case.inputs).dtype == torch.float32
    gate, up = case.inputs["gate"], case.inputs["up"]
    assert _changed(make_candidate(args).fn(**case.inputs), F.silu(gate) * up) <= 0.01
    args.candidate = "cuda"
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        make_candidate(args).fn(**case.inputs)


def test_rejects_unsupported_inputs():
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    for gate, up, width in ((x, x[0], 16), (x[:0], x[:0], 16), (x, x, 8)):
        with pytest.raises(ValueError, match="swiglu_two_roundings"):
            swiglu_two_roundings(gate, up, width=width)
    with pytest.raises(TypeError, match="bfloat16"):
        swiglu_two_roundings(x, x.float(), width=16)
    with pytest.raises(ValueError, match="device"):
        swiglu_two_roundings(x, x.to("meta"), width=16)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        swiglu_two_roundings(x, x, width=16)
    for op in (swiglu_two_roundings, SwiGLUTwoRoundingsReference()):
        with pytest.raises(ValueError, match="swiglu_two_roundings"):
            op(x[0, 0], x[0, 0])
