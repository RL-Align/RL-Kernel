# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.validation.common.batch_invariance import bits_equal

pytest.importorskip("triton")
from rl_engine.models.qwen3tts.rope import rope_table, rope_three_roundings  # noqa: E402


def test_axes():
    ids = torch.arange(19)
    axes = ids.repeat(3, 1)
    for x, y in zip(rope_table(ids), rope_table(axes), strict=True):
        assert bits_equal(x, y)
    axes[2, 0] += 1
    with pytest.raises(ValueError, match="equal"):
        rope_table(axes)
    with pytest.raises(ValueError, match="integer"):
        rope_table(ids.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [1, 129, 394])
def test_talker(length):
    torch.manual_seed(1478)
    ids = torch.arange(7, 7 + length, device="cuda")
    table = rope_table(torch.arange(7 + length, device="cuda"))
    selected = tuple(t[7:] for t in table)
    inputs = [
        torch.randn(length, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for h in (16, 8)
    ]
    dy = [torch.randn_like(t) for t in inputs]

    def run(**kwargs):
        out = rope_three_roundings(*inputs, **kwargs)
        return (*out, *torch.autograd.grad(out, inputs, dy))

    result = run(positions=ids)
    for other in (run(positions=ids.expand(3, -1)), run(table=selected), run(positions=ids)):
        assert all(bits_equal(x, y) for x, y in zip(result, other, strict=True))
    inv = 1.0 / (1e6 ** (torch.arange(64, device="cpu", dtype=torch.float32) / 64))
    angles = ids.float()[:, None] * inv.cuda()
    cos, sin = [t.bfloat16()[:, None] for t in (angles.cos(), angles.sin())]
    for i, x in enumerate(inputs):
        a, b = x.detach().chunk(2, -1)
        expected = torch.cat((a * cos - b * sin, b * cos + a * sin), -1)
        assert bits_equal(result[i], expected)
        # Reproduce all three rounding points with FP64 intermediate products.
        left, right = a.double(), b.double()
        products = ((left * cos, -right * sin), (right * cos, left * sin))
        ref = torch.cat([u.bfloat16().double() + v.bfloat16().double() for u, v in products], -1)
        if length > 1:
            assert ref.numel() >= 10_000
            assert (result[i] != ref.bfloat16()).double().mean() <= 0.01
        tier = resolve_tolerance(
            load_contract(), judgment="forward_accuracy", op_class="elementwise", dtype="bfloat16"
        )
        torch.testing.assert_close(
            result[i].double(), ref.bfloat16().double(), atol=tier.atol, rtol=tier.rtol
        )
        single = torch.cat(
            (a.float() * cos - b.float() * sin, b.float() * cos + a.float() * sin), -1
        )
        assert not bits_equal(result[i], single.bfloat16())
        u, v = dy[i].double().chunk(2, -1)
        dx = torch.cat((u * cos + v * sin, v * cos - u * sin), -1)
        tol = resolve_tolerance(
            load_contract(), judgment="gradient_accuracy", op_class="elementwise", dtype="bfloat16"
        )
        torch.testing.assert_close(result[i + 2].double(), dx, atol=tol.atol, rtol=tol.rtol)
    with pytest.raises(ValueError, match="exactly one"):
        rope_three_roundings(*inputs, positions=ids, table=selected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_frequency_and_angle_controls():
    # Long positions make frequency rounding visible even after the BF16 table cast.
    ids = torch.arange(8192, device="cuda")
    cos, sin = rope_table(ids)
    exponent = torch.arange(64, dtype=torch.float32, device="cpu") / 64
    inv = (1.0 / 1e6**exponent).cuda()
    angles = ids.float()[:, None] * inv
    assert bits_equal(cos, angles.cos().bfloat16())
    assert bits_equal(sin, angles.sin().bfloat16())
    # Emulate TF32 mantissa precision independently of process matmul flags.
    reduced = torch.ldexp(
        torch.round(torch.frexp(inv).mantissa * 2048), torch.frexp(inv).exponent - 11
    )
    assert not bits_equal(cos, (ids.float()[:, None] * reduced).cos().bfloat16())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="PTX required"
)
def test_compiled_rotation(monkeypatch):
    import re

    from rl_engine.backends.shared.triton.rope import split_half

    kernel = split_half._split_half_kernel
    launches = []

    class Inspect:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled = kernel[grid](*args, **kwargs)
                ptx = compiled.asm["ptx"]
                assert not re.search(r"\b(?:fma|mad)\.[\w.]*?(?:bf16|f32)", ptx)
                assert re.search(r"\bmul\.[\w.]*?(?:bf16|f32)", ptx)
                launches.append(args[-1])
                return compiled

            return launch

    monkeypatch.setattr(split_half, "_split_half_kernel", Inspect())
    q, k = [
        torch.randn(129, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for h in (16, 8)
    ]
    outputs = rope_three_roundings(q, k, positions=torch.arange(129, device=q.device))
    torch.autograd.grad(outputs, (q, k), tuple(torch.ones_like(x) for x in outputs))
    assert launches == [False, False, True, True]
