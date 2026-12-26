# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FlashAttention 2 binding against FP32 attention and the calls of the pinned vendor modules."""

import sys

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.flash_attention import (
    flash_attention,
    flash_attention_varlen,
)

HEADS, WIDTH = 4, 64


@pytest.fixture
def fa2():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("flash_attn")


def sample(*lengths, dtype=torch.bfloat16, device="cpu"):
    generator = torch.Generator().manual_seed(1210)
    return [
        torch.randn(*shape, HEADS, WIDTH, generator=generator).to(device, dtype)
        for shape in lengths
    ]


def math_attention(q, k, v):
    """FP32 attention of one [S, H, D] sample, written out."""
    scores = torch.einsum("qhd,khd->hqk", q, k) / WIDTH**0.5
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)


def error_over_tier(actual, expected, judgment):
    tier = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="attention", dtype=torch.bfloat16
    )
    scale = expected.square().mean().sqrt()
    actual, expected = actual.float() / scale, expected / scale
    return float(((actual - expected).abs() / (tier.atol + tier.rtol * expected.abs())).max())


def check_against_reference(call, tensors, reference):
    """The output and each gradient hold the tier, and wrong values of each one miss it."""
    leaves = [x.detach().requires_grad_() for x in tensors]
    wide = [x.detach().float().requires_grad_() for x in tensors]
    output, expected = call(*leaves), reference(*wide)
    assert output.dtype == torch.bfloat16 and output.shape == expected.shape
    cotangent = sample(tuple(output.shape[:-2]), device="cuda")[0]
    actual = [output, *torch.autograd.grad(output, leaves, cotangent)]
    expected = [expected, *torch.autograd.grad(expected, wide, cotangent.float())]
    for i, (x, ref) in enumerate(zip(actual, expected, strict=True)):
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        assert error_over_tier(x, ref, judgment) <= 1
        for wrong in (x * 0, x * 0.5, x.float() * 1.1, x.flip(0)):
            assert not error_over_tier(wrong, ref, judgment) <= 1


def test_batch_matches_fp32(fa2):
    tensors = sample((3, 96), (3, 32), (3, 32), device="cuda")

    def reference(q, k, v):
        return torch.stack([math_attention(*parts) for parts in zip(q, k, v)])

    check_against_reference(flash_attention, tensors, reference)


def test_varlen_matches_fp32(fa2):
    q_lens, k_lens = [96, 40], [17, 50]
    tensors = sample((136,), (67,), (67,), device="cuda")

    def reference(q, k, v):
        parts = zip(q.split(q_lens), k.split(k_lens), v.split(k_lens))
        return torch.cat([math_attention(*part) for part in parts])

    def call(q, k, v):
        return flash_attention_varlen(q, k, v, q_lens, k_lens)

    check_against_reference(call, tensors, reference)
    with torch.no_grad():
        swapped = flash_attention_varlen(*tensors, q_lens, k_lens[::-1])
        expected = reference(*(x.float() for x in tensors))
    assert error_over_tier(swapped, expected, "forward_accuracy") > 1


def test_same_bits_as_the_vendor_modules(fa2, monkeypatch):
    """Replay the tensors that the pinned modules hand to FlashAttention 2."""
    avatar = pytest.importorskip("longcat_video.modules.avatar.attention")
    shared = pytest.importorskip("longcat_video.modules.attention")
    seen = {}

    def spy(name):
        original = getattr(fa2, name)

        def wrapped(*args, **kwargs):
            output = original(*args, **kwargs)
            seen[name] = (args, kwargs, output)
            return output

        monkeypatch.setattr(fa2, name, wrapped)

    spy("flash_attn_func")
    spy("flash_attn_varlen_func")
    dim = HEADS * WIDTH
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(17)
        attention = avatar.Attention(dim, HEADS, enable_flashattn2=True, cp_split_hw=[1, 1])
        text = shared.MultiHeadCrossAttention(dim, HEADS, enable_flashattn2=True)
        x, cond = torch.randn(2, 48, dim), torch.randn(1, 30, dim)
        attention, text = attention.cuda().bfloat16(), text.cuda().bfloat16()
        x, cond = x.cuda().bfloat16(), cond.cuda().bfloat16()
        attention(x, shape=(3, 4, 4))
        text(x, cond, [18, 12])
        args, _, expected = seen["flash_attn_func"]
        assert torch.equal(flash_attention(*args), expected)
        assert seen["flash_attn_func"][1]["deterministic"] is True
        _, kwargs, expected = seen["flash_attn_varlen_func"]
        q, k, v = (kwargs[name] for name in "qkv")
        assert torch.equal(flash_attention_varlen(q, k, v, [48, 48], [18, 12]), expected)
        assert seen["flash_attn_varlen_func"][1]["deterministic"] is True


def test_wrong_inputs_are_rejected():
    q, k, v = sample((2, 8), (2, 5), (2, 5))
    for wrong, message in [
        ((q.half(), k.half(), v.half()), "bfloat16"),
        ((q.float(), k, v), "q must be"),
        ((q, k.float(), v), "k must be"),
        ((q, k, v.half()), "v must be"),
        ((q, k.to("meta"), v), "k must be bfloat16 on cpu"),
        ((q[0], k[0], v[0]), "4 dimensions"),
        ((q, k, v[:, :4]), "one shape"),
        ((q, k[:1], v[:1]), "batch"),
        ((q, k[:, :, :2], v[:, :, :2]), "heads"),  # FlashAttention would repeat the two heads
        ((q, k[..., :32], v[..., :32]), "heads"),
        ((q[:, :0], k, v), "empty"),
        ((q, k[:, :0], v[:, :0]), "empty"),
    ]:
        with pytest.raises(ValueError, match=message):
            flash_attention(*wrong)


def test_wrong_lengths_are_rejected():
    q, k, v = sample((8,), (5,), (5,))
    for q_lens, k_lens in [
        ([4, 3], [2, 3]),  # does not cover q
        ([4, 4], [2, 4]),  # beyond k
        ([8], [2, 3]),  # another number of samples
        ([4, 4], [5, 0]),
        ([9, -1], [2, 3]),
        ([4.0, 4.0], [2, 3]),
        ([], []),
    ]:
        with pytest.raises(ValueError, match="lengths"):
            flash_attention_varlen(q, k, v, q_lens, k_lens)
    with pytest.raises(ValueError, match="3 dimensions"):
        flash_attention_varlen(q[None], k[None], v[None], [1], [1])


def test_no_other_route_is_taken(monkeypatch):
    tensors = sample((2, 8), (2, 5), (2, 5))
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    with pytest.raises(RuntimeError, match="flash_attn is not installed"):
        flash_attention(*tensors)
    monkeypatch.setitem(sys.modules, "flash_attn", object())
    with pytest.raises(ValueError, match="CUDA"):
        flash_attention(*tensors)
