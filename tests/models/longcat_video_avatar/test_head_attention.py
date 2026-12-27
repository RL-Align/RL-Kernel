# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The head split, head norm and attention calls that the three LongCat attentions share.

The BF16 tier does not see where the head norm rounds, so BF16 is compared by its bits.
"""

import sys

import pytest
import torch

from rl_engine.models.longcat_video_avatar.head_attention import (
    HeadRMSNorm,
    attend,
    attend_packed,
    split_heads,
)
from tests.models.longcat_video_avatar.test_block_mlp import tier_ratio
from tests.models.longcat_video_avatar.test_modulation import (
    BF16,
    FP32,
    FP64,
    check_tiers,
    draw,
    ratio,
    reference,
    run,
)

BATCH, HEADS, HEAD_DIM = 2, 4, 128


def norm_weight(seed, device, dtype=BF16):
    """Values in the range of the released norms, because weights of 1 hide the order of casts."""
    values = torch.rand(HEAD_DIM, generator=torch.Generator().manual_seed(seed))
    return (0.6 + 1.5 * values).to(BF16).to(device, dtype)


def head_norm(x, weight):
    with torch.device("meta"):
        norm = HeadRMSNorm(HEAD_DIM)
    assert [name for name, _ in norm.named_parameters()] == ["weight"]
    return torch.func.functional_call(norm, {"weight": weight}, (x,))


def reference_norm(x, weight, eps=1e-6):
    return x / (x.square().mean(-1, keepdim=True) + eps).sqrt() * weight


def pinned_norm(x, weight):
    blocks = pytest.importorskip("longcat_video.modules.blocks")
    norm = blocks.RMSNorm_FP32(HEAD_DIM, eps=1e-6)
    return torch.func.functional_call(norm, {"weight": weight}, (x,))


def written_out_norm(x, weight):
    wide = x.float()
    normed = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
    return normed.type_as(x) * weight


def norm_rounded_once(x, weight):
    wide = x.float()
    return (wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6) * weight).type_as(x)


def norm_in_bf16(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight


def same_bits(x, y):
    assert x.dtype == y.dtype == BF16 and x.shape == y.shape
    return x.view(torch.int16) == y.view(torch.int16)


@pytest.mark.parametrize("rms", [1.0, 2.0**-10])
def test_head_norm_meets_the_fp32_tier(device, rms):
    """At an RMS of 2^-10 the mean square is about ``eps``, so a wrong ``eps`` is seen."""
    x = draw(1, BATCH, HEADS, 24, HEAD_DIM, rms=rms, dtype=BF16).to(device, FP32)
    inputs = x, norm_weight(2, device, FP32)
    cotangent = draw(3, *x.shape).to(device)
    actual = run(head_norm, inputs, cotangent)
    expected = reference(reference_norm, inputs, cotangent)
    check_tiers(actual, expected, ["reduction"] * 3)
    if rms < 1:
        for eps in (0, 1e-8, 1e-5):
            wrong = reference_norm(*(z.to(FP64) for z in inputs), eps).to(FP32)
            assert ratio(wrong, expected[0]) > 1, eps


@pytest.mark.parametrize("wanted", [pinned_norm, written_out_norm])
def test_head_norm_matches_bits(device, wanted):
    x = draw(1, BATCH, HEADS, 24, HEAD_DIM, dtype=BF16).to(device)
    inputs = x, norm_weight(2, device)
    cotangent = draw(3, *x.shape, dtype=BF16).to(device)
    expected = run(wanted, inputs, cotangent)
    for actual, right in zip(run(head_norm, inputs, cotangent), expected, strict=True):
        assert same_bits(actual, right).all()
    for wrong in (norm_rounded_once, norm_in_bf16):
        assert not same_bits(wrong(*inputs), expected[0]).all(), wrong.__name__


def test_split_heads():
    x = torch.arange(2 * 5 * 24).view(2, 5, 24)
    for parts in (1, 2, 3):
        heads = split_heads(x, 4, parts)
        assert type(heads) is tuple and len(heads) == parts
        size = 24 // (4 * parts)
        for i, part in enumerate(heads):
            assert part.shape == (2, 4, 5, size)
            assert part.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()  # a view
            for head in range(4):
                start = (i * 4 + head) * size
                assert torch.equal(part[:, head], x[..., start : start + size])


@pytest.mark.parametrize("call", [attend, attend_packed])
def test_attention_calls(device, request, call):
    """Two samples with fewer keys than queries, as FlashAttention gets them.

    On the CPU this tests the layout only, in FP32 and with a softmax in place of FlashAttention.
    """
    if device.type == "cuda":
        pytest.importorskip("flash_attn")
    else:
        request.getfixturevalue("softmax_attention")
    dtype, wide = {"cuda": (BF16, FP32), "cpu": (FP32, FP64)}[device.type]
    shapes = [(BATCH, HEADS, tokens, HEAD_DIM) for tokens in (96, 32, 32)]
    inputs = [draw(s, *z, dtype=BF16).to(device, dtype) for s, z in enumerate(shapes)]
    cotangent = draw(3, BATCH, 96, HEADS * HEAD_DIM, dtype=BF16).to(device, dtype)

    def attention(q, k, v):
        samples = []
        for q, k, v in zip(q, k, v):
            scores = torch.einsum("hqd,hkd->hqk", q, k) / HEAD_DIM**0.5
            heads = torch.einsum("hqk,hkd->hqd", scores.softmax(-1), v)
            samples.append(torch.cat(list(heads), -1))
        return torch.stack(samples)

    actual = run(call, inputs, cotangent)
    expected = run(attention, [x.to(wide) for x in inputs], cotangent)
    for i, (x, right) in enumerate(zip(actual, expected, strict=True)):
        assert x.dtype == dtype
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        error = tier_ratio(x, right, "attention", judgment)
        print(f"{call.__name__} {device.type} {('output', 'dQ', 'dK', 'dV')[i]}: {error:.3f}")
        assert error <= 1, i
        for wrong in (x * 0, x * 0.5, x * 1.1, x.flip(0)):
            assert tier_ratio(wrong, right, "attention", judgment) > 1, i
    exchanged = actual[0].unflatten(-1, (HEADS, -1)).transpose(1, 2).reshape(actual[0].shape)
    assert tier_ratio(exchanged, expected[0], "attention") > 1


def test_wrong_inputs_are_refused(monkeypatch):
    x = torch.zeros(2, 4, 6, 8, dtype=BF16)
    norm = HeadRMSNorm(8)
    for module, state, message in [
        (norm.to(BF16), x.float(), "dtype"),
        (norm.to(BF16), x.half(), "dtype"),
        (norm.to(BF16), x[..., :1], "8 values"),  # the weight would be broadcast
    ]:
        with pytest.raises(ValueError, match=message):
            module(state)
    for dtype, state in [(FP32, x), (torch.float16, x.half()), (FP64, x.double())]:
        with pytest.raises(ValueError, match="dtype"):
            HeadRMSNorm(8).to(dtype)(state)

    for state, heads, parts in [
        (x, 4, 1),
        (x[0, 0], 4, 1),
        (x[0], 3, 1),
        (x[0], 4, 3),
        (x[0], 0, 1),
        (x[0], -4, 1),
        (x[0], 4, 0),
    ]:
        with pytest.raises(ValueError, match="cannot split"):
            split_heads(state, heads, parts)

    q, k = x, x[:, :, :3]
    for call in (attend, attend_packed):
        for wrong, message in [
            ((q.float(), k.float(), k.float()), "bfloat16"),
            ((q, k, k.float()), "v must be bfloat16"),
            ((q[0], k[0], k[0]), "4 dimensions"),
            ((q[0, 0], k[0, 0], k[0, 0]), "4 dimensions"),
            ((q, k[:1], k[:1]), "batch|lengths"),
            ((q, k, k[:, :, :2]), "one shape"),
            ((q, k[:, :2], k[:, :2]), "heads"),
            ((q, k[:, :, :0], k[:, :, :0]), "empty|lengths"),
        ]:
            with pytest.raises(ValueError, match=message):
                call(*wrong)
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "flash_attn", object())
            with pytest.raises(ValueError, match="CUDA"):
                call(q, k, k)
            patch.setitem(sys.modules, "flash_attn", None)
            with pytest.raises(RuntimeError, match="not installed"):
                call(q, k, k)
    k, v = torch.zeros(3, 4, 4, 8, dtype=BF16), x  # packed, both have 12 tokens
    with pytest.raises(ValueError, match="one shape"):
        attend_packed(x, v, k)
