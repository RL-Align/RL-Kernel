# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the Wan VACE condition embedding (RFC #1353 row 04).

The oracle is ``conv3d`` in FP64, forward and backward. Every tensor and its reference are
divided by the RMS of the reference, then compared under the WS1 ``reduction`` tier.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.cuda.gemm import wan_vace_condition_embed as wvc
from rl_engine.backends.shared.triton.gemm.wan_token_linear import triton_dbias
from rl_engine.reference.gemm.wan_patch_embed import unfold_wan_patches
from rl_engine.reference.gemm.wan_vace_condition_embed import (
    pad_condition_tokens,
    validate_wan_vace_condition,
    wan_vace_condition_embed_reference,
)

BF16, FP32 = torch.bfloat16, torch.float32
TIER = {BF16: (5.0e-2, 2.0e-2), FP32: (1.0e-4, 1.0e-4)}  # atol, rtol

# (N, F, H, W, extra tokens). ``recipe`` has the shape of the ``vace-recipe`` condition.
CASES = {
    "recipe": (1536, 11, 30, 52, 2),
    "width_5120": (5120, 3, 16, 20, 40),
    "three_axes": (1536, 3, 10, 14, 7),
}

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype == BF16 and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _ratio(value: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> float:
    """Largest error as a multiple of the tier limit of ``dtype``; NaN stays NaN."""
    assert value.shape == ref.shape
    atol, rtol = TIER[dtype]
    rms = ref.square().mean().sqrt()
    value, ref = value.double() / rms, ref / rms
    return ((value - ref).abs() / (atol + rtol * ref.abs())).max().item()


def _inputs(case: str, batch: int = 2):
    n, f, h, w, extra = CASES[case]
    gen = torch.Generator("cuda").manual_seed(1353)

    def draw(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, device="cuda") * scale).to(BF16)

    tokens = f * h * w // 4
    condition = draw(batch, 96, f, h, w, scale=(96 * 4) ** -0.5)
    weight, bias = draw(n, 96, 1, 2, 2), draw(n, scale=0.25)
    return condition, weight, bias, draw(batch, tokens + extra, n), tokens


def _run(fn, condition, weight, bias, dy, seq_len, **kwargs):
    """Output and the gradients of condition, weight and bias."""
    leaves = [t.clone().requires_grad_() for t in (condition, weight, bias)]
    y = fn(*leaves, seq_len=seq_len, **kwargs)
    y.backward(dy)
    return [y.detach(), *(t.grad for t in leaves)]


def _assert_in_tier(name: str, value: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    ratio = _ratio(value, ref, dtype)
    print(f"{name} {dtype}: {ratio:.3f} of the limit")
    assert ratio <= 1.0, name
    for factor in (0.0, 0.5, 1.1):
        assert _ratio(value.double() * factor, ref, dtype) > 1.0, (name, factor)


def _reference(condition, weight, bias, dy):
    fp64 = [t.double() for t in (condition, weight, bias, dy)]
    return _run(wan_vace_condition_embed_reference, *fp64, dy.shape[1])


def _wrong_inputs():
    def zeros(*shape: int, dtype: torch.dtype = BF16, device: str = "cpu") -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    return {
        "latent_16ch": (ValueError, "96", dict(c=zeros(1, 16, 2, 4, 6), w=zeros(8, 16, 1, 2, 2))),
        "95_channels": (ValueError, "96", dict(c=zeros(1, 95, 2, 4, 6), w=zeros(8, 95, 1, 2, 2))),
        "weight_16ch": (ValueError, "channels", dict(w=zeros(8, 16, 1, 2, 2))),
        "weight_kernel": (ValueError, "patch_size", dict(w=zeros(8, 96, 2, 2, 2))),
        "condition_4d": (ValueError, "5-D", dict(c=zeros(96, 2, 4, 6))),
        "odd_height": (ValueError, "divisible", dict(c=zeros(1, 96, 2, 5, 6))),
        "odd_width": (ValueError, "divisible", dict(c=zeros(1, 96, 2, 4, 7))),
        "no_frames": (ValueError, "empty", dict(c=zeros(1, 96, 0, 4, 6))),
        "no_samples": (ValueError, "empty", dict(c=zeros(0, 96, 2, 4, 6))),
        "condition_fp32": (TypeError, "bfloat16", dict(c=zeros(1, 96, 2, 4, 6, dtype=FP32))),
        "weight_fp32": (TypeError, "bfloat16", dict(w=zeros(8, 96, 1, 2, 2, dtype=FP32))),
        "bias_fp32": (TypeError, "bfloat16 bias", dict(b=zeros(8, dtype=FP32))),
        "bias_missing": (TypeError, "bfloat16 bias", dict(b=None)),
        "bias_length": (ValueError, "bias", dict(b=zeros(7))),
        "bias_device": (ValueError, "device", dict(b=zeros(8, device="meta"))),
        "seq_len_short": (ValueError, "seq_len", dict(seq_len=11)),
        "seq_len_zero": (ValueError, "seq_len", dict(seq_len=0)),
        "seq_len_bool": (TypeError, "seq_len", dict(seq_len=True)),
        "seq_len_float": (TypeError, "seq_len", dict(seq_len=12.0)),
    }


def _call(fn, **changes):
    inputs = dict(
        c=torch.zeros(1, 96, 2, 4, 6, dtype=BF16),
        w=torch.zeros(8, 96, 1, 2, 2, dtype=BF16),
        b=torch.zeros(8, dtype=BF16),
        seq_len=12,
    )
    inputs.update(changes)
    return fn(inputs["c"], inputs["w"], inputs["b"], seq_len=inputs["seq_len"])


def test_unchanged_inputs_are_valid() -> None:
    """The inputs that ``test_rejects_wrong_inputs`` changes pass the validator."""
    assert _call(validate_wan_vace_condition) == 12
    with pytest.raises(ValueError, match="requires CUDA"):
        _call(wvc.wan_vace_condition_embed)


@pytest.mark.parametrize("name", _wrong_inputs())
def test_rejects_wrong_inputs(name: str) -> None:
    error, match, wrong = _wrong_inputs()[name]
    with pytest.raises(error, match=match):
        _call(wvc.wan_vace_condition_embed, **wrong)


def test_padding_is_appended_zeros() -> None:
    gen = torch.Generator().manual_seed(1353)
    tokens = torch.randn(2, 12, 8, generator=gen).to(BF16)
    assert pad_condition_tokens(tokens, 12) is tokens
    for seq_len in (13, 19):
        # Diffusers 423ab905, transformer_wan_vace.py, lines 330 to 333.
        padding = tokens.new_zeros(2, seq_len - tokens.size(1), tokens.size(2))
        expected = torch.cat([tokens, padding], dim=1)
        assert _same_bits(pad_condition_tokens(tokens, seq_len), expected)
    with pytest.raises(ValueError, match="seq_len"):
        pad_condition_tokens(tokens, 11)


@needs_cuda
@pytest.mark.parametrize("case", CASES)
def test_reduction_tier(case: str) -> None:
    c, w, b, dy, tokens = _inputs(case)
    seq_len = dy.shape[1]
    y, dx, dw, db = _run(wvc.wan_vace_condition_embed, c, w, b, dy, seq_len)
    y_ref, dx_ref, dw_ref, db_ref = _reference(c, w, b, dy)
    assert y.dtype == BF16 and y.is_contiguous()
    assert not y[:, tokens:].view(torch.int16).any()  # +0.0, not -0.0

    # The same launches with an FP32 output. dX is compared per patch.
    patches, grad = unfold_wan_patches(c), dy[:, :tokens].flatten(0, 1).contiguous()
    y_fp32, *grads_fp32_output = _run(
        wvc.wan_vace_condition_embed, c, w, b, dy.float(), seq_len, out_dtype=FP32
    )
    dx_fp32 = wtl.gemm(grad, w.flatten(1), out_dtype=FP32).view_as(patches)
    dw_fp32 = wtl.gemm(grad, patches.flatten(0, 1), a_t=True, out_dtype=FP32).view_as(w)
    db_fp32 = triton_dbias(grad, out_dtype=FP32)

    for name, public, fp32, ref in (
        ("output", y, y_fp32, y_ref),
        ("dX", unfold_wan_patches(dx), dx_fp32, unfold_wan_patches(dx_ref)),
        ("dW", dw, dw_fp32, dw_ref),
        ("dbias", db, db_fp32, db_ref),
    ):
        assert _same_bits(fp32.to(BF16), public), name
        _assert_in_tier(f"{case} {name}", fp32, ref, FP32)
        _assert_in_tier(f"{case} {name}", public, ref, BF16)

    # An FP32 output takes another backward kernel. Its gradients are BF16 too.
    for name, value, ref in zip(("dX", "dW", "dbias"), grads_fp32_output, (dx_ref, dw_ref, db_ref)):
        assert value.dtype == BF16, name
        _assert_in_tier(f"{case} {name} of the FP32 output", value, ref, BF16)


@needs_cuda
@pytest.mark.parametrize("control", ["swapped", "front", "bias_padding"])
def test_named_controls_fail(monkeypatch: pytest.MonkeyPatch, control: str) -> None:
    c, w, b, dy, _ = _inputs("three_axes")
    refs = _reference(c, w, b, dy)
    graded = ("output",)
    if control == "swapped":  # kept content is channels 0-15, changed content 16-31
        c = torch.cat([c[:, 16:32], c[:, :16], c[:, 32:]], dim=1)
    elif control == "front":
        graded = ("output", "dX", "dW")
        monkeypatch.setattr(
            wvc, "pad_condition_tokens", lambda t, n: F.pad(t, (0, 0, n - t.shape[1], 0))
        )
    else:  # what zero latent frames give when they are added before the projection
        monkeypatch.setattr(
            wvc,
            "pad_condition_tokens",
            lambda t, n: torch.cat([t, b.expand(t.shape[0], n - t.shape[1], -1)], dim=1),
        )
    wrong = _run(wvc.wan_vace_condition_embed, c, w, b, dy, dy.shape[1])
    for name, value, ref in zip(graded, wrong, refs):
        ratio = _ratio(value, ref, BF16)
        print(f"{control} {name}: {ratio:.1f} times the limit")
        assert ratio > 10.0, name


@needs_cuda
def test_sample_alone_equals_sample_in_batch() -> None:
    # 105 tokens per sample: samples 1 to 3 do not start at a multiple of 64 rows.
    c, w, b, dy, tokens = _inputs("three_axes", batch=4)
    seq_len = dy.shape[1]
    y, dx, _, _ = _run(wvc.wan_vace_condition_embed, c, w, b, dy, seq_len)
    for i in range(4):
        one = slice(i, i + 1)
        y_one, dx_one, _, _ = _run(wvc.wan_vace_condition_embed, c[one], w, b, dy[one], seq_len)
        assert _same_bits(y[one], y_one) and _same_bits(dx[one], dx_one), i
        assert all(not torch.equal(y[i], y[j]) for j in range(i)), i

    # Flip the sign bit of the largest value of sample 1, in the condition and in dY. A flip in
    # the padded part of dY would change nothing.
    c_flip, dy_flip = c.clone(), dy.clone()
    for t in (c_flip[1], dy_flip[1, :tokens]):
        flat = t.view(-1)
        flat[flat.float().abs().argmax()] *= -1
    y_flip, dx_flip, _, _ = _run(wvc.wan_vace_condition_embed, c_flip, w, b, dy_flip, seq_len)
    for i in range(4):
        assert _same_bits(y[i], y_flip[i]) == (i != 1), i
        assert _same_bits(dx[i], dx_flip[i]) == (i != 1), i


@needs_cuda
def test_padding_takes_no_gradient() -> None:
    c, w, b, dy, tokens = _inputs("three_axes")
    expected = _run(wvc.wan_vace_condition_embed, c, w, b, dy[:, :tokens], tokens)
    assert expected[0].shape[1] == tokens
    dy[:, tokens:] = float("nan")
    padded = _run(wvc.wan_vace_condition_embed, c, w, b, dy, dy.shape[1])
    assert _same_bits(padded[0][:, :tokens], expected[0])
    for name, got, want in zip(("dX", "dW", "dbias"), padded[1:], expected[1:]):
        assert want.isfinite().all() and _same_bits(got, want), name
