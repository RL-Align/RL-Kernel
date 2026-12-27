# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Wan 2.1/2.2 3D patch embedding via Row 07 linear (RFC #1352 row 09).

WS1 accuracy tier: ``reduction`` (BF16: atol=5e-2, rtol=2e-2; FP32: atol=1e-4, rtol=1e-4).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.gemm import wan_patch_embed as wpe
from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.reference.gemm.wan_patch_embed import (
    validate_wan_patch_embed,
    wan_patch_embed_reference_fp32,
)

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)

# (label, C_in, C_out, F, H, W) covering 16ch (Wan 1.3B/14B), 48ch (Wan 5B), 36ch (I2V).
WAN_PATCH_SHAPES = [
    ("wan13_16ch", 16, 1536, 4, 32, 40),
    ("wan5b_48ch", 48, 3072, 4, 24, 32),
    ("wan14b_16ch", 16, 5120, 2, 24, 32),
    ("wani2v_36ch", 36, 5120, 2, 16, 24),
]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _make_inputs(
    c_in: int,
    c_out: int,
    f_in: int,
    h_in: int,
    w_in: int,
    *,
    batch: int = 2,
    bias_dtype: torch.dtype | None = torch.float32,
    seed: int = 909,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k = c_in * 1 * 2 * 2
    x = torch.randn(
        (batch, c_in, f_in, h_in, w_in), generator=gen, device="cuda", dtype=torch.float32
    )
    x = (x * (k**-0.5)).to(torch.bfloat16)
    w = torch.randn((c_out, c_in, 1, 2, 2), generator=gen, device="cuda", dtype=torch.bfloat16)
    b = None
    if bias_dtype is not None:
        b = (torch.randn((c_out,), generator=gen, device="cuda", dtype=torch.float32) * 0.25).to(
            bias_dtype
        )
    dy = torch.randn(
        (batch, f_in * (h_in // 2) * (w_in // 2), c_out),
        generator=gen,
        device="cuda",
        dtype=torch.bfloat16,
    )
    return x, w, b, dy


class TestValidation:
    def test_rejects_invalid_shapes_and_dtypes(self) -> None:
        x = torch.zeros(1, 16, 2, 8, 8, dtype=torch.bfloat16)
        w = torch.zeros(64, 16, 1, 2, 2, dtype=torch.bfloat16)
        assert validate_wan_patch_embed(x, w) == (1, 16, 64, 2, 4, 4)

        with pytest.raises(ValueError, match="divisible"):
            validate_wan_patch_embed(torch.zeros(1, 16, 2, 7, 8, dtype=torch.bfloat16), w)
        with pytest.raises(ValueError, match="patch_size"):
            validate_wan_patch_embed(x, torch.zeros(64, 16, 2, 2, 2, dtype=torch.bfloat16))
        with pytest.raises(TypeError, match="bfloat16"):
            validate_wan_patch_embed(x.float(), w)
        with pytest.raises(ValueError, match="bias"):
            validate_wan_patch_embed(x, w, torch.zeros(32, dtype=torch.float32))
        with pytest.raises(ValueError, match="output_layout"):
            validate_wan_patch_embed(x, w, output_layout="invalid")


@pytest.mark.parametrize(("name", "c_in", "c_out", "f_in", "h_in", "w_in"), WAN_PATCH_SHAPES)
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
def test_matches_fp32_conv3d_fwd_bwd_and_quack_triton_bitwise(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    c_in: int,
    c_out: int,
    f_in: int,
    h_in: int,
    w_in: int,
    bias_dtype: torch.dtype | None,
) -> None:
    _require_cuda()
    x0, w0, b0, dy = _make_inputs(
        c_in, c_out, f_in, h_in, w_in, bias_dtype=bias_dtype, seed=len(name) + c_in + c_out
    )

    # Pure FP32 conv3d reference with TF32 disabled on both matmul and cuDNN.
    x_ref = x0.detach().float().requires_grad_(True)
    w_ref = w0.detach().float().requires_grad_(True)
    b_ref = b0.detach().float().requires_grad_(True) if b0 is not None else None
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        y_ref = (
            torch.nn.functional.conv3d(x_ref, w_ref, b_ref, stride=(1, 2, 2))
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    y_ref.backward(dy.float())
    torch.testing.assert_close(
        wan_patch_embed_reference_fp32(x0, w0, b0, output_layout="tokens"),
        y_ref.detach(),
        **WS1_RED_FP32,
    )

    # Triton path
    monkeypatch.setenv(wtl.ENV, "triton")
    wtl._resolve.cache_clear()
    x_t = x0.clone().requires_grad_(True)
    w_t = w0.clone().requires_grad_(True)
    b_t = b0.clone().requires_grad_(True) if b0 is not None else None
    y_t = wpe.wan_patch_embed(x_t, w_t, b_t, output_layout="tokens")
    y_t.backward(dy)

    # Pre-rounding FP32 forward check + single-cast BF16 bit equality.
    y_tf = wpe.wan_patch_embed(x0, w0, b0, out_dtype=torch.float32, output_layout="tokens")
    torch.testing.assert_close(y_tf, y_ref.detach(), **WS1_RED_FP32)
    assert torch.equal(_bits(y_t.detach()), _bits(y_tf.to(torch.bfloat16)))

    torch.testing.assert_close(y_t.float(), y_ref.detach(), **WS1_RED_BF16)
    torch.testing.assert_close(x_t.grad.float(), x_ref.grad, **WS1_RED_BF16)
    # Scale dW and db to RMS ~ 1 before comparing against WS1 reduction tier.
    w_scale = float(w_ref.grad.pow(2).mean().sqrt().item())
    assert w_scale > 0.0
    torch.testing.assert_close(w_t.grad.float() / w_scale, w_ref.grad / w_scale, **WS1_RED_BF16)
    if b_t is not None:
        b_scale = float(b_ref.grad.pow(2).mean().sqrt().item())
        assert b_scale > 0.0
        tol = WS1_RED_FP32 if bias_dtype == torch.float32 else WS1_RED_BF16
        torch.testing.assert_close(b_t.grad.float() / b_scale, b_ref.grad / b_scale, **tol)

    # If quack is available and selected on this GPU, verify bitwise equality vs Triton.
    monkeypatch.setenv(wtl.ENV, "auto")
    wtl._resolve.cache_clear()
    if wtl.backend(x0.device) == "quack":
        x_q = x0.clone().requires_grad_(True)
        w_q = w0.clone().requires_grad_(True)
        b_q = b0.clone().requires_grad_(True) if b0 is not None else None
        y_q = wpe.wan_patch_embed(x_q, w_q, b_q, output_layout="tokens")
        y_q.backward(dy)
        assert torch.equal(_bits(y_q.detach()), _bits(y_t.detach()))
        assert torch.equal(_bits(x_q.grad), _bits(x_t.grad))
        assert torch.equal(_bits(w_q.grad), _bits(w_t.grad))
        if b_q is not None:
            assert torch.equal(_bits(b_q.grad), _bits(b_t.grad))


@pytest.mark.parametrize("c_in", [16, 48])
def test_channel_last_flatten_order_negative_control(c_in: int) -> None:
    """Flattening patches in (pT, pH, pW, C) order instead of (C, pT, pH, pW) must fail."""
    _require_cuda()
    x, w, b, _ = _make_inputs(c_in, 1536, 2, 16, 16, bias_dtype=torch.float32, seed=c_in * 7)
    y_ref = wan_patch_embed_reference_fp32(x, w, b, output_layout="tokens")
    y_good = wpe.wan_patch_embed(x, w, b, output_layout="tokens")
    torch.testing.assert_close(y_good.float(), y_ref, **WS1_RED_BF16)

    # Wrong channel-last patch flatten order: (pT, pH, pW, C) instead of (C, pT, pH, pW).
    bsz, c, f_in, h_in, w_in = x.shape
    patches_wrong = (
        x.reshape(bsz, c, f_in, 1, h_in // 2, 2, w_in // 2, 2)
        .permute(0, 2, 4, 6, 3, 5, 7, 1)
        .contiguous()
        .reshape(bsz, f_in * (h_in // 2) * (w_in // 2), c * 4)
    )
    y_wrong = wtl.wan_token_linear(patches_wrong, w.reshape(1536, c * 4), b)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_wrong.float(), y_ref, **WS1_RED_BF16)
    max_diff = (y_wrong.float() - y_ref).abs().max().item()
    assert max_diff >= 10.0 * WS1_RED_BF16["atol"]


def test_ncdhw_layout_and_batch_invariance() -> None:
    _require_cuda()
    x, w, b, dy_tok = _make_inputs(48, 3072, 2, 16, 16, batch=4, seed=4242)
    y_ref_ncdhw = wan_patch_embed_reference_fp32(x, w, b, output_layout="ncdhw")
    y_ncdhw = wpe.wan_patch_embed(x, w, b, output_layout="ncdhw")
    assert y_ncdhw.shape == y_ref_ncdhw.shape
    torch.testing.assert_close(y_ncdhw.float(), y_ref_ncdhw, **WS1_RED_BF16)

    # Batch invariance: sample b=2 alone vs inside B=4 is bitwise identical for output and dX.
    xf = x.clone().requires_grad_(True)
    wf = w.clone()
    bf = b.clone()
    yf = wpe.wan_patch_embed(xf, wf, bf, output_layout="tokens")
    yf.backward(dy_tok)

    x1 = x[2:3].clone().requires_grad_(True)
    y1 = wpe.wan_patch_embed(x1, wf, bf, output_layout="tokens")
    y1.backward(dy_tok[2:3])

    assert torch.equal(_bits(yf[2:3].detach()), _bits(y1.detach()))
    assert torch.equal(_bits(xf.grad[2:3]), _bits(x1.grad))


def test_output_token_order_three_distinct_axes_negative_controls() -> None:
    """Output token order must be (F', H', W'); swapping any two axes fails."""
    _require_cuda()
    # F'=3, H'=5, W'=7 -> input (F=3, H=10, W=14): all three output axes differ.
    f_out, h_out, w_out = 3, 5, 7
    x, w, b, _ = _make_inputs(16, 1536, f_out, h_out * 2, w_out * 2, batch=2, seed=919)
    y_ref = wan_patch_embed_reference_fp32(x, w, b, output_layout="tokens")
    y_good = wpe.wan_patch_embed(x, w, b, output_layout="tokens")
    torch.testing.assert_close(y_good.float(), y_ref, **WS1_RED_BF16)

    y_5d = y_good.reshape(2, f_out, h_out, w_out, 1536)
    for perm in ((0, 2, 1, 3, 4), (0, 1, 3, 2, 4), (0, 3, 2, 1, 4)):
        y_swapped = y_5d.permute(*perm).contiguous().reshape(2, f_out * h_out * w_out, 1536)
        with pytest.raises(AssertionError):
            torch.testing.assert_close(y_swapped.float(), y_ref, **WS1_RED_BF16)
