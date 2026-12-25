# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview FP32 I/O adapters (RFC #1114 row 48)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.model_specific.magi2 import fp32_io_adapters as adapters
from rl_engine.reference.model_specific.magi2.fp32_io_adapters import (
    ADAPTER_DIM,
    AUDIO_IN_CHANNELS,
    MODALITY_AUDIO,
    MODALITY_TEXT,
    MODALITY_TIME,
    MODALITY_VIDEO,
    TEXT_IN_CHANNELS,
    TIME_CHANNEL_DIM,
    VIDEO_IN_CHANNELS,
    magi2_post_adapter_reference_fp32,
    magi2_pre_adapter_reference_fp32,
    sinusoidal_embedding_1d_fp32,
)

WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _make_pre_inputs(
    *,
    adapter_dim: int = ADAPTER_DIM,
    video_c: int = VIDEO_IN_CHANNELS,
    audio_c: int = AUDIO_IN_CHANNELS,
    text_c: int = TEXT_IN_CHANNELS,
    seed: int = 48,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    mod = torch.tensor(
        [
            MODALITY_VIDEO,
            MODALITY_VIDEO,
            MODALITY_AUDIO,
            MODALITY_TEXT,
            MODALITY_TIME,
            MODALITY_VIDEO,
            MODALITY_AUDIO,
            MODALITY_TEXT,
        ],
        device="cuda",
        dtype=torch.int64,
    )
    t_len = mod.shape[0]
    timesteps = torch.tensor([0.5, 0.25, 0.5, 0.0, 0.75, 0.0, 0.125, 0.0], device="cuda")
    x = torch.randn((t_len, text_c), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    vw = (
        torch.randn((adapter_dim, video_c), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    )
    vb = torch.randn((adapter_dim,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    aw = (
        torch.randn((adapter_dim, audio_c), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    )
    ab = torch.randn((adapter_dim,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    tw = (
        torch.randn((adapter_dim, text_c), generator=gen, device="cuda", dtype=torch.float32) * 0.05
    )
    tb = torch.randn((adapter_dim,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    dy = torch.randn((t_len, adapter_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    return x, mod, timesteps, vw, vb, aw, ab, tw, tb, dy


def _make_post_inputs(
    *,
    adapter_dim: int = ADAPTER_DIM,
    video_c: int = VIDEO_IN_CHANNELS,
    audio_c: int = AUDIO_IN_CHANNELS,
    seed: int = 148,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    mod = torch.tensor(
        [
            MODALITY_VIDEO,
            MODALITY_AUDIO,
            MODALITY_TEXT,
            MODALITY_VIDEO,
            MODALITY_AUDIO,
            MODALITY_VIDEO,
        ],
        device="cuda",
        dtype=torch.int64,
    )
    t_len = mod.shape[0]
    x = torch.randn((t_len, adapter_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    vnw = torch.randn((adapter_dim,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    vow = (
        torch.randn((video_c, adapter_dim), generator=gen, device="cuda", dtype=torch.float32)
        * 0.05
    )
    anw = torch.randn((adapter_dim,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    aow = (
        torch.randn((audio_c, adapter_dim), generator=gen, device="cuda", dtype=torch.float32)
        * 0.05
    )
    dy = (
        torch.randn(
            (t_len, max(video_c, audio_c)), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.2
    )
    return x, mod, vnw, vow, anw, aow, dy


def test_full_magi2_pre_adapter_fwd_bwd_and_batch_invariance() -> None:
    _require_cuda()
    x0, mod, ts, vw0, vb0, aw0, ab0, tw0, tb0, dy = _make_pre_inputs()

    # Pure FP32 reference
    xr = x0.clone().requires_grad_(True)
    vwr, vbr = vw0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
    awr, abr = aw0.clone().requires_grad_(True), ab0.clone().requires_grad_(True)
    twr, tbr = tw0.clone().requires_grad_(True), tb0.clone().requires_grad_(True)
    y_ref = magi2_pre_adapter_reference_fp32(xr, mod, ts, vwr, vbr, awr, abr, twr, tbr)
    y_ref.backward(dy)

    # Strict CUDA/Triton path
    xg = x0.clone().requires_grad_(True)
    vwg, vbg = vw0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
    awg, abg = aw0.clone().requires_grad_(True), ab0.clone().requires_grad_(True)
    twg, tbg = tw0.clone().requires_grad_(True), tb0.clone().requires_grad_(True)
    y_got = adapters.magi2_pre_adapter(xg, mod, ts, vwg, vbg, awg, abg, twg, tbg)
    y_got.backward(dy)

    assert y_got.dtype == torch.float32 and y_got.shape == (mod.shape[0], ADAPTER_DIM)
    torch.testing.assert_close(y_got.detach(), y_ref.detach(), **WS1_RED_FP32)
    # First 64 channels overwritten with sinusoidal embedding => zero bias and weight grad on [:64].
    assert torch.all(vbg.grad[:TIME_CHANNEL_DIM] == 0.0)
    assert torch.all(abg.grad[:TIME_CHANNEL_DIM] == 0.0)
    assert torch.all(tbg.grad[:TIME_CHANNEL_DIM] == 0.0)
    assert torch.all(vwg.grad[:TIME_CHANNEL_DIM] == 0.0)
    assert torch.all(awg.grad[:TIME_CHANNEL_DIM] == 0.0)
    assert torch.all(twg.grad[:TIME_CHANNEL_DIM] == 0.0)
    for got_g, ref_g in (
        (xg.grad, xr.grad),
        (vwg.grad, vwr.grad),
        (vbg.grad, vbr.grad),
        (awg.grad, awr.grad),
        (abg.grad, abr.grad),
        (twg.grad, twr.grad),
        (tbg.grad, tbr.grad),
    ):
        s = _rms(ref_g)
        assert s > 0.0
        torch.testing.assert_close(got_g / s, ref_g / s, **WS1_RED_FP32)

    # Batch invariance: each modality sample alone vs in packed batch matches bitwise.
    for row_idx in (0, 2, 3):  # video, audio, text
        x1 = x0[row_idx : row_idx + 1].clone().requires_grad_(True)
        y1 = adapters.magi2_pre_adapter(
            x1, mod[row_idx : row_idx + 1], ts[row_idx : row_idx + 1], vw0, vb0, aw0, ab0, tw0, tb0
        )
        y1.backward(dy[row_idx : row_idx + 1])
        assert torch.equal(_bits(y_got[row_idx : row_idx + 1].detach()), _bits(y1.detach()))
        assert torch.equal(_bits(xg.grad[row_idx : row_idx + 1]), _bits(x1.grad))


def test_full_magi2_post_adapter_fwd_bwd_and_batch_invariance() -> None:
    _require_cuda()
    x0, mod, vnw0, vow0, anw0, aow0, dy = _make_post_inputs()

    xr = x0.clone().requires_grad_(True)
    vnwr, vowr = vnw0.clone().requires_grad_(True), vow0.clone().requires_grad_(True)
    anwr, aowr = anw0.clone().requires_grad_(True), aow0.clone().requires_grad_(True)
    y_ref = magi2_post_adapter_reference_fp32(xr, mod, vnwr, vowr, anwr, aowr)
    y_ref.backward(dy)

    xg = x0.clone().requires_grad_(True)
    vnwg, vowg = vnw0.clone().requires_grad_(True), vow0.clone().requires_grad_(True)
    anwg, aowg = anw0.clone().requires_grad_(True), aow0.clone().requires_grad_(True)
    y_got = adapters.magi2_post_adapter(xg, mod, vnwg, vowg, anwg, aowg)
    y_got.backward(dy)

    assert y_got.dtype == torch.float32 and y_got.shape == (mod.shape[0], AUDIO_IN_CHANNELS)
    # Text row (index 2) produces exact zero output and zero grad.
    assert torch.all(y_got[2] == 0.0)
    assert torch.all(xg.grad[2] == 0.0)
    torch.testing.assert_close(y_got.detach(), y_ref.detach(), **WS1_RED_FP32)
    for got_g, ref_g in (
        (xg.grad, xr.grad),
        (vnwg.grad, vnwr.grad),
        (vowg.grad, vowr.grad),
        (anwg.grad, anwr.grad),
        (aowg.grad, aowr.grad),
    ):
        s = _rms(ref_g)
        assert s > 0.0
        torch.testing.assert_close(got_g / s, ref_g / s, **WS1_RED_FP32)

    # Batch invariance for video and audio rows.
    for row_idx in (0, 1):
        x1 = x0[row_idx : row_idx + 1].clone().requires_grad_(True)
        y1 = adapters.magi2_post_adapter(x1, mod[row_idx : row_idx + 1], vnw0, vow0, anw0, aow0)
        y1.backward(dy[row_idx : row_idx + 1])
        assert torch.equal(_bits(y_got[row_idx : row_idx + 1].detach()), _bits(y1.detach()))
        assert torch.equal(_bits(xg.grad[row_idx : row_idx + 1]), _bits(x1.grad))


def test_negative_controls_bf16_missing_time_emb_and_rmsnorm_bias1() -> None:
    _require_cuda()
    x0, mod, ts, vw0, vb0, aw0, ab0, tw0, tb0, _ = _make_pre_inputs(
        adapter_dim=256, video_c=48, audio_c=64, text_c=128
    )

    # 1. BF16 cast rejected in strict API AND numerically fails WS1 FP32 tier.
    with pytest.raises(TypeError, match="float32"):
        adapters.magi2_pre_adapter(x0.bfloat16(), mod, ts, vw0, vb0, aw0, ab0, tw0, tb0)
    with pytest.raises(TypeError, match="float32"):
        adapters.magi2_pre_adapter(x0, mod, ts, vw0.bfloat16(), vb0, aw0, ab0, tw0, tb0)
    y_fp32 = magi2_pre_adapter_reference_fp32(x0, mod, ts, vw0, vb0, aw0, ab0, tw0, tb0)
    y_bf16_proj = F.linear(x0[0:1, :48].bfloat16(), vw0.bfloat16(), vb0.bfloat16()).float()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_bf16_proj[:, 64:], y_fp32[0:1, 64:], **WS1_RED_FP32)

    # 2. Missing 64-channel sinusoidal timestep overwrite fails WS1 FP32 tier >> 10x.
    raw_proj = F.linear(x0[0:1, :48], vw0, vb0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(raw_proj[:, :64], y_fp32[0:1, :64], **WS1_EW_FP32)
    assert (raw_proj[:, :64] - y_fp32[0:1, :64]).abs().max().item() >= 10.0 * WS1_EW_FP32["atol"]
    assert torch.equal(_bits(y_fp32[:, :64]), _bits(sinusoidal_embedding_1d_fp32(64, ts)))

    # 3. Non-zero timestep on text row rejected.
    bad_ts = ts.clone()
    bad_ts[3] = 0.5
    with pytest.raises(ValueError, match="timestep 0.0"):
        adapters.magi2_pre_adapter(x0, mod, bad_ts, vw0, vb0, aw0, ab0, tw0, tb0)

    # 4. Missing weight_bias=1.0 in PostAdapter RMSNorm fails WS1 FP32 tier >> 10x.
    px, pmod, vnw, vow, anw, aow, _ = _make_post_inputs(adapter_dim=256)
    py_good = adapters.magi2_post_adapter(px, pmod, vnw, vow, anw, aow)
    rstd = torch.rsqrt(px[0:1].pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    py_no_bias1 = F.linear(px[0:1] * rstd * vnw, vow, None)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(py_no_bias1, py_good[0:1, :48], **WS1_EW_FP32)


def test_time_embedding_independent_formula_and_pinned_values() -> None:
    """Verify the 64-ch timestep overwrite against an independent copy of SandAI's formula."""
    _require_cuda()
    x0, mod, ts, vw0, vb0, aw0, ab0, tw0, tb0, _ = _make_pre_inputs(
        adapter_dim=256, video_c=48, audio_c=64, text_c=128
    )
    y = adapters.magi2_pre_adapter(x0, mod, ts, vw0, vb0, aw0, ab0, tw0, tb0)

    # Independent copy of SandAI sinusoidal_embedding_1d (pos * 1000.0, [cos, sin]).
    half = TIME_CHANNEL_DIM // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(0, half, dtype=torch.float32, device=ts.device)
        / float(half)
    )
    args = (ts.float() * 1000.0)[:, None] * freqs[None, :]
    expected = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    assert torch.equal(_bits(y[:, :TIME_CHANNEL_DIM]), _bits(expected))

    # Pinned scalar spot checks for t=0.5 (row 0), t=0.25 (row 1), t=0.0 (row 3).
    assert abs(float(y[0, 0].item()) - math.cos(500.0)) < 1e-5
    assert abs(float(y[0, half].item()) - math.sin(500.0)) < 1e-5
    assert abs(float(y[1, 1].item()) - math.cos(250.0 * (10000.0 ** (-1.0 / 32.0)))) < 1e-5
    assert abs(float(y[1, half + 1].item()) - math.sin(250.0 * (10000.0 ** (-1.0 / 32.0)))) < 1e-5
    assert torch.all(y[3, :half] == 1.0)
    assert torch.all(y[3, half:TIME_CHANNEL_DIM] == 0.0)


@pytest.mark.parametrize("large_m", [2048, 2049, 4500])
def test_large_batch_bitwise_invariance_across_splitk_chunk_boundary(large_m: int) -> None:
    """Rows must keep identical bits across M=8, 2048, 2049, and 4500 (split-K chunk boundary)."""
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(4848)
    n_probe = 8

    # 1. PostAdapter forward (K=12288, N=48/64 -> split-K path).
    vnw = torch.randn((ADAPTER_DIM,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    vow = (
        torch.randn(
            (VIDEO_IN_CHANNELS, ADAPTER_DIM), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.05
    )
    anw = torch.randn((ADAPTER_DIM,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    aow = (
        torch.randn(
            (AUDIO_IN_CHANNELS, ADAPTER_DIM), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.05
    )
    x_post_big = (
        torch.randn((large_m, ADAPTER_DIM), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    )
    mod_post_big = torch.full((large_m,), MODALITY_VIDEO, device="cuda", dtype=torch.int64)
    mod_post_big[1] = MODALITY_AUDIO
    mod_post_big[4] = MODALITY_AUDIO

    y_post_small = adapters.magi2_post_adapter(
        x_post_big[:n_probe], mod_post_big[:n_probe], vnw, vow, anw, aow
    )
    y_post_big = adapters.magi2_post_adapter(x_post_big, mod_post_big, vnw, vow, anw, aow)
    assert torch.equal(_bits(y_post_small), _bits(y_post_big[:n_probe]))

    # 2. PreAdapter backward input gradient (dX = dY @ W has K=12288, N=48/64 -> split-K path).
    vw = (
        torch.randn(
            (ADAPTER_DIM, VIDEO_IN_CHANNELS), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.1
    )
    vb = torch.randn((ADAPTER_DIM,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    aw = (
        torch.randn(
            (ADAPTER_DIM, AUDIO_IN_CHANNELS), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.1
    )
    ab = torch.randn((ADAPTER_DIM,), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    tw = torch.zeros((ADAPTER_DIM, AUDIO_IN_CHANNELS), device="cuda", dtype=torch.float32)
    tb = torch.zeros((ADAPTER_DIM,), device="cuda", dtype=torch.float32)

    x_pre_big = (
        torch.randn((large_m, AUDIO_IN_CHANNELS), generator=gen, device="cuda", dtype=torch.float32)
        * 0.2
    )
    ts_big = torch.full((large_m,), 0.25, device="cuda", dtype=torch.float32)
    dy_pre_big = (
        torch.randn((large_m, ADAPTER_DIM), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    )

    for m_id in (MODALITY_VIDEO, MODALITY_AUDIO):
        mod_pre_big = torch.full((large_m,), m_id, device="cuda", dtype=torch.int64)
        xs = x_pre_big[:n_probe].clone().requires_grad_(True)
        ys = adapters.magi2_pre_adapter(
            xs, mod_pre_big[:n_probe], ts_big[:n_probe], vw, vb, aw, ab, tw, tb
        )
        ys.backward(dy_pre_big[:n_probe])

        xb = x_pre_big.clone().requires_grad_(True)
        yb = adapters.magi2_pre_adapter(xb, mod_pre_big, ts_big, vw, vb, aw, ab, tw, tb)
        yb.backward(dy_pre_big)

        assert torch.equal(_bits(ys.detach()), _bits(yb[:n_probe].detach()))
        assert torch.equal(_bits(xs.grad), _bits(xb.grad[:n_probe]))
