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


def test_live_row03_official_pre_and_post_adapters_fwd_and_bwd() -> None:
    """Compare FP32 pre/post adapters against published Row 03 (rev 1b863543) fixtures."""
    import json
    import os
    from pathlib import Path

    fixtures_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixtures_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to run live row 03 official check")
    _require_cuda()

    root = Path(fixtures_env)
    needed = (
        root / "manifest.json",
        root / "weights/layer_0_2_and_adapters.pt",
        root / "requests/seed17.pt",
        root / "raw/released_bf16/run1/seed17/rank_0000/taps/pre_adapter/call_0000.pt",
        root / "raw/released_bf16/run1/seed17/rank_0000/taps/post_adapter/call_0000.pt",
        root / "grads/released_bf16/seed17/positive.pt",
        root / "grads/output_grads/pre_adapter/shape_be5779883164a1d1.pt",
        root / "grads/output_grads/post_adapter/shape_b9a4ec1d238abec1.pt",
    )
    if not all(p.is_file() for p in needed):
        pytest.skip("required row 03 adapter fixture files missing")

    manifest = json.loads(needed[0].read_text(encoding="utf-8"))
    req_meta = next(r for r in manifest["requests"] if int(r["seed"]) == 17)
    post_lim = manifest["limits"]["post_adapter.output"]
    w = torch.load(needed[1], map_location="cpu", weights_only=True)["tensors"]
    req = torch.load(needed[2], map_location="cpu", weights_only=True)["tensors"]
    pre_tap = torch.load(needed[3], map_location="cpu", weights_only=True)["tensors"]
    post_tap = torch.load(needed[4], map_location="cpu", weights_only=True)["tensors"]
    gp = torch.load(needed[5], map_location="cpu", weights_only=True)["tensors"]
    og_pre = torch.load(needed[6], map_location="cpu", weights_only=True)["tensors"][
        "pre_adapter.output_grad"
    ]
    og_post = torch.load(needed[7], map_location="cpu", weights_only=True)["tensors"][
        "post_adapter.output_grad"
    ]

    pos_len = int(req["cu_seqlens"][1].item())
    mod_pos = req["modality_mapping"][:pos_len].long().cuda()
    ts_val = float(req_meta["timestep"]) / 1000.0
    ts_pos = torch.where(mod_pos == MODALITY_TEXT, 0.0, ts_val)

    # Verify the 64-ch sinusoidal embedding matches Row 03 time_token_sequence.
    # (999.0/1000.0 * 1000.0 differs by ~6e-5 in sin(999.0) due to FP32 arg reduction.)
    emb_pos = sinusoidal_embedding_1d_fp32(TIME_CHANNEL_DIM, ts_pos)
    torch.testing.assert_close(emb_pos, req["time_token_sequence"][:pos_len].cuda(), **WS1_RED_FP32)

    # --- PreAdapter (positive branch) ---
    x_pre = pre_tap["input.0"][:pos_len].cuda().detach()
    y_pre_ref = pre_tap["output.0"][:pos_len].cuda()
    vw = w["pre_adapter.video_embedder.weight"].cuda().detach().clone().requires_grad_(True)
    vb = w["pre_adapter.video_embedder.bias"].cuda().detach().clone().requires_grad_(True)
    aw = w["pre_adapter.audio_embedder.weight"].cuda().detach().clone().requires_grad_(True)
    ab = w["pre_adapter.audio_embedder.bias"].cuda().detach().clone().requires_grad_(True)
    tw = w["pre_adapter.text_embedder.weight"].cuda().detach().clone().requires_grad_(True)
    tb = w["pre_adapter.text_embedder.bias"].cuda().detach().clone().requires_grad_(True)

    # Raw hook mode (overwrite_time_channels=False) matches forward AND all 6 grads.
    y_pre_raw = adapters.magi2_pre_adapter(
        x_pre,
        mod_pos,
        ts_pos,
        vw,
        vb,
        aw,
        ab,
        tw,
        tb,
        overwrite_time_channels=False,
    )
    diff_pre = y_pre_raw - y_pre_ref
    rel_pre = (diff_pre.norm() / y_pre_ref.norm()).item()
    max_pre = diff_pre.abs().max().item() / y_pre_ref.pow(2).mean().sqrt().item()
    print(f"[row03 pre_adapter raw fwd] rel_l2={rel_pre:.6e} max/rms={max_pre:.6e}")
    torch.testing.assert_close(y_pre_raw.detach(), y_pre_ref, **WS1_RED_FP32)

    y_pre_raw.backward(og_pre.cuda())
    for name, got_g in (
        ("pre_adapter.video_embedder.weight.grad", vw.grad),
        ("pre_adapter.video_embedder.bias.grad", vb.grad),
        ("pre_adapter.audio_embedder.weight.grad", aw.grad),
        ("pre_adapter.audio_embedder.bias.grad", ab.grad),
        ("pre_adapter.text_embedder.weight.grad", tw.grad),
        ("pre_adapter.text_embedder.bias.grad", tb.grad),
    ):
        ref_g = gp[name].cuda()
        d = got_g - ref_g
        r_rms = ref_g.pow(2).mean().sqrt().item()
        rl2 = (d.norm() / ref_g.norm()).item()
        m_r = d.abs().max().item() / r_rms
        print(f"[row03 {name}] rel_l2={rl2:.6e} max/rms={m_r:.6e}")
        assert rl2 <= 1.0e-4
        assert m_r <= 1.0e-3

    # Default overwrite mode matches time_token_sequence on [:64] and tap on [64:].
    y_pre_ow = adapters.magi2_pre_adapter(
        x_pre,
        mod_pos,
        ts_pos,
        vw.detach(),
        vb.detach(),
        aw.detach(),
        ab.detach(),
        tw.detach(),
        tb.detach(),
        overwrite_time_channels=True,
    )
    torch.testing.assert_close(
        y_pre_ow[:, :TIME_CHANNEL_DIM],
        req["time_token_sequence"][:pos_len].cuda(),
        **WS1_RED_FP32,
    )
    torch.testing.assert_close(
        y_pre_ow[:, TIME_CHANNEL_DIM:], y_pre_ref[:, TIME_CHANNEL_DIM:], **WS1_RED_FP32
    )

    # --- PostAdapter (positive branch) ---
    x_post = post_tap["input.0"][:pos_len].float().cuda()
    y_post_ref = post_tap["output"][:pos_len].cuda()
    vnw = w["post_adapter.final_norm_video.weight"].cuda().detach().clone().requires_grad_(True)
    vow = w["post_adapter.final_linear_video.weight"].cuda().detach().clone().requires_grad_(True)
    anw = w["post_adapter.final_norm_audio.weight"].cuda().detach().clone().requires_grad_(True)
    aow = w["post_adapter.final_linear_audio.weight"].cuda().detach().clone().requires_grad_(True)
    y_post = adapters.magi2_post_adapter(x_post, mod_pos, vnw, vow, anw, aow)
    diff_post = y_post.detach() - y_post_ref
    rel_post = (diff_post.norm() / y_post_ref.norm()).item()
    max_post = diff_post.abs().max().item() / y_post_ref.pow(2).mean().sqrt().item()
    print(f"[row03 post_adapter fwd] rel_l2={rel_post:.6e} max/rms={max_post:.6e}")
    assert rel_post <= post_lim["rel_l2_limit"]
    assert max_post <= post_lim["max_abs_over_ref_rms_limit"]
    torch.testing.assert_close(y_post.detach(), y_post_ref, **WS1_RED_FP32)

    y_post.backward(og_post.cuda())
    for name, got_g in (
        ("post_adapter.final_norm_video.weight.grad", vnw.grad),
        ("post_adapter.final_linear_video.weight.grad", vow.grad),
        ("post_adapter.final_norm_audio.weight.grad", anw.grad),
        ("post_adapter.final_linear_audio.weight.grad", aow.grad),
    ):
        ref_g = gp[name].cuda()
        d = got_g - ref_g
        r_rms = ref_g.pow(2).mean().sqrt().item()
        rl2 = (d.norm() / ref_g.norm()).item()
        m_r = d.abs().max().item() / r_rms
        print(f"[row03 {name}] rel_l2={rl2:.6e} max/rms={m_r:.6e}")
        assert rl2 <= 1.0e-4
        assert m_r <= 5.0e-3


def test_packed_time():
    from rl_engine.reference.model_specific.magi2.fp32_io_adapters import packed_time_features

    t = torch.tensor([0.75, 0.5])
    ids = torch.tensor([1, 0, 2, 2, -1])
    out = packed_time_features(t, ids, 4)
    torch.testing.assert_close(
        out[:4],
        sinusoidal_embedding_1d_fp32(64, torch.tensor([0.5, 0.75, 0.0, 0.0])),
        rtol=0,
        atol=0,
    )
    assert not out[4].any()
    assert out[2, :32].eq(1).all()
    with pytest.raises(ValueError, match="time id"):
        packed_time_features(t, ids, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_482b_io():
    gen = torch.Generator(device="cuda").manual_seed(165407)
    width = 24576

    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    ids = torch.tensor([0, 1, 2, 0, 2], device="cuda")
    times = torch.tensor([0, 1, 2, 2, 2], device="cuda")
    grids = draw(2).sigmoid()
    x = draw(len(ids), 5120)
    params = []
    for c in (48, 64, 5120):
        params.extend([draw(width, c) / math.sqrt(c), draw(width)])

    def pre(n):
        return adapters.magi2_pre_adapter(
            x[:n], ids[:n], grids, *params, time_ids=times[:n], valid=min(n, 4)
        )

    y = pre(5)
    for i in range(len(ids)):
        token = adapters.magi2_pre_adapter(
            x[i : i + 1],
            ids[i : i + 1],
            grids,
            *params,
            time_ids=times[i : i + 1],
            valid=int(i < 4),
        )
        assert torch.equal(_bits(token), _bits(y[i : i + 1]))
    with pytest.raises(ValueError, match="time_ids"):
        adapters.magi2_pre_adapter(x, ids, grids, *params, time_ids=times)
    with pytest.raises(ValueError, match="64-channel"):
        adapters.magi2_pre_adapter(
            x, ids, grids, *params, time_ids=times, valid=4, time_channel_dim=32
        )
    assert not y[-1, :64].any()
    for i, tag in enumerate(ids.tolist()):
        w, b = params[2 * tag : 2 * tag + 2]
        gold = F.linear(x[i, : w.shape[1]].double(), w[64:].double(), b[64:].double())
        torch.testing.assert_close(y[i, 64:].double(), gold, **WS1_RED_FP32)
    assert torch.equal(y[2, :64], y[3, :64])
    assert not torch.equal(y[0, :64], y[3, :64])

    h = draw(5, width).requires_grad_()
    video, audio = [draw(c, width) / math.sqrt(width) for c in (48, 64)]
    dy = draw(5, 64)

    def post(n):
        z = adapters.magi2_post_adapter(h[:n], ids[:n], None, video, None, audio)
        return z, torch.autograd.grad(z, h, dy[:n])[0][:n]

    out, dx = post(5)
    native = magi2_post_adapter_reference_fp32(h, ids, None, video, None, audio)
    torch.testing.assert_close(out, native, **WS1_RED_FP32)
    for n in (1, 2, 5):
        for a, b in zip(post(n), (out, dx), strict=True):
            assert torch.equal(_bits(a), _bits(b[:n]))
    hd = h.detach().double().requires_grad_()
    normalized = hd * torch.rsqrt(hd.square().mean(-1, keepdim=True) + 1e-6)
    ref = torch.zeros_like(out, dtype=torch.float64)
    for tag, w in enumerate((video, audio)):
        ref[ids == tag, : len(w)] = F.linear(normalized[ids == tag], w.double())
    torch.testing.assert_close(out.double(), ref, **WS1_RED_FP32)
    torch.testing.assert_close(
        dx.double(), torch.autograd.grad(ref, hd, dy.double())[0], **WS1_RED_FP32
    )
    with pytest.raises(ValueError, match="both"):
        adapters.magi2_post_adapter(h, ids, None, video, draw(width), audio)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_482b_shifted_time_grids():
    from rl_engine.reference.model_specific.magi2.fp32_io_adapters import packed_time_features

    t = torch.linspace(1.0, 0.0, 11)[:-1]
    grids = torch.stack([s * t / (1 + (s - 1) * t) for s in (7.0, 3.0)], dim=1).cuda()
    ids = torch.arange(3, device="cuda")
    for row in grids:
        actual = packed_time_features(row, ids, 3)
        # Reproduce the upstream FP32 frequencies before the FP64 trig check.
        freq = torch.exp(-math.log(10000.0) * torch.arange(32, device="cuda") / 32)
        angles = ((F.pad(row, (0, 1)) * 1000.0)[:, None] * freq).double()
        gold = torch.cat([angles.cos(), angles.sin()], dim=1)
        torch.testing.assert_close(actual.double(), gold, **WS1_EW_FP32)
