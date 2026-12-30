# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden Vidu S3 references (RFC #1015): structure and arithmetic-order checks on CPU.

Bit equality with the released CUDA kernels is checked by the out-of-repo
cross-check harness on GPU; these tests pin the semantics that do not depend on
the device.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3.config import NUMERICS, ViduS3Config, preset
from rl_engine.models.vidu_s3.loader import unshard
from rl_engine.reference.vidu_s3 import ops, rope
from rl_engine.reference.vidu_s3.block import (
    GOLDEN,
    avatar_positions,
    block_weight_shapes,
    mini_avatar_block,
    mini_avatar_conditions,
    modulation_tables,
    pro_avatar_block,
    random_block_weights,
)
from rl_engine.reference.vidu_s3.rope import apply_rotary, temporal_rotary, video_rotary

BF = torch.bfloat16


def tiny(variant: str, layers: int = 2) -> ViduS3Config:
    kw: dict = dict(variant=variant, hidden_size=256, num_attention_heads=2, num_layers=layers)
    if variant.endswith("pro"):
        kw.update(
            ffn_hidden_size=512,
            condition_ffn_hidden_size=384,
            num_experts=8,
            expert_hidden_size=64,
            top_k=2,
        )
    else:
        kw.update(ffn_hidden_size=320)
    if variant.startswith("avatar"):
        kw.update(
            reference_embeddings=8,
            dac_channels=64,
            speech_channels=768,
            rope_interpolate_factor=25 / 3,
        )
    return ViduS3Config(**kw)


# ----------------------------------------------------------------------------- config


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"])
def test_presets_are_supported(variant):
    cfg = preset(variant)  # type: ignore[arg-type]
    assert cfg.head_dim == 128 and cfg.video_rope_widths == (32, 48, 48)
    assert cfg.numerics is NUMERICS[variant]
    assert cfg.is_moe == variant.endswith("pro")


def test_preset_numerics_differences():
    ap, am = NUMERICS["avatar-pro"], NUMERICS["avatar-mini"]
    assert (ap.rope_mode, am.rope_mode, NUMERICS["editing-pro"].rope_mode) == ("exp", "exp2", "pow")
    assert am.fp32_silu and not ap.fp32_silu and not NUMERICS["editing-mini"].fp32_silu
    assert am.rmsnorm_weight_in_fp32 and not ap.rmsnorm_weight_in_fp32
    assert ap.history_stores_raw_k and not am.history_stores_raw_k
    assert (ap.sink_frames, ap.cache_frames, ap.chunk_frames) == (4, 19, 3)
    assert ap.video_kv_order[:2] == ("hist_video", "hist_audio")
    assert am.video_kv_order[0] == "refs"


def test_config_fails_closed():
    with pytest.raises(ValueError):
        ViduS3Config(variant="avatar-mini", num_experts=8, top_k=2)
    with pytest.raises(ValueError):
        ViduS3Config(variant="avatar-mini", hidden_size=4096, num_attention_heads=48)
    for bad in ({"num_attention_heads": 0}, {"num_attention_heads": -1}, {"hidden_size": 0}):
        with pytest.raises(ValueError, match="must be positive"):
            dataclasses.replace(tiny("avatar-mini"), **bad)
    for chunk_frames in (0, -3):
        numerics = dataclasses.replace(NUMERICS["avatar-pro"], chunk_frames=chunk_frames)
        with pytest.raises(ValueError, match="chunk_frames must be positive"):
            dataclasses.replace(tiny("avatar-pro"), numerics=numerics)
    with pytest.raises(ValueError, match="MoE experts"):
        dataclasses.replace(tiny("editing-pro"), num_experts=0, top_k=0)
    for name in ("expert_hidden_size", "condition_ffn_hidden_size"):
        with pytest.raises(ValueError, match=name):
            dataclasses.replace(tiny("editing-pro"), **{name: 0})
    for variant in ("avatar-pro", "avatar-mini"):
        with pytest.raises(ValueError, match="identity row"):
            dataclasses.replace(tiny(variant), reference_embeddings=0)


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"])
def test_from_json_refuses_missing_fields(tmp_path, variant):
    names = ["hidden_size", "num_attention_heads", "num_layers", "video_channels"]
    names += ["text_dim", "caption_length", "ffn_hidden_size"]
    if variant.startswith("avatar"):
        names += ["dac_channels", "speech_channels"]
        names += ["reference_embeddings", "rope_interpolate_factor"]
    if variant.endswith("pro"):
        names += ["num_experts", "expert_hidden_size", "top_k", "condition_ffn_hidden_size"]
    expected = preset(variant)  # type: ignore[arg-type]
    raw = {name: getattr(expected, name) for name in names}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))
    assert ViduS3Config.from_json(path, variant) == expected  # type: ignore[arg-type]
    for name in names:
        path.write_text(json.dumps({k: v for k, v in raw.items() if k != name}))
        with pytest.raises(ValueError, match=name):
            ViduS3Config.from_json(path, variant)  # type: ignore[arg-type]


@pytest.mark.skipif(
    not os.environ.get("VIDU_S3_CHECKPOINT"),
    reason="set VIDU_S3_CHECKPOINT to a local GensPI/Vidu-S3 snapshot",
)
@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"])
def test_presets_match_released_config(variant):
    path = pathlib.Path(os.environ["VIDU_S3_CHECKPOINT"]) / variant / "backbone/bf16/config.json"
    cfg = ViduS3Config.from_json(path, variant)  # type: ignore[arg-type]
    released = json.loads(path.read_text())
    expected = preset(variant)  # type: ignore[arg-type]
    for key in released:
        if hasattr(expected, key):
            assert getattr(cfg, key) == getattr(expected, key), key


# ----------------------------------------------------------------------------- RoPE (rows 09/10)


@pytest.mark.parametrize("mode", ["exp2", "pow", "exp"])
def test_video_table_matches_float64_formula(mode):
    phases = video_rotary(((2, 3, 4),), 5, 128, "cpu", mode=mode)
    assert phases.cos.shape == (24, 64) and phases.widths == (32, 48, 48)
    t = torch.arange(2).repeat_interleave(12) + 5
    y = torch.arange(3).repeat_interleave(4).repeat(2)
    x = torch.arange(4).repeat(6)
    cols = []
    for width, pos in ((32, t), (48, y), (48, x)):
        i = torch.arange(width // 2, dtype=torch.float64)
        cols.append(pos.double()[:, None] * 256.0 ** (-2 * i / width)[None, :])
    angle = torch.cat(cols, dim=1)
    torch.testing.assert_close(phases.cos.double(), angle.cos(), atol=2e-6, rtol=0)
    torch.testing.assert_close(phases.sin.double(), angle.sin(), atol=2e-6, rtol=0)


def test_pinned_reference_grids_keep_time_zero_and_raster_order():
    p = video_rotary(((1, 2, 2), (1, 1, 3)), 7, 128, "cpu", mode="exp", pinned=True)
    assert p.cos.shape == (7, 64)
    assert torch.all(p.cos[:, :16] == 1) and torch.all(p.sin[:, :16] == 0)
    # Second grid restarts row/column at 0.
    assert torch.equal(p.cos[4], p.cos[0])


def test_temporal_table_interpolation_and_bf16_segment():
    p = temporal_rotary(3, 4, 32, "cpu", mode="exp2", interpolation=25 / 3)
    pos = (torch.arange(4) + 3).float() * torch.tensor(3 / 25, dtype=torch.float32)
    torch.testing.assert_close(p.cos[:, 0], torch.cos(pos), atol=1e-6, rtol=0)
    seg = temporal_rotary(2, 1, 128, "cpu", mode="pow", dtype=BF)
    assert seg.cos.dtype == BF and seg.cos.shape == (1, 64)


def test_apply_rotary_split_half_and_tail_passthrough():
    torch.manual_seed(0)
    x = torch.randn(5, 2, 128)
    audio = temporal_rotary(0, 5, 32, "cpu", mode="exp")
    out = apply_rotary(x, audio)
    assert torch.equal(out[..., 32:], x[..., 32:])  # only D/4 channels rotate
    assert torch.equal(out[0], x[0])  # position 0 is the identity
    c, s = audio.cos[:, None, :], audio.sin[:, None, :]
    first, second = x[..., :16], x[..., 16:32]
    torch.testing.assert_close(out[..., :16], first * c - second * s)
    torch.testing.assert_close(out[..., 16:32], second * c + first * s)


def test_fused_rotary_equals_the_exact_fma_and_has_a_backward():
    """``torch.nextafter`` inside ``fma_f32`` has no backward in PyTorch 2.10."""
    g = torch.Generator().manual_seed(3)
    a, b, c = (torch.randn(4096, generator=g) for _ in range(3))
    a[0], b[0], c[0] = 205 / 128, 10475530 * 2.0**-48, 1 + 2**-8  # rounds twice without the fix
    a[1], b[1], c[1] = 0.0, -1.0, -0.0
    dy = torch.randn(4096, generator=g)
    leaves = [t.clone().requires_grad_() for t in (a, b, c)]
    out = rope._fma_with_grad(*leaves)
    assert torch.equal(out.view(torch.int32), rope.fma_f32(a, b, c).view(torch.int32))
    assert out[0].item() == 1 + 2**-8 + 2**-23
    da, db, dc = torch.autograd.grad(out, leaves, dy)
    assert torch.equal(da, dy * b) and torch.equal(db, dy * a) and torch.equal(dc, dy)
    x = torch.randn(5, 2, 32, generator=g).to(torch.bfloat16).requires_grad_()
    p = temporal_rotary(0, 5, 32, "cpu", mode="pow")
    apply_rotary(x, p, fused=True).float().sum().backward()
    assert x.grad.isfinite().all() and x.grad.any()


def test_apply_rotary_low_precision_and_fused_close_to_default():
    torch.manual_seed(1)
    x = torch.randn(6, 2, 128).to(BF)
    p = video_rotary(((1, 2, 3),), 2, 128, "cpu", mode="pow")
    base = apply_rotary(x, p).float()
    torch.testing.assert_close(apply_rotary(x, p, fused=True).float(), base, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        apply_rotary(x, p, low_precision=True).float(), base, atol=3e-2, rtol=3e-2
    )


# ----------------------------------------------------------------------------- ops


def test_rms_norm_cast_orders():
    torch.manual_seed(2)
    x = torch.randn(4, 128).to(BF)
    w = (1 + 0.1 * torch.randn(128)).to(BF)
    mini = ops.rms_norm(x, w, weight_in_fp32=True)
    pro = ops.rms_norm(x, w, weight_in_fp32=False)
    assert torch.equal(mini, F.rms_norm(x.float(), (128,), w.float(), eps=1e-6).to(BF))
    n = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(BF)
    assert torch.equal(pro, n * w)
    torch.testing.assert_close(mini.float(), pro.float(), atol=2e-2, rtol=2e-2)
    # Non-affine sandwich norm: both orders agree up to the rounding of mean vs rms_norm.
    torch.testing.assert_close(
        ops.rms_norm(x, None, weight_in_fp32=True).float(), n.float(), atol=1e-2, rtol=0
    )


def test_timestep_scale_rounds_in_bf16():
    t = torch.tensor([0.953125, 0.75, 1.0], dtype=BF)
    assert (t * 1000).float().tolist() == [952.0, 752.0, 1000.0]
    eye, zero = torch.eye(256), torch.zeros(256)
    frequency = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    for time, scaled in zip(t, (952.0, 752.0, 1000.0)):
        got = ops.timestep_embedding(time[None], eye, zero, eye, zero, fp32_silu=True)
        phase = scaled * frequency
        assert torch.equal(got[0], F.silu(torch.cat((phase.cos(), phase.sin()))))


def test_adaln_chunk_order_and_forms():
    torch.manual_seed(3)
    e = torch.randn(1, 16).to(BF)
    w, b = torch.randn(64, 16).to(BF), torch.randn(64).to(BF)
    row = ops.adaln(e, w, b, fp32_silu=False)
    s, g, ms, mg = F.linear(F.silu(e), w, b).chunk(4, -1)
    assert torch.equal(row.attn_scale, 1 + s) and torch.equal(row.attn_gate, g.tanh())
    assert torch.equal(row.mlp_scale, 1 + ms) and torch.equal(row.mlp_gate, mg.tanh())


def test_router_selects_with_bias_but_weights_without():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    bias = torch.tensor([0.0, 0.0, 0.0, 10.0])
    r = ops.route_from_logits(logits, bias, 2)
    assert r.indices.tolist() == [[3, 0]]
    s = logits.sigmoid()[0]
    expect = torch.stack([s[3], s[0]])
    torch.testing.assert_close(r.weights[0], expect / expect.sum())


def test_combine_slot_order_fma():
    torch.manual_seed(4)
    vals = torch.randn(3, 4, 8).to(BF)
    w = torch.rand(3, 4)
    out = ops.combine(vals, w)
    acc = torch.zeros(3, 8, dtype=torch.float64)
    for k in range(4):
        acc = (vals[:, k].double() * w[:, k : k + 1].double() + acc).float().double()
    assert torch.equal(out, acc.float().to(BF))


def test_euler_steps_dtype_paths():
    v = torch.tensor([1.0, -3.0]).to(BF)
    x = torch.zeros(2)
    mini = ops.euler_step_mini(x, v, 1.0, 0.953125)
    assert mini.dtype == torch.float32
    assert torch.equal(mini, (v * (0.953125 - 1.0)).float())  # product rounds in bf16
    pro = ops.euler_step_pro(x, v.float(), 1.0, 0.953125)
    assert torch.equal(pro, (0.953125 - 1.0) * v.float())


def test_chunk_noise_is_sealed_and_ordered():
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    a = [ops.chunk_noise(g1, 12, 48, bf16_round=True) for _ in range(3)]
    b = [ops.chunk_noise(g2, 12, 48, bf16_round=True) for _ in range(3)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], a[1])
    assert torch.equal(a[0], a[0].to(BF).float())


# ----------------------------------------------------------------------------- blocks


def _pro_inputs(cfg, frames=1, grid=(2, 3), audio_tokens=4, refs=True, past=(0, 0)):
    g = torch.Generator().manual_seed(7)
    h = cfg.hidden_size
    video = torch.randn(frames * grid[0] * grid[1], h, generator=g).to(BF)
    audio = torch.randn(audio_tokens, h, generator=g).to(BF)
    caption = torch.randn(5, h, generator=g).to(BF)
    ref_grids = ((1, 1, 2), (1, 2, 1)) if refs else ()
    r = torch.randn(4, h, generator=g).to(BF) if refs else video[:0]
    pos = avatar_positions(
        cfg,
        frames=frames,
        grid=grid,
        past_frames=past[0],
        past_audio=past[1],
        audio_tokens=audio_tokens,
        reference_grids=ref_grids,
    )
    return video, audio, r, caption, pos


def _tables(cfg, w, steps=3):
    g = torch.Generator().manual_seed(9)
    emb = tuple(torch.randn(1, cfg.hidden_size, generator=g).to(BF) for _ in range(steps))
    return modulation_tables(cfg, w, emb, last=False)


def test_block_weight_shapes_match_released_layout():
    s = block_weight_shapes(preset("avatar-pro"), 1)
    assert s["x_mlp.experts.linear_fc1.weight"][0] == (256, 4096, 1920)
    assert s["x_mlp.router.expert_bias"][1] == torch.float32
    assert s["a_mlp.linear_fc1.weight"][0] == (16320, 4096)
    s0 = block_weight_shapes(preset("avatar-pro"), 0)
    assert s0["x_mlp.linear_fc1.weight"][0] == (24576, 4096)
    sl = block_weight_shapes(preset("avatar-mini"), 23)
    assert "c_mlp.linear_fc1.weight" not in sl and "self_attention.c_proj.weight" not in sl
    assert sl["x_mlp.linear_fc1.weight"][0] == (21760, 4096)


@pytest.mark.parametrize("layer", [0, 1])
def test_pro_avatar_block_runs_dense_and_moe(layer):
    cfg = tiny("avatar-pro")
    w = random_block_weights(cfg, layer, seed=0)
    tables = _tables(cfg, w)
    video, audio, refs, caption, pos = _pro_inputs(cfg)
    out = pro_avatar_block(cfg, w, layer, tables, video, audio, refs, caption, 2, pos, ())
    assert out.video.shape == video.shape and out.video.dtype == BF
    assert torch.isfinite(out.video.float()).all()
    # The last layer has no caption FFN: it hands the caption through.
    assert (out.caption is caption) == (layer == cfg.num_layers - 1)
    assert ("video" in out.routing) == (layer == 1)
    if layer == 1:
        assert out.routing["video"].indices.shape == (video.shape[0], cfg.top_k)
    raw_k, v, raw_ak, av = out.current
    assert raw_k.shape == (video.shape[0], 2, 128) and raw_ak.shape == (audio.shape[0], 2, 128)


def test_pro_caption_and_reference_cache_are_exact():
    cfg = tiny("avatar-pro", layers=3)
    w = random_block_weights(cfg, 0, seed=1)
    tables = _tables(cfg, w)
    video, audio, refs, caption, pos = _pro_inputs(cfg)
    first = pro_avatar_block(cfg, w, 0, tables, video, audio, refs, caption, 1, pos, ())
    cached = pro_avatar_block(
        cfg,
        w,
        0,
        tables,
        video,
        audio,
        refs,
        None,
        1,
        pos,
        (),
        caption_kv=first.caption_kv,
        reference_kv=first.reference_kv,
    )
    assert torch.equal(first.video, cached.video)
    assert torch.equal(first.audio, cached.audio)


def _recording_kernels():
    """Golden kernels that also keep the key tensor of every attention call."""
    keys: list[torch.Tensor] = []

    def attention(q, k, v):
        keys.append(k)
        return GOLDEN.attention(q, k, v)

    return keys, dataclasses.replace(GOLDEN, attention=attention)


def test_pro_history_is_renormed_and_reroped():
    """Raw history K, re-normed and roped at compacted positions, reproduces the roped key."""
    cfg = tiny("avatar-pro")
    w = random_block_weights(cfg, 0, seed=2)
    tables = _tables(cfg, w)
    video, audio, refs, caption, pos0 = _pro_inputs(cfg, frames=1, refs=False)
    keys0, kernels0 = _recording_kernels()
    c0 = pro_avatar_block(
        cfg, w, 0, tables, video, audio, refs, caption, 0, pos0, (), kernels=kernels0
    )
    _, _, _, _, pos1 = _pro_inputs(cfg, frames=3, refs=False, past=(1, 4))
    v1, a1, _, _, _ = _pro_inputs(cfg, frames=3, refs=False)
    keys1, kernels1 = _recording_kernels()
    out = pro_avatar_block(
        cfg, w, 0, tables, v1, a1, refs, caption, 2, pos1, (c0.current,), kernels=kernels1
    )
    assert torch.isfinite(out.video.float()).all()
    # The first call is the video query; its keys start with the video, then the audio segment.
    past = video.shape[0] + audio.shape[0]
    assert torch.equal(keys1[0][:past], keys0[0][:past])
    # History positions are compacted: the history table starts at frame 0.
    assert torch.equal(pos1.history_video.cos, pos0.video.cos)


def test_mini_avatar_conditions_then_block():
    cfg = tiny("avatar-mini")
    w = random_block_weights(cfg, 0, seed=3)
    tables = _tables(cfg, w)
    video, audio, refs, caption, pos = _pro_inputs(cfg)
    cond = mini_avatar_conditions(cfg, w, 0, tables, caption, audio, refs, (), pos)
    keys, kernels = _recording_kernels()
    out, current = mini_avatar_block(
        cfg, w, tables, video, 1, cond.conditions, (), pos, kernels=kernels
    )
    assert out.shape == video.shape and current[0].shape == (video.shape[0], 2, 128)
    # Mini stores the normed, un-roped K: unit RMS before the affine weight, and roping it
    # gives the key that attention saw (after the reference segment).
    k = current[0]
    unit = k.float() / w["self_attention.k_layernorm.weight"].float()
    torch.testing.assert_close(unit.square().mean(-1), torch.ones(k.shape[:2]), atol=2e-2, rtol=0.0)
    roped = GOLDEN.rotary(k, pos.video) + w["self_attention.r_embed.weight"][0]
    assert torch.equal(keys[0][refs.shape[0] : refs.shape[0] + k.shape[0]], roped)


# ----------------------------------------------------------------------------- loader


def test_unshard_column_row_and_experts():
    full = torch.arange(24.0).reshape(6, 4)
    shards = torch.stack(full.chunk(2, dim=0))
    assert torch.equal(unshard("self_attention.x_qkv.weight", shards, (6, 4)), full)
    row = torch.stack(full.chunk(2, dim=1))
    assert torch.equal(unshard("self_attention.a_proj.weight", row, (6, 4)), full)
    e = torch.arange(2 * 3 * 4.0).reshape(2, 3, 4)
    assert torch.equal(
        unshard("x_mlp.experts.linear_fc1.weight", torch.stack(e.chunk(2, dim=2)), (2, 3, 4)), e
    )
    assert torch.equal(
        unshard("x_mlp.experts.linear_fc2.weight", torch.stack(e.chunk(3, dim=1)), (2, 3, 4)), e
    )
    with pytest.raises(ValueError):
        unshard("self_attention.x_proj.weight", shards, (6, 4))


def test_math_constants():
    assert math.isclose(preset("avatar-mini").rope_interpolate_factor, 8.333333333333334)


# ------------------------------------------------------------------------ pow-mode phase tables


def test_golden_fma_is_correctly_rounded():
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(4096, generator=gen)
    b = torch.randn(4096, generator=gen)
    c = torch.randn(4096, generator=gen) * torch.exp2(
        torch.randint(-30, 30, (4096,), generator=gen)
    )
    got = rope.fma_f32(a, b, c)
    for i in range(0, 4096, 37):
        exact = Fraction(a[i].item()) * Fraction(b[i].item()) + Fraction(c[i].item())
        lo = torch.tensor(float(exact), dtype=torch.float32)
        # The correctly rounded fp32 value is the fp32 neighbour closest to ``exact``.
        cands = [
            lo,
            torch.nextafter(lo, torch.tensor(float("inf"))),
            torch.nextafter(lo, torch.tensor(-float("inf"))),
        ]
        best = min(
            cands, key=lambda v: (abs(Fraction(v.item()) - exact), int(v.view(torch.int32)) & 1)
        )
        assert got[i].item() == best.item()


def test_golden_pow256_close_to_exact_on_cpu():
    # On CPU exp2 is not the CUDA ex2 instruction, so only accuracy is pinned here;
    # tests/models/vidu_s3/test_vs3_rope_tables.py pins the bits against libdevice on CUDA.
    e = (torch.arange(24, dtype=torch.float32) * 2.0) * torch.tensor(1 / 48, dtype=torch.float32)
    ours = rope.pow256_f32(e).double()
    exact = torch.pow(torch.tensor(256.0, dtype=torch.float64), e.double())
    assert ((ours - exact).abs() / exact).max() < 4 * 2.0**-24


def test_golden_pow_mode_uses_the_uncontracted_evaluation():
    t = rope.temporal_rotary(0, 3, 48, "cpu", mode="pow")
    freq = 1.0 / rope.pow256_f32(
        (torch.arange(24, dtype=torch.float32) * 2.0) * torch.tensor(1 / 48, dtype=torch.float32)
    )
    assert torch.equal(t.cos[1], torch.cos(freq))
