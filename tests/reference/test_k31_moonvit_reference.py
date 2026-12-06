# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MoonViT-V2 reference: processor rules, transcription vs an nn.Module mirror, real weights."""

import copy
import dataclasses
import json
import math
import os
import random

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_engine.reference.multimodal import moonvit3d as R

WEIGHTS_DIR = os.environ.get("K31_VISION_WEIGHTS", "/root/autodl-tmp/work/k31_vision")
MEDIA = R.MediaProcConfig()

# ---------------------------------------------------------------------------------------------
# processor rules (kimi_k3_vision_processing.py / media_utils.py)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wh,expect",
    [
        # (width, height) -> (new_w, new_h, pad_w, pad_h, tokens)
        ((1, 1), (1, 1, 27, 27, 1)),
        ((28, 28), (28, 28, 0, 0, 1)),
        ((100, 37), (100, 37, 12, 19, 8)),
        ((200, 300), (200, 300, 24, 8, 88)),
        # side limit: width clamps to 512 patches = 7168 px, height scales by 0.3584
        ((20000, 100), (7168, 35, 0, 21, 512)),
        # in_patch_limit: s1 = sqrt(65536 / (571 * 428)) shrinks an 8000 x 6000 image
        ((8000, 6000), (4142, 3107, 2, 1, 16428)),
    ],
)
def test_navit_resize_rules(wh, expect):
    rc = R.navit_resize_config(wh[0], wh[1], MEDIA)
    assert (rc.new_width, rc.new_height, rc.pad_width, rc.pad_height, rc.num_tokens) == expect


def test_resize_invariants_over_random_sizes():
    rng = random.Random(0)
    for _ in range(300):
        w, h = rng.randint(1, 12000), rng.randint(1, 12000)
        rc = R.navit_resize_config(w, h, MEDIA)
        gw, gh = (rc.new_width + rc.pad_width) // 14, (rc.new_height + rc.pad_height) // 14
        assert (rc.new_width + rc.pad_width) % 28 == 0 and (rc.new_height + rc.pad_height) % 28 == 0
        assert gw <= 512 and gh <= 512
        assert rc.num_tokens == (gw // 2) * (gh // 2)  # the placeholder expansion count
        assert (gw // 2) * (gh // 2) * 4 <= 65536 + 4 * (gw + gh)  # in_patch_limit up to padding


def test_prepare_image_normalisation_and_padding():
    arr = np.full((37, 100, 3), 255, dtype=np.uint8)
    arr[0, 0] = (0, 128, 255)
    img = R.prepare_image(arr)
    assert img.pixels.shape == (1, 56, 112, 3) and img.grid_thw == (1, 4, 8)
    pv, gt = R.processor_pixel_values([img])
    assert pv.dtype == torch.float32 and pv.shape == (32, 3, 14, 14) and gt.tolist() == [[1, 4, 8]]
    assert pv[0, 0, 0, 0] == -1.0 and pv[0, 2, 0, 0] == 1.0
    assert abs(pv[0, 1, 0, 0].item() - (128 / 255 - 0.5) * 2) < 1e-6
    assert pv[-1, 0, -1, -1] == -1.0  # zero pad (uint8 0) normalises to -1


def test_rgba_composites_on_the_configured_chessboard_after_resize():
    from PIL import Image

    rgba = np.zeros((16, 16, 4), dtype=np.uint8)  # fully transparent
    out = R.prepare_image(Image.fromarray(rgba))
    px = out.pixels[0]
    assert px[0, 0, 0] == 255 and px[0, 8, 0] == 180  # 8 px squares, white on the top-left


def test_patchify_layout_matches_the_conv_unfold():
    rng = np.random.default_rng(0)
    img = R.prepare_image(rng.integers(0, 256, (60, 90, 3), dtype=np.uint8))
    pv, _ = R.processor_pixel_values([img])
    t, gh, gw = img.grid_thw
    x = torch.from_numpy(img.pixels.astype(np.float32)).permute(0, 3, 1, 2)  # [T,3,H,W]
    unfold = F.unfold(x, 14, stride=14).view(3, 14, 14, gh * gw)  # [(c,py,px), L]
    ref = unfold.permute(3, 0, 1, 2)
    raw = R.patchify_reference(img.pixels, 14)[0]
    assert np.array_equal(raw, ref.numpy().astype(np.uint8))
    assert pv.shape[0] == t * gh * gw


def test_lut_equals_normalising_every_byte():
    lut = R.normalization_lut().float()
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, 3)).copy()
    full = R.normalize_reference(ramp, np.array([0.5] * 3), 1.0 / np.array([0.5] * 3))
    assert torch.equal(lut.T, torch.from_numpy(full).to(torch.bfloat16).float())


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------


def test_time_weight_table():
    tw = R.time_weight_table(1024, 4, torch.float32)
    assert tw.shape == (4, 1024)
    assert torch.all(tw[0, :512] == 0) and torch.all(tw[0, 512:] == 1)
    omega = 1.0 / 10000 ** (np.arange(512, dtype=np.float32) / 512.0)
    assert np.allclose(tw[2, :512].numpy(), np.sin(2 * omega), atol=1e-6)


def test_rope_tables_equal_the_hf_precomputed_cis():
    cfg = dataclasses.replace(R.MoonViTConfig(), rope_max_height=20, rope_max_width=24)
    # HF Rope2DPosEmbRepeated._precompute_freqs_cis, same arithmetic, CPU
    n = cfg.rope_max_height * cfg.rope_max_width
    flat = torch.arange(0, n).float()
    x_pos, y_pos = flat % cfg.rope_max_width, flat // cfg.rope_max_width
    dim_range = torch.arange(0, cfg.head_dim, 4)[: cfg.head_dim // 4].float()
    freqs = 1.0 / (cfg.rope_theta ** (dim_range / cfg.head_dim))
    x_cis = torch.polar(torch.ones_like(x_pos[:, None] * freqs), torch.outer(x_pos, freqs).float())
    y_cis = torch.polar(torch.ones_like(y_pos[:, None] * freqs), torch.outer(y_pos, freqs).float())
    table = torch.cat([x_cis.unsqueeze(-1), y_cis.unsqueeze(-1)], dim=-1).reshape(
        cfg.rope_max_height, cfg.rope_max_width, -1
    )
    grids = [(1, 5, 7), (2, 20, 3)]
    expect = torch.cat(
        [table[:h, :w].reshape(-1, cfg.head_dim // 2).repeat(t, 1) for t, h, w in grids]
    )
    got = R.rope2d_freqs_cis(grids, cfg, torch.device("cpu"))
    assert torch.equal(torch.view_as_real(got), torch.view_as_real(expect))
    with pytest.raises(ValueError):
        R.rope2d_freqs_cis([(1, 21, 3)], cfg, torch.device("cpu"))


def test_rms_norm_default_eps_is_fp32_epsilon_not_the_documented_bf16_one():
    """nn.RMSNorm(dim) has eps=None; PyTorch 2.8 runs 2**-23 even for BF16 inputs."""
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(64, 256, generator=g) * 0.01).to(torch.bfloat16)
    w = torch.randn(256, generator=g).to(torch.bfloat16)
    default = R.rms_norm_hf(x, w, None)
    assert torch.equal(default, F.rms_norm(x, (256,), w, 2.0**-23))
    assert not torch.equal(default, F.rms_norm(x, (256,), w, 2.0**-7))


def test_interpolation_identity_and_shapes():
    table = torch.randn(8, 8, 16)
    assert torch.equal(R.interpolate_pos_emb(table, 8, 8), table.flatten(end_dim=1))
    assert R.interpolate_pos_emb(table, 5, 11).shape == (55, 16)
    tw = R.time_weight_table(16, 4, torch.float32)
    cfg = dataclasses.replace(R.MoonViTConfig(), pos_emb_height=8, pos_emb_width=8, hidden_size=16)
    out = R.pos_emb_tokens(table, tw, [(1, 3, 4), (2, 3, 4)], cfg)
    assert out.shape == (12 + 24, 16)
    with pytest.raises(ValueError):
        R.pos_emb_tokens(table, tw, [(5, 3, 4)], cfg)


# ---------------------------------------------------------------------------------------------
# nn.Module mirror of the HF structure (independent code path, same math)
# ---------------------------------------------------------------------------------------------

SMALL = dataclasses.replace(
    R.MoonViTConfig(),
    hidden_size=64,
    num_layers=2,
    num_heads=2,
    qkv_hidden_size=128,
    intermediate_size=128,
    pos_emb_height=8,
    pos_emb_width=8,
    text_hidden_size=96,
)


class MirrorBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm0, self.norm1 = nn.RMSNorm(c.hidden_size), nn.RMSNorm(c.hidden_size)
        self.wqkv = nn.Linear(c.hidden_size, 3 * c.qkv_hidden_size, bias=False)
        self.wo = nn.Linear(c.qkv_hidden_size, c.hidden_size, bias=False)
        self.fc0 = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.fc1 = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)
        self.heads = c.num_heads

    def forward(self, x, mask, freqs_cis):
        h = self.norm0(x)
        qkv = self.wqkv(h).view(x.shape[0], 3, self.heads, -1)
        q, k, v = torch.unbind(qkv, dim=-3)
        fc = freqs_cis.unsqueeze(-2)
        qc = torch.view_as_complex(q.float().view(*q.shape[:-1], -1, 2))
        kc = torch.view_as_complex(k.float().view(*q.shape[:-1], -1, 2))
        q = torch.view_as_real(qc * fc).flatten(-2).type_as(q)
        k = torch.view_as_real(kc * fc).flatten(-2).type_as(k)
        qt, kt, vt = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        w = qt @ kt.transpose(-2, -1) / math.sqrt(qt.shape[-1])
        w = w.masked_fill(~mask, torch.finfo(w.dtype).min)
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(qt.dtype)
        a = (w @ vt).transpose(0, 1).reshape(x.shape[0], -1)
        x = x + self.wo(a)
        return x + self.fc1(F.gelu(self.fc0(self.norm1(x)), approximate="tanh"))


def _mirror_forward(weights, c, pv, grids):
    conv = nn.Conv2d(3, c.hidden_size, 14, 14, bias=False)
    conv.weight.data.copy_(weights["vision_tower.patch_embed.proj.weight"])
    x = conv(pv).view(pv.shape[0], -1)
    table = weights["vision_tower.patch_embed.pos_emb.weight"]
    pos = []
    for t, h, w in grids:
        p2 = F.interpolate(table.permute(2, 0, 1).unsqueeze(0), size=(h, w), mode="bilinear")
        p2 = p2.squeeze(0).permute(1, 2, 0).flatten(0, 1)
        if t > 1:
            tw = R.time_weight_table(c.hidden_size, 4, table.dtype)
            p2 = p2.unsqueeze(0).repeat(t, 1, 1) + tw[:t].unsqueeze(1)
        pos.append(p2.reshape(-1, c.hidden_size))
    x = x + torch.cat(pos)
    seq = x.shape[0]
    mask = torch.zeros(1, seq, seq, dtype=torch.bool)
    o = 0
    for t, h, w in grids:
        mask[..., o : o + t * h * w, o : o + t * h * w] = True
        o += t * h * w
    freqs = R.rope2d_freqs_cis(grids, c, torch.device("cpu"))
    for i in range(c.num_layers):
        b = MirrorBlock(c)
        pre = f"vision_tower.encoder.blocks.{i}."
        for name, mod in [
            ("norm0", b.norm0),
            ("norm1", b.norm1),
            ("wqkv", b.wqkv),
            ("wo", b.wo),
            ("mlp.fc0", b.fc0),
            ("mlp.fc1", b.fc1),
        ]:
            mod.weight.data.copy_(weights[pre + name + ".weight"])
        x = b(x, mask, freqs)
    final = nn.RMSNorm(c.hidden_size)
    final.weight.data.copy_(weights["vision_tower.encoder.final_layernorm.weight"])
    x = final(x)
    outs, pre = [], 0
    for t, h, w in grids:
        s = x[pre : pre + t * h * w].view(t, h // 2, 2, w // 2, 2, -1)
        s = s.permute(0, 1, 3, 2, 4, 5).contiguous().mean(0)
        outs.append(s.view((h // 2) * (w // 2), 4, -1))
        pre += t * h * w
    lengths = [o.shape[0] for o in outs]
    z = torch.cat([o.view(o.shape[0], -1) for o in outs])
    l0 = nn.Linear(c.merged_dim, c.merged_dim, bias=False)
    l2 = nn.Linear(c.merged_dim, c.text_hidden_size, bias=False)
    l0.weight.data.copy_(weights["mm_projector.proj.0.weight"])
    l2.weight.data.copy_(weights["mm_projector.proj.2.weight"])
    post = nn.RMSNorm(c.text_hidden_size, eps=c.projector_ln_eps)
    post.weight.data.copy_(weights["mm_projector.post_norm.weight"])
    return post(l2(nn.GELU()(l0(z)))), lengths


def _random_weights(c, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, shape in R.expected_weight_shapes(c).items():
        if k.endswith(
            ("norm0.weight", "norm1.weight", "final_layernorm.weight", "post_norm.weight")
        ):
            out[k] = 1.0 + 0.1 * torch.randn(shape, generator=g)
        elif "pos_emb" in k:
            out[k] = torch.randn(shape, generator=g)
        else:
            out[k] = torch.randn(shape, generator=g) / math.sqrt(
                shape[-1] if len(shape) == 2 else 588
            )
    return out


@pytest.mark.parametrize("grids", [[(1, 4, 6)], [(1, 4, 4), (1, 6, 2), (2, 2, 4)], [(1, 8, 8)]])
def test_transcription_matches_the_module_mirror(grids):
    torch.manual_seed(1)
    w = _random_weights(SMALL)
    n = sum(t * h * ww for t, h, ww in grids)
    pv = torch.randn(n, 3, 14, 14)
    ref, counts = R.vision_reference(w, SMALL, pv, grids)
    mir, mcounts = _mirror_forward(w, SMALL, pv, grids)
    assert counts == mcounts == [(h // 2) * (ww // 2) for _, h, ww in grids]
    torch.testing.assert_close(ref, mir, atol=2e-4, rtol=2e-4)
    # eager (HF dense-mask) attention is the same math as the per-image SDPA
    ref_e, _ = R.vision_reference(w, SMALL, pv, grids, attention="eager")
    torch.testing.assert_close(ref_e, mir, atol=2e-4, rtol=2e-4)


def test_packed_reference_equals_per_image_reference_in_fp32():
    torch.manual_seed(2)
    w = _random_weights(SMALL)
    grids = [(1, 4, 4), (1, 6, 2)]
    pv = torch.randn(16 + 12, 3, 14, 14)
    packed, counts = R.vision_reference(w, SMALL, pv, grids)
    a, _ = R.vision_reference(w, SMALL, pv[:16], grids[:1])
    b, _ = R.vision_reference(w, SMALL, pv[16:], grids[1:])
    torch.testing.assert_close(packed, torch.cat([a, b]), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------------------------
# config / weights
# ---------------------------------------------------------------------------------------------

VISION_CONFIG = {
    "activation_func": "gelu_pytorch_tanh",
    "attn_bias": False,
    "init_pos_emb_height": 64,
    "init_pos_emb_time": 4,
    "init_pos_emb_width": 64,
    "linear_bias": False,
    "merge_kernel_size": [2, 2],
    "merge_type": "sd2_tpool",
    "mlp_type": "mlp2",
    "mm_hidden_size": 1024,
    "mm_projector_type": "patchmergerv2",
    "norm_type": "rmsnorm",
    "patch_embed_proj_bias": False,
    "patch_size": 14,
    "pos_emb_interpolation_mode": "bilinear",
    "pos_emb_type": "divided_fixed",
    "projector_hidden_act": "gelu",
    "projector_ln_eps": 1e-5,
    "qkv_hidden_size": 1536,
    "text_hidden_size": 7168,
    "vt_hidden_size": 1024,
    "vt_intermediate_size": 4096,
    "vt_num_attention_heads": 12,
    "vt_num_hidden_layers": 27,
}


def test_from_model_config_accepts_k31_and_rejects_drift(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"vision_config": VISION_CONFIG}))
    assert R.MoonViTConfig.from_model_config(str(p)) == R.MoonViTConfig()
    for key, val in [
        ("norm_type", "layernorm"),
        ("vt_num_hidden_layers", 26),
        ("mm_projector_type", "patchmerger"),
        ("pos_emb_interpolation_mode", "bicubic"),
    ]:
        bad = copy.deepcopy(VISION_CONFIG)
        bad[key] = val
        p.write_text(json.dumps({"vision_config": bad}))
        with pytest.raises(ValueError):
            R.MoonViTConfig.from_model_config(str(p))


def test_expected_weight_inventory_is_168_keys():
    shapes = R.expected_weight_shapes(R.MoonViTConfig())
    assert len(shapes) == 168
    n = sum(math.prod(s) for s in shapes.values())
    assert n == 447_358_976  # = (92289328 + 802448352 shard bytes) / 2 minus headers


@pytest.mark.skipif(
    not os.path.isdir(WEIGHTS_DIR), reason=f"K3.1 vision weights not at {WEIGHTS_DIR}"
)
def test_real_weights_load_and_fail_closed(tmp_path):
    w = R.load_vision_weights(WEIGHTS_DIR)
    assert len(w) == 168 and all(v.dtype == torch.bfloat16 for v in w.values())
    cfg = R.MoonViTConfig.from_model_config(os.path.join(WEIGHTS_DIR, "config.json"))
    assert cfg == R.MoonViTConfig()
    index = json.load(open(os.path.join(WEIGHTS_DIR, "model.safetensors.index.json")))
    del index["weight_map"]["mm_projector.post_norm.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="differ from the config"):
        R.load_vision_weights(str(tmp_path))


@pytest.mark.skipif(
    not (os.path.isdir(WEIGHTS_DIR) and torch.cuda.is_available()),
    reason="needs the K3.1 vision weights and a CUDA device",
)
def test_real_weight_reference_runs_and_counts_match_the_processor():
    dev = torch.device("cuda")
    w = R.load_vision_weights(WEIGHTS_DIR, device=dev)
    rng = np.random.default_rng(0)
    imgs = [
        R.prepare_image(rng.integers(0, 256, hw + (3,), dtype=np.uint8))
        for hw in [(60, 90), (28, 28)]
    ]
    pv, gt = R.processor_pixel_values(imgs)
    feats, counts = R.vision_reference(w, R.MoonViTConfig(), pv.to(dev), gt.tolist())
    assert counts == [im.num_soft_tokens for im in imgs] == [im.resize.num_tokens for im in imgs]
    assert feats.shape == (sum(counts), 7168) and feats.dtype == torch.bfloat16
    assert torch.isfinite(feats.float()).all()
