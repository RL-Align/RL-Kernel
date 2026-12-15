# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for DSv4.1-1214 CUDA deterministic vision tower, bias_vl, and Engram masking (#1125 24)."""

from __future__ import annotations

import importlib.util
import os
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from rl_engine.models.deepseek_v41.engram import (
    DEAD,
    engram_image_gate_mask,
    mask_engram_windows_for_images,
)
from rl_engine.models.deepseek_v41.image_processor import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    ImageArgs,
    ImageInput,
    build_vl_inputs,
    image_token_types,
    load_image,
    num_image_tokens,
    plan_image_grid,
    prepare_vl_inputs,
)
from rl_engine.models.deepseek_v41.loader import random_vision_checkpoint
from rl_engine.models.deepseek_v41.moe import route_topk_vl_reference
from rl_engine.models.deepseek_v41.prompt_encoding import encode_messages
from rl_engine.models.deepseek_v41.vision import Dsv41VisionTower, VisionDims


def _synth_pil(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


# --------------------------------------------------------------------------- CPU unit tests


def test_image_processor_grid_and_tokenize_prompt_wiring():
    args = ImageArgs()
    for w, h in ((448, 448), (1920, 1080), (100, 100), (2000, 200), (200, 2000)):
        nh, nw, bh, bw = plan_image_grid(w, h, args)
        assert num_image_tokens(nh, nw) <= args.vision_max_n_token
        assert bh % args.vision_patch_size == 0 and bw % args.vision_patch_size == 0

    img = _synth_pil(448, 336, seed=1)
    patches, n_vh, n_vw, n_lh, n_lw = load_image(img, args)
    assert patches.dtype == torch.bfloat16
    assert tuple(patches.shape) == (n_vh * n_vw, 3, 14, 14)
    types = image_token_types(n_lh, n_lw)
    assert int(types[0]) == IMAGE_START and int(types[-1]) == IMAGE_END
    assert int((types == IMAGE).sum()) == n_lh * n_lw
    assert int((types == IMAGE_NEW_LINE).sum()) == n_lh

    # build_vl_inputs expands placeholders
    tokens, ttypes, inputs = build_vl_inputs([10, 129264, 20], [img], 129264, args)
    assert inputs is not None and len(inputs) == 1
    assert inputs[0].start == 1
    assert ttypes[0] == TEXT and ttypes[-1] == TEXT
    assert len(tokens) == 2 + types.numel()

    # Mismatched count fails closed
    with pytest.raises(ValueError, match="Found 1 image tokens but got 0 images"):
        build_vl_inputs([10, 129264, 20], [], 129264, args)


def test_prepare_vl_inputs_rejects_plain_str_and_honors_prompt_boundaries():
    from tests.models.deepseek_v41.test_dsv41_tokenize_prompt import _make_synthetic_fast_tokenizer

    tok = _make_synthetic_fast_tokenizer()
    img_id = tok.backend_tokenizer.token_to_id("<｜deepseek_image｜>")
    args = ImageArgs(image_token_id=img_id)
    img = _synth_pil(280, 280, seed=2)
    prompt, _ = encode_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe <｜User｜>"},
                    {"type": "image_url", "image_url": {"url": "dummy.png"}},
                ],
            }
        ],
        thinking_mode="chat",
        return_multi_modal_data=True,
    )
    tokens, ttypes, inputs = prepare_vl_inputs(prompt, [img], tok, args, strict_prompt=True)
    assert inputs is not None and len(inputs) == 1
    assert tokens.count(img_id) == inputs[0].types.numel()

    with pytest.raises(TypeError, match="intact prompt"):
        prepare_vl_inputs(str(prompt), [img], tok, args, strict_prompt=True)


def test_engram_image_token_masking_cpu():
    ids = torch.tensor([10, 20, 129264, 129264, 30, 40], dtype=torch.long)
    mask = engram_image_gate_mask(ids, image_token_id=129264)
    assert mask.tolist() == [True, True, False, False, True, True]

    combined = engram_image_gate_mask(
        ids, torch.tensor([True, False, True, True, True, True]), image_token_id=129264
    )
    assert combined.tolist() == [True, False, False, False, True, True]

    win = torch.tensor(
        [
            [10, -1, -1, -1],
            [20, 10, -1, -1],
            [129264, 20, 10, -1],
            [129264, 129264, 20, 10],
            [30, 129264, 129264, 20],
            [40, 30, 129264, 129264],
        ],
        dtype=torch.long,
    )
    masked = mask_engram_windows_for_images(win, image_token_id=129264)
    assert int(masked[2, 0]) == DEAD and int(masked[4, 1]) == DEAD
    assert int(masked[1, 0]) == 20 and int(masked[5, 0]) == 40


def test_bias_vl_router_reference_matches_official_formula_cpu():
    g = torch.Generator().manual_seed(42)
    t, e = 16, 384
    logits = torch.randn(t, e, generator=g)
    bias = torch.randn(e, generator=g)
    bias_vl = torch.randn(e, generator=g) * 2.0
    img_mask = torch.tensor([i % 3 == 0 for i in range(t)], dtype=torch.bool)

    w, ids = route_topk_vl_reference(logits, bias, bias_vl, img_mask, 1.5)
    # Check text rows equal text-only route_topk and image rows equal bias_vl route_topk
    from rl_engine.kernels.ops.pytorch.router.dsv4_router import route_topk

    w_txt, i_txt = route_topk(logits, bias, 1.5)
    w_img, i_img = route_topk(logits, bias_vl, 1.5)
    assert torch.equal(w[~img_mask], w_txt[~img_mask])
    assert torch.equal(ids[~img_mask], i_txt[~img_mask])
    assert torch.equal(w[img_mask], w_img[img_mask])
    assert torch.equal(ids[img_mask], i_img[img_mask])
    # Distinct bias_vl causes distinct expert choices on image positions
    assert not torch.equal(ids[img_mask], i_txt[img_mask])


# --------------------------------------------------------------------------- CUDA GPU tests


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_vision_ops_and_aligner_downsample_parity():
    from rl_engine.models.deepseek_v41 import vision_ops as ops

    torch.manual_seed(0)
    dev = torch.device("cuda")
    # 1. aligner_downsample bit-for-bit equal to F.pad + F.unfold across odd & even grids
    for n_h, n_w in ((10, 10), (13, 17), (32, 32), (35, 29)):
        x = torch.randn(n_h * n_w, 128, dtype=torch.bfloat16, device=dev)
        got = ops.aligner_downsample(x, n_h, n_w, ratio=3)
        ref = x.view(n_h, n_w, -1).permute(2, 0, 1)
        ref = F.pad(ref, (0, -n_w % 3, 0, -n_h % 3))
        ref = F.unfold(ref.unsqueeze(0), 3, stride=3).squeeze(0).transpose(0, 1).contiguous()
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (n_h, n_w)

    # 2. RMSNorm matches official FP32 formula closely
    x = torch.randn(64, 1024, dtype=torch.bfloat16, device=dev)
    w = (1.0 + 0.1 * torch.randn(1024, device=dev)).float()
    y = ops.rmsnorm(x, w, 1e-6)
    xf = x.float()
    y_ref = (w * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
    assert float((y.float() - y_ref.float()).abs().max()) <= 0.02

    # 3. Fixed-tile linear batch-invariance (row 0 identical at M=1 vs M=73 vs M=257)
    a = torch.randn(257, 1024, dtype=torch.bfloat16, device=dev)
    wt = torch.randn(1024, 1024, dtype=torch.bfloat16, device=dev) * (1024**-0.5)
    b = torch.randn(1024, dtype=torch.bfloat16, device=dev) * 0.05
    res = torch.randn(257, 1024, dtype=torch.bfloat16, device=dev)
    y1 = ops.linear(a[:1], wt, b, res[:1], backend="triton")
    y73 = ops.linear(a[:73], wt, b, res[:73], backend="triton")
    y257 = ops.linear(a, wt, b, res, backend="triton")
    assert torch.equal(y1.view(torch.int16), y73[:1].view(torch.int16))
    assert torch.equal(y1.view(torch.int16), y257[:1].view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_vision_tower_zero_mismatch_a0_c0_c1_c2():
    dims = VisionDims(dim=256, n_heads=4, inter_dim=512, n_layers=4, llm_dim=512)
    tensors = random_vision_checkpoint(
        n_layers=dims.n_layers,
        dim=dims.dim,
        inter_dim=dims.inter_dim,
        patch_size=dims.patch_size,
        downsample_ratio=dims.downsample_ratio,
        llm_dim=dims.llm_dim,
        seed=5,
        device="cuda",
    )
    tower = Dsv41VisionTower.from_tensors(tensors, dims=dims, n_layers=dims.n_layers)

    g = torch.Generator(device="cuda").manual_seed(17)
    grids = [(12, 12), (15, 9), (7, 14), (11, 13)]
    imgs = [
        (torch.randn(h * w, 3, 14, 14, generator=g, device="cuda", dtype=torch.bfloat16), h, w)
        for h, w in grids
    ]

    # A0 / C0: packed vs per-image alone -> 0 differing cells across ALL stages!
    packed_out, packed_stages = tower.encode_images_traced(imgs, record_stages=True)
    alone_out, alone_stages = [], []
    for im in imgs:
        o, st = tower.encode_images_traced([im], record_stages=True)
        alone_out.append(o[0])
        alone_stages.append(st[0])

    for i in range(len(imgs)):
        assert torch.equal(packed_out[i].view(torch.int16), alone_out[i].view(torch.int16))
        for stage in packed_stages[i]:
            assert torch.equal(
                packed_stages[i][stage].view(torch.int16),
                alone_stages[i][stage].view(torch.int16),
            ), f"A0/C0 mismatch image {i} stage {stage}"

    # C1: pack order reversed -> 0 differing cells!
    rev_out, rev_stages = tower.encode_images_traced(list(reversed(imgs)), record_stages=True)
    rev_out.reverse()
    rev_stages.reverse()
    for i in range(len(imgs)):
        assert torch.equal(packed_out[i].view(torch.int16), rev_out[i].view(torch.int16))
        for stage in packed_stages[i]:
            assert torch.equal(
                packed_stages[i][stage].view(torch.int16),
                rev_stages[i][stage].view(torch.int16),
            ), f"C1 mismatch image {i} stage {stage}"

    # C2: repeat run -> 0 differing cells!
    rep_out = tower.encode_images(imgs)
    for i in range(len(imgs)):
        assert torch.equal(packed_out[i].view(torch.int16), rep_out[i].view(torch.int16))

    # merge_image_embeddings on 2D [T, llm_dim]
    t0 = image_token_types(-(-grids[0][0] // 3), -(-grids[0][1] // 3))
    im_in = ImageInput(0, 3, imgs[0][0], grids[0][0], grids[0][1], t0)
    h2d = torch.zeros(3 + t0.numel() + 2, dims.llm_dim, dtype=torch.bfloat16, device="cuda")
    tower.merge_image_embeddings(h2d, [im_in])
    assert torch.equal(h2d[3], tower.image_start)
    assert torch.equal(h2d[3 + t0.numel() - 1], tower.image_end)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_bias_vl_kernel_and_vision_false_regression():
    try:
        import rl_engine._C as ext
    except ImportError:
        pytest.skip("CUDA rl_engine._C required")
    if not hasattr(ext, "dsv4_router_topk"):
        pytest.skip("dsv4_router_topk missing from rl_engine._C")

    from rl_engine.models.deepseek_v41.moe import route_topk_vl_cuda

    g = torch.Generator(device="cuda").manual_seed(99)
    logits = torch.randn(32, 384, generator=g, device="cuda", dtype=torch.float32)
    bias = torch.randn(384, generator=g, device="cuda", dtype=torch.float32)
    bias_vl = torch.randn(384, generator=g, device="cuda", dtype=torch.float32) * 2.0
    img_mask = torch.tensor([i % 4 == 0 for i in range(32)], device="cuda", dtype=torch.bool)

    w_cuda, id_cuda = route_topk_vl_cuda(logits, bias, bias_vl, img_mask, 1.5)
    w_ref, id_ref = route_topk_vl_reference(
        logits.cpu(), bias.cpu(), bias_vl.cpu(), img_mask.cpu(), 1.5
    )
    assert torch.equal(id_cuda.cpu(), id_ref)
    assert torch.allclose(w_cuda.cpu(), w_ref, atol=1e-6, rtol=1e-6)

    # Bit-exact parity vs #867 route_topk_cuda on text rows (bias) and image rows (bias_vl)
    from rl_engine.kernels.ops.cuda.router import route_topk_cuda

    w_txt, id_txt = route_topk_cuda(logits, bias, 1.5)
    w_vl, id_vl = route_topk_cuda(logits, bias_vl, 1.5)
    assert torch.equal(id_cuda[~img_mask], id_txt[~img_mask])
    assert torch.equal(w_cuda[~img_mask], w_txt[~img_mask])
    assert torch.equal(id_cuda[img_mask], id_vl[img_mask])
    assert torch.equal(w_cuda[img_mask], w_vl[img_mask])

    # vision=False (image_mask=None, bias_vl=None) equals #867 route_topk_cuda bit-for-bit
    w_txt_vl, id_txt_vl = route_topk_vl_cuda(logits, bias, None, None, 1.5)
    assert torch.equal(id_txt_vl, id_txt) and torch.equal(w_txt_vl, w_txt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_real_1214_vision_weights_against_official_inference_vision():
    vdir = os.environ.get("DSV41_1214_VISION_DIR")
    meta_dir = os.environ.get("DSV41_1214_META")
    if not vdir or not pathlib.Path(vdir).is_dir() or not meta_dir:
        pytest.skip("set DSV41_1214_VISION_DIR and DSV41_1214_META for real 1214 ViT test")

    tower = Dsv41VisionTower.from_checkpoint(vdir, device="cuda")

    # Load official 1214 inference/vision.py
    spec = importlib.util.spec_from_file_location(
        "official_1214_vision", str(pathlib.Path(meta_dir) / "inference" / "vision.py")
    )
    assert spec is not None and spec.loader is not None
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)

    args = SimpleNamespace(
        vision_dim=1024,
        vision_n_heads=16,
        vision_inter_dim=2816,
        vision_n_layers=32,
        vision_patch_size=14,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=3,
        dim=5120,
    )
    vit_off = off.ViT(args).to(device="cuda", dtype=torch.bfloat16).eval()
    al_off = off.Aligner(args).to(device="cuda", dtype=torch.bfloat16).eval()
    from rl_engine.models.deepseek_v41.loader import load_vision_tensors

    raw = load_vision_tensors(vdir, n_layers=32, device="cuda")
    vit_sd = {k[len("vision.") :]: v for k, v in raw.items() if k.startswith("vision.")}
    al_sd = {k[len("aligner.") :]: v for k, v in raw.items() if k.startswith("aligner.")}
    vit_off.load_state_dict(vit_sd, strict=True)
    al_off.load_state_dict(al_sd, strict=True)
    # Official RMSNorm weights are FP32
    for m in vit_off.modules():
        if isinstance(m, off.RMSNorm):
            m.weight.data = m.weight.data.float()

    img_args = ImageArgs()
    p1, h1, w1, _, _ = load_image(_synth_pil(448, 448, seed=11), img_args)
    p2, h2, w2, _, _ = load_image(_synth_pil(560, 420, seed=22), img_args)
    imgs = [(p1.cuda(), h1, w1), (p2.cuda(), h2, w2)]

    out_packed = tower.encode_images(imgs)
    out_alone = [tower.encode_images([im])[0] for im in imgs]
    for a, b in zip(out_packed, out_alone, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))

    with torch.inference_mode():
        for (patches, nh, nw), got in zip(imgs, out_packed, strict=True):
            # Official ViT cos/sin lives on CPU unless moved; move module cos/sin via hook or cuda
            cos, sin = off.get_vision_cos_sin(nh, nw, vit_off.rope_dim, vit_off.rope_theta)
            x = vit_off.patch_embed(patches)
            cos, sin = cos.cuda(), sin.cuda()
            for blk in vit_off.blocks:
                x = blk(x, cos, sin)
            x = vit_off.norm(x)
            ref = al_off(x, nh, nw)
            rel_fro = float((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))
            cos_sim = float(
                torch.nn.functional.cosine_similarity(
                    got.float().flatten().unsqueeze(0), ref.float().flatten().unsqueeze(0)
                ).item()
            )
            assert rel_fro < 0.05, f"real 1214 ViT+aligner rel_fro={rel_fro:.4f} too large"
            assert cos_sim > 0.999, f"real 1214 ViT+aligner cos_sim={cos_sim:.6f} too low"
