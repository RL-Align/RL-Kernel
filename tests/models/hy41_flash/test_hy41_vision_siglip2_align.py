# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash SigLIP2 vision alignment and ple_mask zeroing (RFC #1408 row 42)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.hy41_flash.vision_siglip2 import (
    CONTRACT,
    HY41_SIGLIP2_HEAD_DIM,
    HY41_SIGLIP2_HIDDEN_SIZE,
    HY41_SIGLIP2_NUM_HEADS,
    HY41_SIGLIP2_NUM_LAYERS,
    HY41SigLIP2Config,
    HY41SigLIP2PatchMergerAdapter,
    _apply_2d_rope_ref,
    apply_hy41_engram_ple_mask,
    assert_visual_engram_zeroed,
    build_2d_rope_tables,
    build_hy41_image_spans_and_mrope,
    hy41_siglip2_2d_rope,
)

_IMG_START, _IMG_PAD, _IMG_END = 90001, 90002, 90003


def test_siglip2_default_config() -> None:
    assert CONTRACT == "hy41-vision-siglip2-align-v1"
    cfg = HY41SigLIP2Config()
    assert cfg.num_layers == HY41_SIGLIP2_NUM_LAYERS == 27
    assert cfg.hidden_size == HY41_SIGLIP2_HIDDEN_SIZE == 1152
    assert cfg.num_heads == HY41_SIGLIP2_NUM_HEADS == 16
    assert cfg.head_dim == HY41_SIGLIP2_HEAD_DIM == 72
    assert cfg.merged_hidden_size == 4608


def test_image_span_alignment_mrope_and_negatives() -> None:
    # Two images: (1, 4, 4) -> 4 merged tokens, (1, 2, 4) -> 2 merged tokens.
    ids = torch.tensor(
        [
            10,
            11,
            _IMG_START,
            _IMG_PAD,
            _IMG_PAD,
            _IMG_PAD,
            _IMG_PAD,
            _IMG_END,
            20,
            _IMG_START,
            _IMG_PAD,
            _IMG_PAD,
            _IMG_END,
            30,
        ],
        dtype=torch.int64,
    )
    plan = build_hy41_image_spans_and_mrope(
        ids,
        [(1, 4, 4), (1, 2, 4)],
        image_start_id=_IMG_START,
        image_pad_id=_IMG_PAD,
        image_end_id=_IMG_END,
    )
    assert len(plan.image_spans) == 2
    assert plan.ple_mask.tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    # Check 3D MRoPE axes for image 0 (mh=2, mw=2): height varies slowly, width varies fast.
    p0 = plan.mrope_position_ids_3d[:, 3:7]
    assert p0[0].tolist() == [3, 3, 3, 3]
    assert p0[1].tolist() == [3, 3, 4, 4]
    assert p0[2].tolist() == [3, 4, 3, 4]

    # Negative: off-by-one image_pad placeholder.
    bad_ids = torch.tensor([10, _IMG_START, _IMG_PAD, _IMG_PAD, _IMG_PAD, _IMG_END, 20])
    with pytest.raises(ValueError, match=r"\[placeholder_count_mismatch\]"):
        build_hy41_image_spans_and_mrope(
            bad_ids,
            [(1, 4, 4)],
            image_start_id=_IMG_START,
            image_pad_id=_IMG_PAD,
            image_end_id=_IMG_END,
        )

    # Negative: unclosed image_start.
    unclosed = torch.tensor([10, _IMG_START, _IMG_PAD, _IMG_PAD, _IMG_PAD, _IMG_PAD])
    with pytest.raises(ValueError, match=r"\[misaligned_image_span\]"):
        build_hy41_image_spans_and_mrope(
            unclosed,
            [(1, 4, 4)],
            image_start_id=_IMG_START,
            image_pad_id=_IMG_PAD,
            image_end_id=_IMG_END,
        )

    # Negative: odd grid indivisible by 2x2 merge.
    with pytest.raises(ValueError, match=r"\[invalid_patch_grid\]"):
        build_hy41_image_spans_and_mrope(
            torch.tensor([_IMG_START, _IMG_PAD, _IMG_END]),
            [(1, 3, 2)],
            image_start_id=_IMG_START,
            image_pad_id=_IMG_PAD,
            image_end_id=_IMG_END,
        )

    # Negative: nonzero masked Engram output caught fail-closed.
    feats = torch.ones((len(ids), 4, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match=r"\[nonzero_masked_engram\]"):
        assert_visual_engram_zeroed(feats, plan.ple_mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_2d_rope_merge_and_ple_mask_zero() -> None:
    torch.manual_seed(0)
    cfg = HY41SigLIP2Config()
    gh, gw = 16, 16
    T = gh * gw

    # 1. 2D RoPE forward & backward Triton vs FP32 reference.
    ch, sh, cw, sw = build_2d_rope_tables(gh, gw, head_dim=cfg.head_dim, device="cuda")
    x = torch.randn(T, cfg.num_heads, cfg.head_dim, device="cuda", dtype=torch.float32)
    g = torch.randn_like(x)
    x_tr = x.clone().requires_grad_(True)
    y_tr = hy41_siglip2_2d_rope(x_tr, ch, sh, cw, sw)
    y_tr.backward(g)

    y_ref = _apply_2d_rope_ref(x, ch, sh, cw, sw, inverse=False)
    gx_ref = _apply_2d_rope_ref(g, ch, sh, cw, sw, inverse=True)
    torch.testing.assert_close(y_tr, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_tr.grad, gx_ref, atol=1e-5, rtol=1e-5)

    # 2. 2x2 spatial patch merge + RMSNorm + MLP adapter.
    adapter = HY41SigLIP2PatchMergerAdapter(cfg).cuda()
    patches = torch.randn(T, cfg.hidden_size, device="cuda", dtype=torch.float32)
    normed = adapter.merge_and_norm(patches, gh, gw)
    assert normed.shape == ((gh // 2) * (gw // 2), 4608)
    out = adapter(patches, gh, gw)
    assert out.shape == ((gh // 2) * (gw // 2), 3072)

    # 3. Strict Engram ple_mask zeroing.
    ple_mask = torch.ones(T, device="cuda", dtype=torch.bool)
    ple_mask[10:80] = False
    engram_in = torch.randn(T, 4, 256, device="cuda", dtype=torch.float32)
    masked = apply_hy41_engram_ple_mask(engram_in, ple_mask)
    assert_visual_engram_zeroed(masked, ple_mask)
    assert torch.equal(masked[ple_mask], engram_in[ple_mask])
    assert torch.equal(masked[~ple_mask], torch.zeros_like(masked[~ple_mask]))
