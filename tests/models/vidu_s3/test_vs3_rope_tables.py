# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 10: strict Vidu S3 phase tables and rotation.

CUDA tests check the strict Triton tables and rotation bit for bit against the
golden (the golden's own CPU checks are in ``test_vs3_reference.py``).
``benchmarks/vidu_s3/rope_phase_tables_gate.py`` runs the full matrix, including
the released kernels.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3.config import preset
from rl_engine.reference.vidu_s3 import block as golden_block
from rl_engine.reference.vidu_s3 import rope as golden

BF = torch.bfloat16
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="strict Vidu S3 RoPE kernels need CUDA")
MODES = ("exp2", "pow", "exp")


# ----------------------------------------------------------------------------- strict (CUDA)


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "grids,start,pinned",
    [
        (((3, 32, 32),), 4, False),
        (((1, 32, 32), (1, 16, 24)), 0, True),
        (((1, 32, 32), (1, 16, 24)), 0, False),
        (((2, 7, 5), (3, 1, 9)), 1, False),
        (((16, 30, 52),), 0, False),
        (((3, 30, 52),), 16, False),
    ],
)
def test_video_tables_bitwise(mode, grids, start, pinned):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    a = strict.video_rotary(grids, start, 128, "cuda", mode=mode, pinned=pinned)
    g = golden.video_rotary(grids, start, 128, "cuda", mode=mode, pinned=pinned)
    assert a.widths == g.widths == (32, 48, 48)
    assert torch.equal(a.cos, g.cos) and torch.equal(a.sin, g.sin)


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
def test_temporal_tables_bitwise(mode):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    for start, length, interp in ((0, 8, 25 / 3), (183, 475, 25 / 3), (5, 64, 1.0)):
        a = strict.temporal_rotary(start, length, 32, "cuda", mode=mode, interpolation=interp)
        g = golden.temporal_rotary(start, length, 32, "cuda", mode=mode, interpolation=interp)
        assert torch.equal(a.cos, g.cos) and torch.equal(a.sin, g.sin)
    a = strict.temporal_rotary(2, 1, 128, "cuda", mode=mode, dtype=BF)
    g = golden.temporal_rotary(2, 1, 128, "cuda", mode=mode, dtype=BF)
    assert a.cos.dtype == BF and torch.equal(a.cos, g.cos) and torch.equal(a.sin, g.sin)


@needs_cuda
def test_golden_pow_matches_libdevice():
    """Regression for the golden fix: torch.pow missed 1 ulp on 48-wide pow tables."""
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    for width in range(16, 257, 16):
        a = strict.temporal_rotary(1, 1, width, "cuda", mode="pow")
        g = golden.temporal_rotary(1, 1, width, "cuda", mode="pow")
        assert torch.equal(a.cos, g.cos) and torch.equal(a.sin, g.sin), width


@needs_cuda
@pytest.mark.parametrize("mode", MODES)
def test_rotation_forms_bitwise(mode):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2 * 16 * 16, 8, 128, generator=gen).to(BF).cuda()
    xb = torch.randn(2, 4, 2 * 16 * 16, 128, generator=gen).to(BF).cuda()
    xa = torch.randn(25, 8, 128, generator=gen).to(BF).cuda()
    video = strict.video_rotary(((2, 16, 16),), 3, 128, "cuda", mode=mode)
    audio = strict.temporal_rotary(8, 25, 32, "cuda", mode=mode, interpolation=25 / 3)
    segment = strict.temporal_rotary(2, 1, 128, "cuda", mode=mode, dtype=BF)
    for inp, ph, kw in (
        (x, video, {}),
        (x, video, {"fused": True}),
        (xb, video, {}),
        (x.transpose(0, 1).contiguous().transpose(0, 1), video, {}),
        (xa, audio, {}),
        (x, segment, {"low_precision": True}),
        (x, video, {"output_dtype": torch.float32}),
    ):
        ours = strict.apply_rotary(inp, ph, **kw)
        assert torch.equal(ours, golden.apply_rotary(inp, ph, **kw)), kw
    tail = strict.apply_rotary(xa, audio)
    assert torch.equal(tail[..., 32:], xa[..., 32:])


@needs_cuda
@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_avatar_tables_match_golden_positions(variant):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    cfg = preset(variant)
    for past_frames, past_audio in ((0, 0), (16, 133)):
        kw = dict(
            frames=3,
            grid=(8, 12),
            past_frames=past_frames,
            past_audio=past_audio,
            audio_tokens=25,
            reference_grids=((1, 8, 12), (1, 6, 10)),
            device="cuda",
        )
        ours = strict.avatar_phase_tables(cfg, **kw)
        ref = golden_block.avatar_positions(cfg, **kw)
        for field in ("video", "audio", "history_video", "history_audio", "references"):
            assert torch.equal(getattr(ours, field).cos, getattr(ref, field).cos), field
            assert torch.equal(getattr(ours, field).sin, getattr(ref, field).sin), field
        assert torch.equal(ours.reference_ids, ref.reference_ids)


def test_strict_tables_fail_closed_without_cuda():
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict

    with pytest.raises(ValueError):
        strict.video_rotary(((1, 2, 2),), 0, 128, "cpu", mode="exp2")
    with pytest.raises(ValueError):
        strict.temporal_rotary(0, 4, 32, "cpu", mode="exp")
