# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 09: fused Q/K RMSNorm + RoPE + identity add.

Forward is bitwise against the eager golden chain; backward is bitwise run to
run, row-local ``dx`` is invariant to batch size, token count and head
placement, and all gradients are close to an fp64 autograd reference.
``benchmarks/vidu_s3/qk_rmsnorm_rope_identity_gate.py`` runs the full matrix,
including the released modules.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.reference.vidu_s3 import ops as golden_ops
from rl_engine.reference.vidu_s3 import rope as golden

BF = torch.bfloat16
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="strict Vidu S3 kernels need CUDA")
ORDERS = [pytest.param(True, "exp2", id="mini"), pytest.param(False, "exp", id="pro")]


def _golden(x, w, phases, *, wf32, normalize=True, embed=None, ids=None, **rot):
    n = golden_ops.rms_norm(x, w, eps=1e-6, weight_in_fp32=wf32) if normalize else x
    y = golden.apply_rotary(n, phases, **rot)
    if embed is None:
        return y
    e = embed[0] if ids is None else embed[ids]
    return y + (e.unsqueeze(1) if ids is not None and x.ndim == 3 else e)


def _data(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(shape, generator=gen) * 3 + 0.5).to(BF).cuda()
    w = (1 + 0.2 * torch.randn(128, generator=gen)).to(BF).cuda()
    embed = (0.5 * torch.randn(8, 128, generator=gen)).to(BF).cuda()
    g = torch.randn(shape, generator=gen).to(BF).cuda()
    return x, w, embed, g


def _run(x, w, phases, embed, ids, g, *, wf32, normalize=True):
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    xx, ww, ee = (t.detach().clone().requires_grad_(True) for t in (x, w, embed))
    out = qk_norm_rope(
        xx, ww, phases, weight_in_fp32=wf32, normalize=normalize, r_embed=ee, embed_ids=ids
    )
    out.backward(g)
    return out.detach(), xx.grad, ww.grad, ee.grad


@needs_cuda
@pytest.mark.parametrize("wf32,mode", ORDERS)
def test_forward_bitwise_vs_golden(wf32, mode):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    video = tables.video_rotary(((3, 12, 20),), 16, 128, "cuda", mode=mode)
    refs_grid = ((1, 12, 20), (1, 6, 10))
    refs = tables.video_rotary(refs_grid, 0, 128, "cuda", mode=mode, pinned=True)
    ids = torch.tensor([i for i, g in enumerate(refs_grid, 1) for _ in range(g[1] * g[2])]).cuda()
    audio = tables.temporal_rotary(133, 25, 32, "cuda", mode=mode, interpolation=25 / 3)
    x, w, embed, _ = _data((video.cos.shape[0], 16, 128), 0)
    xr, *_ = _data((refs.cos.shape[0], 16, 128), 1)
    xa, *_ = _data((25, 16, 128), 2)
    xb, *_ = _data((2, 4, video.cos.shape[0], 128), 3)
    for inp, ph, kw in (
        (x, video, dict(embed=embed)),
        (xr, refs, dict(embed=embed, ids=ids)),
        (xa, audio, {}),
        (x, video, dict(embed=embed, normalize=False)),
        (xb, video, dict(embed=embed)),
    ):
        ours = qk_norm_rope(
            inp,
            w,
            ph,
            weight_in_fp32=wf32,
            normalize=kw.get("normalize", True),
            r_embed=kw.get("embed"),
            embed_ids=kw.get("ids"),
        )
        assert torch.equal(ours, _golden(inp, w, ph, wf32=wf32, **kw)), kw


@needs_cuda
@pytest.mark.parametrize("wf32", [True, False])
def test_forward_fused_and_low_precision(wf32):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    edit = tables.video_rotary(((1, 12, 20),), 6, 128, "cuda", mode="pow")
    seg = tables.temporal_rotary(2, 1, 128, "cuda", mode="pow", dtype=BF)
    x, w, *_ = _data((edit.cos.shape[0], 16, 128), 4)
    for ph, rot in ((edit, {"fused": True}), (seg, {"low_precision": True})):
        ours = qk_norm_rope(x, w, ph, weight_in_fp32=wf32, **rot)
        assert torch.equal(ours, _golden(x, w, ph, wf32=wf32, **rot)), rot


@needs_cuda
@pytest.mark.parametrize("wf32,mode", ORDERS)
def test_backward_deterministic_and_invariant(wf32, mode):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables

    video = tables.video_rotary(((3, 12, 20),), 4, 128, "cuda", mode=mode)
    t = video.cos.shape[0]
    x, w, embed, g = _data((t, 16, 128), 5)
    first = _run(x, w, video, embed, None, g, wf32=wf32)
    again = _run(x, w, video, embed, None, g, wf32=wf32)
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    dx = first[1]
    cut = 2 * 12 * 20 + 7
    part = golden.RotaryPhases(video.cos[:cut], video.sin[:cut], video.widths)
    assert torch.equal(_run(x[:cut], w, part, embed, None, g[:cut], wf32=wf32)[1], dx[:cut])
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(0)).cuda()
    assert torch.equal(
        _run(x[:, perm], w, video, embed, None, g[:, perm], wf32=wf32)[1], dx[:, perm]
    )
    assert torch.equal(_run(x[:, 4:8], w, video, embed, None, g[:, 4:8], wf32=wf32)[1], dx[:, 4:8])
    xb, _, _, gb = _data((3, 4, t, 128), 6)
    full = _run(xb, w, video, embed, None, gb, wf32=wf32)
    for i in range(3):
        alone = _run(xb[i : i + 1], w, video, embed, None, gb[i : i + 1], wf32=wf32)
        assert torch.equal(alone[0], full[0][i : i + 1])
        assert torch.equal(alone[1], full[1][i : i + 1])


@needs_cuda
@pytest.mark.parametrize("wf32,mode", ORDERS)
@pytest.mark.parametrize("normalize", [True, False])
def test_backward_close_to_fp64(wf32, mode, normalize):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables

    refs_grid = ((1, 12, 20), (1, 6, 10))
    refs = tables.video_rotary(refs_grid, 0, 128, "cuda", mode=mode, pinned=True)
    ids = torch.tensor([i for i, g in enumerate(refs_grid, 1) for _ in range(g[1] * g[2])]).cuda()
    x, w, embed, g = _data((refs.cos.shape[0], 8, 128), 7)
    _, dx, dw, de = _run(x, w, refs, embed, ids, g, wf32=wf32, normalize=normalize)

    x64, w64, e64 = (t.detach().double().requires_grad_(True) for t in (x, w, embed))
    n = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + 1e-6) * w64 if normalize else x64
    half = torch.arange(128).cuda()
    starts = torch.where(half < 32, 0, torch.where(half < 80, 32, 80))
    widths = torch.where(half < 32, 32, 48)
    first = (half - starts) < widths // 2
    partner = torch.where(first, half + widths // 2, half - widths // 2)
    col = starts // 2 + (half - starts) % (widths // 2)
    c, s = refs.cos.double()[:, col][:, None], refs.sin.double()[:, col][:, None]
    y = n * c + torch.where(first, -n[..., partner], n[..., partner]) * s + e64[ids].unsqueeze(1)
    y.backward(g.double())

    def rel(a, b):
        return float((a.double() - b.double()).abs().max() / b.double().abs().max())

    assert rel(dx, x64.grad) < 1e-2
    assert rel(de, e64.grad) < 1e-2
    if normalize:
        assert rel(dw, w64.grad) < 1e-2
    else:
        assert dw is None


@needs_cuda
@pytest.mark.parametrize("bad", [8, -1])
def test_identity_ids_outside_the_table_are_refused(bad):
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    x, w, embed, _ = _data((4, 2, 128), seed=3)
    phases = golden.video_rotary(((1, 2, 2),), 0, 128, "cuda", mode="exp2")
    ids = torch.tensor([1, 2, 1, 7], device="cuda")
    ok = qk_norm_rope(x, w, phases, weight_in_fp32=True, r_embed=embed, embed_ids=ids)
    unchecked = qk_norm_rope(
        x, w, phases, weight_in_fp32=True, r_embed=embed, embed_ids=ids, check_range=False
    )
    assert torch.equal(ok, unchecked)
    ids[1] = bad
    with pytest.raises(IndexError, match="out of range"):
        qk_norm_rope(x, w, phases, weight_in_fp32=True, r_embed=embed, embed_ids=ids)


def test_fail_closed():
    pytest.importorskip("triton")
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    phases = golden.video_rotary(((1, 2, 2),), 0, 128, "cpu", mode="exp2")
    x = torch.zeros(4, 2, 128, dtype=BF)
    with pytest.raises(ValueError):
        qk_norm_rope(x, torch.ones(128, dtype=BF), phases, weight_in_fp32=True)
    if CUDA:
        cuda_phases = golden.video_rotary(((1, 2, 2),), 0, 64, "cuda", mode="exp2")
        with pytest.raises(ValueError, match="head_dim"):
            qk_norm_rope(
                torch.zeros(4, 2, 64, dtype=BF, device="cuda"),
                torch.ones(64, dtype=BF, device="cuda"),
                cuda_phases,
                weight_in_fp32=True,
            )


@needs_cuda
@pytest.mark.parametrize("wf32,mode", ORDERS)
def test_strided_weight_equals_its_dense_copy(wf32, mode):
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    phases = golden.video_rotary(((1, 4, 5),), 0, 128, "cuda", mode=mode)
    x, w, _, g = _data((20, 4, 128), 5)
    base = torch.full((256,), 7.0, dtype=BF, device="cuda")
    base[::2] = w

    def run(leaf, weight):
        xx = x.clone().requires_grad_(True)
        out = qk_norm_rope(xx, weight, phases, weight_in_fp32=wf32)
        out.backward(g)
        return out.detach(), xx.grad, leaf.grad

    dense, strided = w.clone().requires_grad_(True), base.clone().requires_grad_(True)
    ref, got = run(dense, dense), run(strided, strided[::2])
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    assert torch.equal(got[2][::2], ref[2]) and not got[2][1::2].any()


@needs_cuda
@pytest.mark.parametrize("mode", ["exp2", "exp"])
@pytest.mark.parametrize("empty", [(0, 4, 5), (2, 0, 5), (2, 4, 0)])
def test_an_empty_grid_between_real_ones_changes_nothing(empty, mode):
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables

    real = ((1, 4, 6), (2, 3, 5))
    for pinned in (False, True):
        want = tables.video_rotary(real, 3, 128, "cuda", mode=mode, pinned=pinned)
        for grids in ((empty, *real), (real[0], empty, real[1]), (*real, empty)):
            got = tables.video_rotary(grids, 3, 128, "cuda", mode=mode, pinned=pinned)
            same_time = pinned or empty[0] == 0 or grids[-1] == empty
            assert got.cos.shape == want.cos.shape and bool(got.cos.isfinite().all())
            if same_time:
                assert torch.equal(got.cos, want.cos) and torch.equal(got.sin, want.sin)


@needs_cuda
def test_an_embedding_table_without_rows_is_refused():
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope

    phases = golden.video_rotary(((1, 2, 2),), 0, 128, "cuda", mode="exp2")
    x, w, _, _ = _data((4, 2, 128), 0)
    with pytest.raises(ValueError, match="at least one row"):
        qk_norm_rope(x, w, phases, weight_in_fp32=True, r_embed=x.new_zeros(0, 128))
