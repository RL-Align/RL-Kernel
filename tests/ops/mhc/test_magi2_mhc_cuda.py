# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA MAGI-2 mHC (RFC #1114 row 11): byte-equal to the golden on CUDA."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.mhc import magi2_mhc as g
from rl_engine.models.magi2.mhc_sinkhorn_profile import (
    MHC_SINKHORN_OPERATOR,
    mhc_sinkhorn_readback_from_execution,
    mhc_sinkhorn_request,
)
from rl_engine.models.magi2.strict_backend_profile import (
    MAGI2_CUDA_STRICT_PROFILE,
    Magi2ShapeRequest,
    Magi2Topology,
    TorchRuntimeReadbackProvider,
    strict_backend_environment,
    verify_strict_readback,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def c():
    from rl_engine.kernels.ops.cuda.mhc import magi2_mhc as module

    return module


def _same(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.numel() == 0:
        return
    eq = (a == b) | (torch.isnan(a) & torch.isnan(b))
    diff = (a.float() - b.float()).abs().max().item()
    assert bool(eq.all()), f"{(~eq).sum().item()} of {eq.numel()} differ; max {diff}"


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.numel() == 0:
        return
    view = torch.int16 if a.element_size() == 2 else torch.int32
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _inputs(t, h, dtype, seed=0, alpha=0.7):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = g.matmul_scale(h)
    ap = torch.tensor([alpha], dtype=torch.float32, device="cuda")
    ao = torch.tensor([alpha * 1.1], dtype=torch.float32, device="cuda")
    ar = torch.tensor([alpha * 0.9], dtype=torch.float32, device="cuda")
    bp = torch.randn(4, generator=gen, device="cuda") * 0.1
    bo = torch.randn(4, generator=gen, device="cuda") * 0.1
    br = torch.randn(4, 4, generator=gen, device="cuda") * 0.1
    raw_p = torch.randn(t, 4, generator=gen, device="cuda") * 2.0
    raw_o = torch.randn(t, 4, generator=gen, device="cuda") * 2.0
    raw_r = torch.randn(t, 4, 4, generator=gen, device="cuda") * 2.0
    streams = torch.randn(t, 4, h, generator=gen, device="cuda").to(dtype)
    sub = torch.randn(t, h, generator=gen, device="cuda").to(dtype)
    return scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub


CASES = [(1, 3072), (5, 384), (17, 3072), (70, 8)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("t,h", CASES)
def test_forward_byte_equal(c, t, h, dtype):
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        t, h, dtype, seed=t + h
    )
    hp = c.mhc_pre_affine_cuda(raw_p, ap, bp, scale, out_dtype=dtype)
    hpo = c.mhc_post_affine_cuda(raw_o, ao, bo, scale, out_dtype=dtype)
    hr = c.mhc_res_sinkhorn_cuda(raw_r, ar, br, scale, out_dtype=dtype)
    out = c.mhc_apply_pre_cuda(hp, streams)
    new = c.mhc_apply_post_cuda(streams, sub, hpo, hr)

    _same(hp, g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype))
    _same(hpo, g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype))
    _same(hr, g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype))
    _same(out, g.mhc_apply_pre(hp, streams))
    _same(new, g.mhc_apply_post(streams, sub, hpo, hr))


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("t,h", [(5, 384), (17, 3072), (9, 8)])
def test_backward_byte_equal(c, t, h, dtype, grad_dtype):
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        t, h, dtype, seed=2 * t + h
    )
    gen = torch.Generator(device="cuda").manual_seed(t + 99)
    h_pre = g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype)
    h_post = g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype)
    h_res = g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype)
    dy = torch.randn(t, h, generator=gen, device="cuda").to(grad_dtype)
    dnew = torch.randn(t, 4, h, generator=gen, device="cuda").to(grad_dtype)
    d_hpre = torch.randn(t, 4, generator=gen, device="cuda").to(grad_dtype)
    d_hpost = torch.randn(t, 4, generator=gen, device="cuda").to(grad_dtype)
    d_hres = torch.randn(t, 4, 4, generator=gen, device="cuda").to(grad_dtype)

    for got, want in zip(
        c.mhc_apply_pre_backward_cuda(dy, h_pre, streams),
        g.mhc_apply_pre_backward(dy, h_pre, streams),
        strict=True,
    ):
        _same(got, want)
    for got, want in zip(
        c.mhc_apply_post_backward_cuda(dnew, streams, sub, h_post, h_res),
        g.mhc_apply_post_backward(dnew, streams, sub, h_post, h_res),
        strict=True,
    ):
        _same(got, want)
    _same(
        c.mhc_pre_affine_backward_cuda(d_hpre, raw_p, ap, bp, scale),
        g.mhc_pre_affine_backward(d_hpre, raw_p, ap, bp, scale),
    )
    _same(
        c.mhc_post_affine_backward_cuda(d_hpost, raw_o, ao, bo, scale),
        g.mhc_post_affine_backward(d_hpost, raw_o, ao, bo, scale),
    )
    _same(
        c.mhc_res_sinkhorn_backward_cuda(d_hres, raw_r, ar, br, scale),
        g.mhc_res_sinkhorn_backward(d_hres, raw_r, ar, br, scale),
    )


def test_extreme_and_tie_sinkhorn_byte_equal(c):
    raw = torch.tensor(
        [
            [
                [4.0, 4.0, 1.0, 2.0],
                [3.0, 3.0, 3.0, 0.0],
                [1.0, 2.0, 3.0, 4.0],
                [0.0, 0.0, -1.0, -2.0],
            ],
            [
                [40.0, -40.0, 5.0, 1.0],
                [2.0, 2.0, 2.0, 2.0],
                [5.0, 5.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    alpha = torch.ones(1, device="cuda")
    bias = torch.zeros(4, 4, device="cuda")
    d = torch.randn(2, 4, 4, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda")
    _same(
        c.mhc_res_sinkhorn_cuda(raw, alpha, bias, 1.0, out_dtype=torch.float32),
        g.mhc_res_sinkhorn(raw, alpha, bias, 1.0, out_dtype=torch.float32),
    )
    _same(
        c.mhc_res_sinkhorn_cuda(raw, alpha, bias, 1.0, iters=1, out_dtype=torch.float32),
        g.mhc_res_sinkhorn(raw, alpha, bias, 1.0, iters=1, out_dtype=torch.float32),
    )
    _same(
        c.mhc_res_sinkhorn_backward_cuda(d, raw, alpha, bias, 1.0),
        g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, 1.0),
    )


def test_batch_invariance_and_recompute(c):
    dtype = torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        9, 384, dtype, seed=7
    )
    base_hp = c.mhc_pre_affine_cuda(raw_p, ap, bp, scale, out_dtype=dtype)
    base_hpo = c.mhc_post_affine_cuda(raw_o, ao, bo, scale, out_dtype=dtype)
    base_hr = c.mhc_res_sinkhorn_cuda(raw_r, ar, br, scale, out_dtype=dtype)
    base_out = c.mhc_apply_pre_cuda(base_hp, streams)
    base_new = c.mhc_apply_post_cuda(streams, sub, base_hpo, base_hr)
    # Recompute exact.
    _same(base_out, c.mhc_apply_pre_cuda(base_hp, streams))
    _same(base_new, c.mhc_apply_post_cuda(streams, sub, base_hpo, base_hr))

    # Insert an unrelated packed row; every original row must stay bit-identical.
    extra = torch.randn(
        1, 4, 384, generator=torch.Generator(device="cuda").manual_seed(8), device="cuda"
    ).to(dtype)
    extra_sub = torch.randn(
        1, 384, generator=torch.Generator(device="cuda").manual_seed(9), device="cuda"
    ).to(dtype)
    raw_p2 = torch.cat([raw_p[:4], torch.full((1, 4), 99.0, device="cuda"), raw_p[4:]])
    raw_o2 = torch.cat([raw_o[:4], torch.full((1, 4), -99.0, device="cuda"), raw_o[4:]])
    raw_r2 = torch.cat([raw_r[:4], torch.full((1, 4, 4), 77.0, device="cuda"), raw_r[4:]])
    streams2 = torch.cat([streams[:4], extra, streams[4:]])
    sub2 = torch.cat([sub[:4], extra_sub, sub[4:]])
    hp2 = c.mhc_pre_affine_cuda(raw_p2, ap, bp, scale, out_dtype=dtype)
    hpo2 = c.mhc_post_affine_cuda(raw_o2, ao, bo, scale, out_dtype=dtype)
    hr2 = c.mhc_res_sinkhorn_cuda(raw_r2, ar, br, scale, out_dtype=dtype)
    keep = [0, 1, 2, 3, 5, 6, 7, 8, 9]
    _same(hp2[keep], base_hp)
    _same(hpo2[keep], base_hpo)
    _same(hr2[keep], base_hr)
    _same(c.mhc_apply_pre_cuda(hp2, streams2)[keep], base_out)
    _same(c.mhc_apply_post_cuda(streams2, sub2, hpo2, hr2)[keep], base_new)

    # Backward packed-row invariance for streams and d_new.
    dnew = torch.randn(
        9, 4, 384, generator=torch.Generator(device="cuda").manual_seed(10), device="cuda"
    ).to(dtype)
    dnew2 = torch.cat([dnew[:4], torch.randn(1, 4, 384, device="cuda").to(dtype), dnew[4:]])
    got = c.mhc_apply_post_backward_cuda(dnew, streams, sub, base_hpo, base_hr)
    got2 = c.mhc_apply_post_backward_cuda(dnew2, streams2, sub2, hpo2, hr2)
    _same(got[0], got2[0][keep])
    _same(got[1], got2[1][keep])
    _same(got[2], got2[2][keep])
    _same(got[3], got2[3][keep])


def _full_step(c, scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub, dy, dnew):
    hp = c.mhc_pre_affine_cuda(raw_p, ap, bp, scale, out_dtype=streams.dtype)
    hpo = c.mhc_post_affine_cuda(raw_o, ao, bo, scale, out_dtype=streams.dtype)
    hr = c.mhc_res_sinkhorn_cuda(raw_r, ar, br, scale, out_dtype=streams.dtype)
    out = c.mhc_apply_pre_cuda(hp, streams)
    new = c.mhc_apply_post_cuda(streams, sub, hpo, hr)
    ds_pre, dhp = c.mhc_apply_pre_backward_cuda(dy, hp, streams)
    dsub, ds_post, dhpo, dhr = c.mhc_apply_post_backward_cuda(dnew, streams, sub, hpo, hr)
    draw_p = c.mhc_pre_affine_backward_cuda(dhp, raw_p, ap, bp, scale)
    draw_o = c.mhc_post_affine_backward_cuda(dhpo, raw_o, ao, bo, scale)
    draw_r = c.mhc_res_sinkhorn_backward_cuda(dhr, raw_r, ar, br, scale)
    return (
        hp,
        hpo,
        hr,
        out,
        new,
        ds_pre,
        dhp,
        dsub,
        ds_post,
        dhpo,
        dhr,
        draw_p,
        draw_o,
        draw_r,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_full_step_recompute_and_packed_row_bitwise(c, dtype):
    t, h = 10, 384
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(t, h, dtype, seed=17)
    gen = torch.Generator(device="cuda").manual_seed(18)
    dy = torch.randn(t, h, generator=gen, device="cuda").to(dtype)
    dnew = torch.randn(t, 4, h, generator=gen, device="cuda").to(dtype)
    args = (scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub, dy, dnew)
    base = _full_step(c, *args)
    recompute = _full_step(c, *args)
    for a, b in zip(base, recompute, strict=True):
        _same_bits(a, b)

    extra_args = _inputs(1, h, dtype, seed=19)
    # _inputs returns scale, three alphas, three biases, raw_p/o/r, streams, sub.
    gscale, _, _, _, _, _, _, eraw_p, eraw_o, eraw_r, estreams, esub = extra_args
    assert gscale == scale
    edy = torch.randn(1, h, generator=gen, device="cuda").to(dtype)
    ednew = torch.randn(1, 4, h, generator=gen, device="cuda").to(dtype)
    raw_p2 = torch.cat([raw_p[:4], eraw_p, raw_p[4:]])
    raw_o2 = torch.cat([raw_o[:4], eraw_o, raw_o[4:]])
    raw_r2 = torch.cat([raw_r[:4], eraw_r, raw_r[4:]])
    streams2 = torch.cat([streams[:4], estreams, streams[4:]])
    sub2 = torch.cat([sub[:4], esub, sub[4:]])
    dy2 = torch.cat([dy[:4], edy, dy[4:]])
    dnew2 = torch.cat([dnew[:4], ednew, dnew[4:]])
    mixed = _full_step(
        c,
        scale,
        ap,
        ao,
        ar,
        bp,
        bo,
        br,
        raw_p2,
        raw_o2,
        raw_r2,
        streams2,
        sub2,
        dy2,
        dnew2,
    )
    keep = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]
    for a, b in zip(base, mixed, strict=True):
        _same_bits(a, b[keep])


@pytest.mark.skipif(
    getattr(torch.version, "hip", None) is not None,
    reason="MAGI-2 row 11 CUDA profile test uses the NVIDIA backend",
)
def test_strict_profile_readback_from_cuda_execution(c):
    t, h, dtype = 4, 384, torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(t, h, dtype, seed=20)
    gen = torch.Generator(device="cuda").manual_seed(21)
    dy = torch.randn(t, h, generator=gen, device="cuda").to(dtype)
    dnew = torch.randn(t, 4, h, generator=gen, device="cuda").to(dtype)

    profile = MAGI2_CUDA_STRICT_PROFILE
    request = mhc_sinkhorn_request(profile, requested_dtype=dtype)
    topology = Magi2Topology(1, 1, 1)
    shape = Magi2ShapeRequest(
        hidden_size=384,
        num_streams=4,
        num_attention_heads=6,
        head_dim=64,
        moe_num_heads=12,
        moe_num_experts=16,
        moe_top_k=6,
        seq_len=t,
        batch_size=1,
        dtype="bfloat16",
    )

    with strict_backend_environment(profile):
        outputs = _full_step(
            c,
            scale,
            ap,
            ao,
            ar,
            bp,
            bo,
            br,
            raw_p,
            raw_o,
            raw_r,
            streams,
            sub,
            dy,
            dnew,
        )
        hp, hpo, hr, out, new = outputs[:5]
        assert all(x.dtype == dtype for x in (hp, hpo, hr, out, new))
        readback = mhc_sinkhorn_readback_from_execution(request, hr, actual_backend_id=c.BACKEND_ID)
        provider = TorchRuntimeReadbackProvider(
            topology=topology,
            operator_readbacks={MHC_SINKHORN_OPERATOR: readback},
        )
        report = verify_strict_readback(
            profile,
            provider=provider,
            requests=(request,),
            shape=shape,
            expected_topology=topology,
        )

    assert c.BACKEND_ID == readback.actual_backend_id
    assert readback.actual_dtype == "bfloat16"
    assert report.matched_shape_id == "magi2-preview-reduced-bf16"
    assert report.operators == (readback,)


def test_autograd_matches_manual_golden(c):
    t, h, dtype = 6, 384, torch.float32
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(t, h, dtype, seed=11)
    gen = torch.Generator(device="cuda").manual_seed(12)
    dy = torch.randn(t, h, generator=gen, device="cuda")
    dnew = torch.randn(t, 4, h, generator=gen, device="cuda")

    rp = raw_p.clone().requires_grad_(True)
    ro = raw_o.clone().requires_grad_(True)
    rr = raw_r.clone().requires_grad_(True)
    st = streams.clone().requires_grad_(True)
    sb = sub.clone().requires_grad_(True)
    hp = c.mhc_pre_affine(rp, ap, bp, scale, out_dtype=dtype)
    hpo = c.mhc_post_affine(ro, ao, bo, scale, out_dtype=dtype)
    hr = c.mhc_res_sinkhorn(rr, ar, br, scale, out_dtype=dtype)
    out = c.mhc_apply_pre(hp, st)
    new = c.mhc_apply_post(st, sb, hpo, hr)
    (out * dy).sum().add((new * dnew).sum()).backward()

    # Manual golden path for the same composed graph.
    hp_g = g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype)
    hpo_g = g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype)
    hr_g = g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype)
    ds_pre, dhp = g.mhc_apply_pre_backward(dy, hp_g, streams)
    dsub, ds_post, dhpo, dhr = g.mhc_apply_post_backward(dnew, streams, sub, hpo_g, hr_g)
    draw_p = g.mhc_pre_affine_backward(dhp, raw_p, ap, bp, scale)
    draw_o = g.mhc_post_affine_backward(dhpo, raw_o, ao, bo, scale)
    draw_r = g.mhc_res_sinkhorn_backward(dhr, raw_r, ar, br, scale)
    for got, want in [
        (st.grad, ds_pre + ds_post),
        (sb.grad, dsub),
        (rp.grad, draw_p),
        (ro.grad, draw_o),
        (rr.grad, draw_r),
    ]:
        assert torch.allclose(got, want, atol=1e-6, rtol=1e-5), (got - want).abs().max()


@pytest.mark.parametrize("t", [0, 1])
def test_empty_and_single(c, t):
    h, dtype = 8, torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(t, h, dtype, seed=13)
    hp = c.mhc_pre_affine_cuda(raw_p, ap, bp, scale, out_dtype=dtype)
    hpo = c.mhc_post_affine_cuda(raw_o, ao, bo, scale, out_dtype=dtype)
    hr = c.mhc_res_sinkhorn_cuda(raw_r, ar, br, scale, out_dtype=dtype)
    out = c.mhc_apply_pre_cuda(hp, streams)
    new = c.mhc_apply_post_cuda(streams, sub, hpo, hr)
    assert hp.shape == (t, 4) and hr.shape == (t, 4, 4)
    assert out.shape == (t, h) and new.shape == (t, 4, h)
    if t == 0:
        ds, dhp = c.mhc_apply_pre_backward_cuda(torch.empty(0, h, device="cuda"), hp, streams)
        assert ds.shape == (0, 4, h) and dhp.shape == (0, 4)


def test_rejects_bad_inputs(c):
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(3, 8, torch.bfloat16)
    with pytest.raises(ValueError):
        c.mhc_pre_affine_cuda(raw_p, ap, bp, scale, out_dtype=torch.float16)
    bad_streams = torch.empty(3, 4, 7, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):
        c.mhc_apply_pre_cuda(torch.empty(3, 4, dtype=torch.bfloat16, device="cuda"), bad_streams)
    with pytest.raises(ValueError):
        c.mhc_res_sinkhorn_cuda(raw_r, ar, br, scale, iters=21)
    with pytest.raises(ValueError):
        c.mhc_apply_post_cuda(
            streams,
            sub.float(),
            torch.empty(3, 4, dtype=torch.float32, device="cuda"),
            torch.empty(3, 4, 4, dtype=torch.float32, device="cuda"),
        )
