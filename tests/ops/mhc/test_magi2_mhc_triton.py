# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton MAGI-2 mHC (RFC #1114 row 11): correctness and determinism on GPU."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

from rl_engine.backends.shared.triton.model_specific.magi2 import magi2_mhc as t  # noqa: E402
from rl_engine.kernels.ops.pytorch.mhc import magi2_mhc as g  # noqa: E402
from rl_engine.models.magi2.mhc_sinkhorn_profile import (  # noqa: E402
    MHC_SINKHORN_OPERATOR,
    mhc_sinkhorn_readback_from_execution,
    mhc_sinkhorn_request,
)
from rl_engine.models.magi2.strict_backend_profile import (  # noqa: E402
    MAGI2_CUDA_STRICT_PROFILE,
    Magi2ShapeRequest,
    Magi2Topology,
    TorchRuntimeReadbackProvider,
    strict_backend_environment,
    verify_strict_readback,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.numel() == 0:
        return
    view = torch.int16 if a.element_size() == 2 else torch.int32
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _close(got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype) -> None:
    assert got.dtype == want.dtype and got.shape == want.shape, (
        got.dtype,
        want.dtype,
        got.shape,
        want.shape,
    )
    if dtype == torch.bfloat16:
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
    else:
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-5, atol=2e-5)


def _inputs(tokens, hidden, dtype, seed=0, alpha=0.7):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = g.matmul_scale(hidden)
    ap = torch.tensor([alpha], dtype=torch.float32, device="cuda")
    ao = torch.tensor([alpha * 1.1], dtype=torch.float32, device="cuda")
    ar = torch.tensor([alpha * 0.9], dtype=torch.float32, device="cuda")
    bp = torch.randn(4, generator=gen, device="cuda") * 0.1
    bo = torch.randn(4, generator=gen, device="cuda") * 0.1
    br = torch.randn(4, 4, generator=gen, device="cuda") * 0.1
    raw_p = torch.randn(tokens, 4, generator=gen, device="cuda") * 2.0
    raw_o = torch.randn(tokens, 4, generator=gen, device="cuda") * 2.0
    raw_r = torch.randn(tokens, 4, 4, generator=gen, device="cuda") * 2.0
    streams = torch.randn(tokens, 4, hidden, generator=gen, device="cuda").to(dtype)
    sub = torch.randn(tokens, hidden, generator=gen, device="cuda").to(dtype)
    return scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub


CASES = [(1, 3072), (5, 384), (17, 3072), (70, 8)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,hidden", CASES)
def test_forward_matches_golden(tokens, hidden, dtype):
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=tokens + hidden
    )
    hp = t.mhc_pre_affine_triton(raw_p, ap, bp, scale, out_dtype=dtype)
    hpo = t.mhc_post_affine_triton(raw_o, ao, bo, scale, out_dtype=dtype)
    hr = t.mhc_res_sinkhorn_triton(raw_r, ar, br, scale, out_dtype=dtype)
    out = t.mhc_apply_pre_triton(hp, streams)
    new = t.mhc_apply_post_triton(streams, sub, hpo, hr)

    _close(hp, g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype), dtype)
    _close(hpo, g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype), dtype)
    _close(hr, g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype), dtype)
    _close(
        out,
        g.mhc_apply_pre(g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype), streams),
        dtype,
    )
    _close(
        new,
        g.mhc_apply_post(
            streams,
            sub,
            g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype),
            g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype),
        ),
        dtype,
    )


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,hidden", [(5, 384), (17, 3072), (9, 8)])
def test_backward_matches_golden(tokens, hidden, dtype, grad_dtype):
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=2 * tokens + hidden
    )
    gen = torch.Generator(device="cuda").manual_seed(tokens + 99)
    h_pre = g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype)
    h_post = g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype)
    h_res = g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype)
    dy = torch.randn(tokens, hidden, generator=gen, device="cuda").to(grad_dtype)
    dnew = torch.randn(tokens, 4, hidden, generator=gen, device="cuda").to(grad_dtype)
    d_hpre = torch.randn(tokens, 4, generator=gen, device="cuda").to(grad_dtype)
    d_hpost = torch.randn(tokens, 4, generator=gen, device="cuda").to(grad_dtype)
    d_hres = torch.randn(tokens, 4, 4, generator=gen, device="cuda").to(grad_dtype)

    for got, want in zip(
        t.mhc_apply_pre_backward_triton(dy, h_pre, streams),
        g.mhc_apply_pre_backward(dy, h_pre, streams),
        strict=True,
    ):
        _close(got, want, torch.float32)
    for got, want in zip(
        t.mhc_apply_post_backward_triton(dnew, streams, sub, h_post, h_res),
        g.mhc_apply_post_backward(dnew, streams, sub, h_post, h_res),
        strict=True,
    ):
        _close(got, want, torch.float32)
    _close(
        t.mhc_pre_affine_backward_triton(d_hpre, raw_p, ap, bp, scale),
        g.mhc_pre_affine_backward(d_hpre, raw_p, ap, bp, scale),
        torch.float32,
    )
    _close(
        t.mhc_post_affine_backward_triton(d_hpost, raw_o, ao, bo, scale),
        g.mhc_post_affine_backward(d_hpost, raw_o, ao, bo, scale),
        torch.float32,
    )
    _close(
        t.mhc_res_sinkhorn_backward_triton(d_hres, raw_r, ar, br, scale),
        g.mhc_res_sinkhorn_backward(d_hres, raw_r, ar, br, scale),
        torch.float32,
    )


def test_extreme_and_tie_sinkhorn_matches_golden():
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
    for iters in (20, 1):
        _close(
            t.mhc_res_sinkhorn_triton(raw, alpha, bias, 1.0, iters=iters, out_dtype=torch.float32),
            g.mhc_res_sinkhorn(raw, alpha, bias, 1.0, iters=iters, out_dtype=torch.float32),
            torch.float32,
        )
        _close(
            t.mhc_res_sinkhorn_backward_triton(d, raw, alpha, bias, 1.0, iters=iters),
            g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, 1.0, iters=iters),
            torch.float32,
        )


def test_autograd_matches_manual_golden():
    tokens, hidden, dtype = 5, 384, torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=11
    )
    streams = streams.detach().clone().requires_grad_(True)
    sub = sub.detach().clone().requires_grad_(True)
    hp = t.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype)
    hpo = t.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype)
    hr = t.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype)
    out = t.mhc_apply_pre(hp, streams)
    new = t.mhc_apply_post(streams, sub, hpo, hr)
    gen = torch.Generator(device="cuda").manual_seed(12)
    dy = torch.randn(tokens, hidden, generator=gen, device="cuda").to(dtype)
    dnew = torch.randn(tokens, 4, hidden, generator=gen, device="cuda").to(dtype)
    (out * dy).sum().add((new * dnew).sum()).backward()

    d_streams_pre, d_hpre = g.mhc_apply_pre_backward(
        dy, g.mhc_pre_affine(raw_p, ap, bp, scale, out_dtype=dtype), streams
    )
    d_out, d_streams_post, d_hpost, d_hres = g.mhc_apply_post_backward(
        dnew,
        streams,
        sub,
        g.mhc_post_affine(raw_o, ao, bo, scale, out_dtype=dtype),
        g.mhc_res_sinkhorn(raw_r, ar, br, scale, out_dtype=dtype),
    )
    assert streams.grad is not None and sub.grad is not None
    _close(streams.grad, (d_streams_pre + d_streams_post).to(streams.grad.dtype), dtype)
    _close(sub.grad, d_out.to(sub.grad.dtype), dtype)


def test_zero_tokens():
    dtype = torch.bfloat16
    scale = g.matmul_scale(384)
    raw_p = torch.empty(0, 4, device="cuda")
    raw_r = torch.empty(0, 4, 4, device="cuda")
    alpha = torch.ones(1, device="cuda")
    bias = torch.zeros(4, device="cuda")
    bias_r = torch.zeros(4, 4, device="cuda")
    streams = torch.empty(0, 4, 384, dtype=dtype, device="cuda")
    sub = torch.empty(0, 384, dtype=dtype, device="cuda")
    assert t.mhc_pre_affine_triton(raw_p, alpha, bias, scale, out_dtype=dtype).shape == (0, 4)
    assert t.mhc_post_affine_triton(raw_p, alpha, bias, scale, out_dtype=dtype).shape == (0, 4)
    assert t.mhc_res_sinkhorn_triton(raw_r, alpha, bias_r, scale, out_dtype=dtype).shape == (
        0,
        4,
        4,
    )
    hp = torch.empty(0, 4, dtype=dtype, device="cuda")
    hpo = torch.empty(0, 4, dtype=dtype, device="cuda")
    hr = torch.empty(0, 4, 4, dtype=dtype, device="cuda")
    assert t.mhc_apply_pre_triton(hp, streams).shape == (0, 384)
    assert t.mhc_apply_post_triton(streams, sub, hpo, hr).shape == (0, 4, 384)
    d_streams, d_hpre = t.mhc_apply_pre_backward_triton(sub, hp, streams)
    assert d_streams.shape == (0, 4, 384) and d_hpre.shape == (0, 4)
    d_out, d_streams, d_hpost, d_hres = t.mhc_apply_post_backward_triton(
        torch.empty(0, 4, 384, dtype=dtype, device="cuda"), streams, sub, hpo, hr
    )
    assert d_out.shape == (0, 384) and d_streams.shape == (0, 4, 384)
    assert d_hpost.shape == (0, 4) and d_hres.shape == (0, 4, 4)
    assert t.mhc_pre_affine_backward_triton(hp, raw_p, alpha, bias, scale).shape == (0, 4)
    assert t.mhc_res_sinkhorn_backward_triton(hr, raw_r, alpha, bias_r, scale).shape == (0, 4, 4)


def _full_step(scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub, dy, dnew):
    hp = t.mhc_pre_affine_triton(raw_p, ap, bp, scale, out_dtype=streams.dtype)
    hpo = t.mhc_post_affine_triton(raw_o, ao, bo, scale, out_dtype=streams.dtype)
    hr = t.mhc_res_sinkhorn_triton(raw_r, ar, br, scale, out_dtype=streams.dtype)
    out = t.mhc_apply_pre_triton(hp, streams)
    new = t.mhc_apply_post_triton(streams, sub, hpo, hr)
    ds_pre, dhp = t.mhc_apply_pre_backward_triton(dy, hp, streams)
    dsub, ds_post, dhpo, dhr = t.mhc_apply_post_backward_triton(dnew, streams, sub, hpo, hr)
    draw_p = t.mhc_pre_affine_backward_triton(dhp, raw_p, ap, bp, scale)
    draw_o = t.mhc_post_affine_backward_triton(dhpo, raw_o, ao, bo, scale)
    draw_r = t.mhc_res_sinkhorn_backward_triton(dhr, raw_r, ar, br, scale)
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
def test_full_step_recompute_and_packed_row_bitwise(dtype):
    tokens, hidden = 10, 384
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=17
    )
    gen = torch.Generator(device="cuda").manual_seed(18)
    dy = torch.randn(tokens, hidden, generator=gen, device="cuda").to(dtype)
    dnew = torch.randn(tokens, 4, hidden, generator=gen, device="cuda").to(dtype)
    args = (scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub, dy, dnew)
    base = _full_step(*args)
    recompute = _full_step(*args)
    for a, b in zip(base, recompute, strict=True):
        _same_bits(a, b)

    extra_scale, _, _, _, _, _, _, eraw_p, eraw_o, eraw_r, estreams, esub = _inputs(
        1, hidden, dtype, seed=19
    )
    assert extra_scale == scale
    edy = torch.randn(1, hidden, generator=gen, device="cuda").to(dtype)
    ednew = torch.randn(1, 4, hidden, generator=gen, device="cuda").to(dtype)
    raw_p2 = torch.cat([raw_p[:4], eraw_p, raw_p[4:]])
    raw_o2 = torch.cat([raw_o[:4], eraw_o, raw_o[4:]])
    raw_r2 = torch.cat([raw_r[:4], eraw_r, raw_r[4:]])
    streams2 = torch.cat([streams[:4], estreams, streams[4:]])
    sub2 = torch.cat([sub[:4], esub, sub[4:]])
    dy2 = torch.cat([dy[:4], edy, dy[4:]])
    dnew2 = torch.cat([dnew[:4], ednew, dnew[4:]])
    mixed = _full_step(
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


def test_strict_profile_readback_from_triton_execution():
    tokens, hidden, dtype = 4, 384, torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=20
    )
    gen = torch.Generator(device="cuda").manual_seed(21)
    dy = torch.randn(tokens, hidden, generator=gen, device="cuda").to(dtype)
    dnew = torch.randn(tokens, 4, hidden, generator=gen, device="cuda").to(dtype)

    profile = MAGI2_CUDA_STRICT_PROFILE
    request = mhc_sinkhorn_request(profile, backend="triton", requested_dtype=dtype)
    topology = Magi2Topology(1, 1, 1)
    shape = Magi2ShapeRequest(
        hidden_size=384,
        num_streams=4,
        num_attention_heads=6,
        head_dim=64,
        moe_num_heads=12,
        moe_num_experts=16,
        moe_top_k=6,
        seq_len=tokens,
        batch_size=1,
        dtype="bfloat16",
    )
    backend_id = t.triton_backend_id("cuda")
    assert backend_id == "cuda.magi2.mhc_sinkhorn.triton"

    with strict_backend_environment(profile):
        outputs = _full_step(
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
        readback = mhc_sinkhorn_readback_from_execution(request, hr, actual_backend_id=backend_id)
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

    assert readback.actual_backend_id == backend_id
    assert readback.actual_dtype == "bfloat16"
    assert report.matched_shape_id == "magi2-preview-reduced-bf16"
    assert report.operators == (readback,)


def test_invalid_arguments_rejected():
    tokens, hidden, dtype = 2, 384, torch.bfloat16
    scale, ap, ao, ar, bp, bo, br, raw_p, raw_o, raw_r, streams, sub = _inputs(
        tokens, hidden, dtype, seed=23
    )
    with pytest.raises(ValueError):
        t.mhc_pre_affine_triton(raw_p, ap, bp, scale, out_dtype=torch.float16)
    with pytest.raises(ValueError):
        t.mhc_res_sinkhorn_triton(raw_r, ar, br, scale, iters=21)
    with pytest.raises(ValueError):
        t.mhc_apply_pre_triton(torch.zeros(tokens, 3, dtype=dtype, device="cuda"), streams)
    with pytest.raises(ValueError):
        t.mhc_apply_pre_triton(
            torch.zeros(tokens, 4, dtype=dtype, device="cuda"),
            torch.zeros(tokens, 4, 7, dtype=dtype, device="cuda"),
        )
