# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU golden tests for MAGI-2 Preview mHC transforms and Sinkhorn (RFC #1114 row 11)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.kernels.ops.pytorch.mhc import magi2_mhc as g

# WS1 numerical standard tiers (atol, rtol).
FP32_ELEMENTWISE = (1e-5, 1e-5)
FP32_REDUCTION = (1e-4, 1e-4)
BF16_FORWARD = (5e-2, 2e-2)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    view = torch.int16 if a.element_size() == 2 else torch.int32
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _assert_close(got: torch.Tensor, want: torch.Tensor, tol: tuple[float, float]) -> None:
    torch.testing.assert_close(
        got.detach().double(), want.detach().double(), atol=tol[0], rtol=tol[1]
    )


# --------------------------------------------------------------------------- independent refs
def _ref_logits(raw: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor, scale: float):
    return alpha.reshape(1).double() * float(scale) * raw.double() + bias.double()


def _ref_pre(raw, alpha, bias, scale):
    return torch.sigmoid(_ref_logits(raw, alpha, bias, scale))


def _ref_post(raw, alpha, bias, scale):
    return 2.0 * torch.sigmoid(_ref_logits(raw, alpha, bias, scale))


def _ref_sinkhorn(raw, alpha, bias, scale, *, iters=g.SK_ITERS, eps=g.SK_EPS):
    h = _ref_logits(raw, alpha, bias, scale)
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


def _ref_apply_pre(h_pre, streams):
    return torch.einsum("ti,tic->tc", h_pre.double(), streams.double())


def _ref_apply_post(streams, sublayer_out, h_post, h_res):
    return h_post.double()[:, :, None] * sublayer_out.double()[:, None, :] + torch.einsum(
        "tij,tjc->tic", h_res.double(), streams.double()
    )


# --------------------------------------------------------------------------- input builders
def _normalize_rms(x: torch.Tensor) -> torch.Tensor:
    rms = x.double().square().mean().sqrt()
    return x if rms == 0 else x / rms.float()


def _make_inputs(
    t: int,
    h: int,
    *,
    seed: int = 0,
    alphas: tuple[float, float, float] = (1.0, 1.0, 1.0),
    logit_rms: float = 1.0,
    stream_dtype: torch.dtype = torch.float32,
):
    scale = g.matmul_scale(h)
    gen = torch.Generator().manual_seed(seed)

    def raw(shape, alpha):
        x = torch.randn(t, *shape, generator=gen)
        return x * (logit_rms / (alpha * scale))

    alpha_pre = torch.tensor([alphas[0]], dtype=torch.float32)
    alpha_post = torch.tensor([alphas[1]], dtype=torch.float32)
    alpha_res = torch.tensor([alphas[2]], dtype=torch.float32)
    return {
        "scale": scale,
        "raw_pre": raw((4,), alphas[0]),
        "raw_post": raw((4,), alphas[1]),
        "raw_res": raw((4, 4), alphas[2]),
        "alpha_pre": alpha_pre,
        "alpha_post": alpha_post,
        "alpha_res": alpha_res,
        "bias_pre": torch.randn(4, generator=gen) * 0.1,
        "bias_post": torch.randn(4, generator=gen) * 0.1,
        "bias_res": torch.randn(4, 4, generator=gen) * 0.1,
        "streams": _normalize_rms(torch.randn(t, 4, h, generator=gen)).to(stream_dtype),
        "sub": _normalize_rms(torch.randn(t, h, generator=gen)).to(stream_dtype),
        "dy": _normalize_rms(torch.randn(t, h, generator=gen)).to(stream_dtype),
        "dnew": _normalize_rms(torch.randn(t, 4, h, generator=gen)).to(stream_dtype),
    }


def _golden_step(x, out_dtype: torch.dtype = torch.float32):
    hp = g.mhc_pre_affine(
        x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"], out_dtype=out_dtype
    )
    hpo = g.mhc_post_affine(
        x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"], out_dtype=out_dtype
    )
    hr = g.mhc_res_sinkhorn(
        x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"], out_dtype=out_dtype
    )
    attn_in = g.mhc_apply_pre(hp, x["streams"])
    new_streams = g.mhc_apply_post(x["streams"], x["sub"], hpo, hr)

    ds_pre, dhp = g.mhc_apply_pre_backward(x["dy"], hp, x["streams"])
    dsub, ds_post, dhpo, dhr = g.mhc_apply_post_backward(x["dnew"], x["streams"], x["sub"], hpo, hr)
    draw_pre = g.mhc_pre_affine_backward(
        dhp, x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"]
    )
    draw_post = g.mhc_post_affine_backward(
        dhpo, x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"]
    )
    draw_res = g.mhc_res_sinkhorn_backward(
        dhr, x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"]
    )
    return (
        hp,
        hpo,
        hr,
        attn_in,
        new_streams,
        ds_pre + ds_post,
        dsub,
        draw_pre,
        draw_post,
        draw_res,
    )


# --------------------------------------------------------------------------- forward
@pytest.mark.parametrize("t,h", [(1, 128), (5, 256), (17, 3072)])
def test_forward_matches_fp64_reference(t, h):
    x = _make_inputs(t, h, seed=t + h)
    hp32 = g.mhc_pre_affine(
        x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"], out_dtype=torch.float32
    )
    hpo32 = g.mhc_post_affine(
        x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"], out_dtype=torch.float32
    )
    hr32 = g.mhc_res_sinkhorn(
        x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"], out_dtype=torch.float32
    )
    _assert_close(
        hp32,
        _ref_pre(x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"]),
        FP32_ELEMENTWISE,
    )
    _assert_close(
        hpo32,
        _ref_post(x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"]),
        FP32_ELEMENTWISE,
    )
    _assert_close(
        hr32,
        _ref_sinkhorn(x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"]),
        FP32_REDUCTION,
    )
    _assert_close(
        g.mhc_apply_pre(hp32, x["streams"]),
        _ref_apply_pre(hp32, x["streams"]),
        FP32_REDUCTION,
    )
    new32 = g.mhc_apply_post(x["streams"], x["sub"], hpo32, hr32)
    _assert_close(new32, _ref_apply_post(x["streams"], x["sub"], hpo32, hr32), FP32_REDUCTION)

    hp16 = g.mhc_pre_affine(
        x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"], out_dtype=torch.bfloat16
    )
    hpo16 = g.mhc_post_affine(
        x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"], out_dtype=torch.bfloat16
    )
    hr16 = g.mhc_res_sinkhorn(
        x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"], out_dtype=torch.bfloat16
    )
    _same_bits(hp16, hp32.to(torch.bfloat16))
    _same_bits(hpo16, hpo32.to(torch.bfloat16))
    _same_bits(hr16, hr32.to(torch.bfloat16))

    streams16 = x["streams"].to(torch.bfloat16)
    sub16 = x["sub"].to(torch.bfloat16)
    out16 = g.mhc_apply_pre(hp16, streams16)
    new16 = g.mhc_apply_post(streams16, sub16, hpo16, hr16)
    assert out16.dtype == torch.bfloat16 and new16.dtype == torch.bfloat16
    _assert_close(out16, _ref_apply_pre(hp16, streams16), BF16_FORWARD)
    _assert_close(new16, _ref_apply_post(streams16, sub16, hpo16, hr16), BF16_FORWARD)


def test_realistic_alpha_init_and_raw_rms():
    t, h = 4, 3072
    scale = g.matmul_scale(h)
    assert math.isclose(scale, 1.0 / math.sqrt(4 * 3072), rel_tol=1e-12)
    gen = torch.Generator().manual_seed(7)
    raw_pre = torch.randn(t, 4, generator=gen)
    raw_post = torch.randn(t, 4, generator=gen)
    raw_res = torch.randn(t, 4, 4, generator=gen)
    alpha = torch.tensor([0.01])
    bias_pre = torch.randn(4, generator=gen) * 0.1
    bias_post = torch.randn(4, generator=gen) * 0.1
    bias_res = torch.randn(4, 4, generator=gen) * 0.1
    hp = g.mhc_pre_affine(raw_pre, alpha, bias_pre, scale, out_dtype=torch.float32)
    hpo = g.mhc_post_affine(raw_post, alpha, bias_post, scale, out_dtype=torch.float32)
    hr = g.mhc_res_sinkhorn(raw_res, alpha, bias_res, scale, out_dtype=torch.float32)
    _assert_close(hp, _ref_pre(raw_pre, alpha, bias_pre, scale), FP32_ELEMENTWISE)
    _assert_close(hpo, _ref_post(raw_post, alpha, bias_post, scale), FP32_ELEMENTWISE)
    _assert_close(hr, _ref_sinkhorn(raw_res, alpha, bias_res, scale), FP32_REDUCTION)


# --------------------------------------------------------------------------- backward pieces
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("t,h", [(3, 128), (7, 3072)])
def test_apply_pre_backward_matches_fp64(t, h, dtype):
    x = _make_inputs(t, h, seed=t + 2 * h, stream_dtype=dtype)
    hp = g.mhc_pre_affine(x["raw_pre"], x["alpha_pre"], x["bias_pre"], x["scale"], out_dtype=dtype)
    d_streams, d_hpre = g.mhc_apply_pre_backward(x["dy"], hp, x["streams"])
    p = hp.double().requires_grad_(True)
    st = x["streams"].double().requires_grad_(True)
    out = torch.einsum("ti,tic->tc", p, st)
    (out * x["dy"].double()).sum().backward()
    assert d_streams.dtype == torch.float32 and d_hpre.dtype == torch.float32
    _assert_close(d_streams, st.grad, FP32_REDUCTION)
    _assert_close(d_hpre, p.grad, FP32_REDUCTION)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("t,h", [(3, 128), (7, 3072)])
def test_apply_post_backward_matches_fp64(t, h, dtype):
    x = _make_inputs(t, h, seed=t + 3 * h, stream_dtype=dtype)
    hpo = g.mhc_post_affine(
        x["raw_post"], x["alpha_post"], x["bias_post"], x["scale"], out_dtype=dtype
    )
    hr = g.mhc_res_sinkhorn(
        x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"], out_dtype=dtype
    )
    d_out, d_streams, d_hpost, d_hres = g.mhc_apply_post_backward(
        x["dnew"], x["streams"], x["sub"], hpo, hr
    )
    st = x["streams"].double().requires_grad_(True)
    sub = x["sub"].double().requires_grad_(True)
    hp = hpo.double().requires_grad_(True)
    hres = hr.double().requires_grad_(True)
    new = hp[:, :, None] * sub[:, None, :] + torch.einsum("tij,tjc->tic", hres, st)
    (new * x["dnew"].double()).sum().backward()
    _assert_close(d_out, sub.grad, FP32_REDUCTION)
    _assert_close(d_streams, st.grad, FP32_REDUCTION)
    _assert_close(d_hpost, hp.grad, FP32_REDUCTION)
    _assert_close(d_hres, hres.grad, FP32_REDUCTION)


@pytest.mark.parametrize("kind", ["pre", "post", "res"])
def test_transform_backward_matches_fp64(kind):
    t, h = 5, 256
    if kind == "res":
        x = _make_inputs(t, h, seed=11, logit_rms=2.0)
        raw, alpha, bias = x["raw_res"], x["alpha_res"], x["bias_res"]
        shape = (t, 4, 4)
    elif kind == "pre":
        x = _make_inputs(t, h, seed=11)
        raw, alpha, bias = x["raw_pre"], x["alpha_pre"], x["bias_pre"]
        shape = (t, 4)
    else:
        x = _make_inputs(t, h, seed=11)
        raw, alpha, bias = x["raw_post"], x["alpha_post"], x["bias_post"]
        shape = (t, 4)
    scale = x["scale"]

    def ref_grad(dh: torch.Tensor) -> torch.Tensor:
        r = raw.double().requires_grad_(True)
        if kind == "pre":
            out = _ref_pre(r, alpha, bias, scale)
        elif kind == "post":
            out = _ref_post(r, alpha, bias, scale)
        else:
            out = _ref_sinkhorn(r, alpha, bias, scale)
        (out * dh.double()).sum().backward()
        return r.grad

    dh = _normalize_rms(torch.randn(*shape, generator=torch.Generator().manual_seed(13)))
    rms = ref_grad(dh).square().mean().sqrt()
    dh = dh / rms.float()
    want = ref_grad(dh)
    if kind == "pre":
        got = g.mhc_pre_affine_backward(dh, raw, alpha, bias, scale)
    elif kind == "post":
        got = g.mhc_post_affine_backward(dh, raw, alpha, bias, scale)
    else:
        got = g.mhc_res_sinkhorn_backward(dh, raw, alpha, bias, scale)
    assert got.dtype == torch.float32 and got.shape == shape
    assert got.double().square().mean().sqrt().item() == pytest.approx(1.0, rel=0.2)
    _assert_close(got, want, FP32_REDUCTION)


def test_sinkhorn_backward_extreme_logits_matches_fp64():
    gen = torch.Generator().manual_seed(6)
    raw = torch.randn(3, 4, 4, generator=gen) * 10.0
    d = torch.randn(3, 4, 4, generator=gen)
    alpha = torch.ones(1)
    bias = torch.zeros(4, 4)
    got = g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, 1.0)
    r = raw.double().requires_grad_(True)
    out = _ref_sinkhorn(r, alpha, bias, 1.0)
    (out * d.double()).sum().backward()
    _assert_close(got, r.grad, FP32_REDUCTION)


def test_sinkhorn_backward_ties_match_fp64():
    raw = torch.tensor(
        [
            [
                [4.0, 4.0, 1.0, 2.0],
                [3.0, 3.0, 3.0, 0.0],
                [1.0, 2.0, 3.0, 4.0],
                [0.0, 0.0, -1.0, -2.0],
            ],
            [
                [5.0, 1.0, 5.0, 1.0],
                [2.0, 2.0, 2.0, 2.0],
                [5.0, 5.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
        ],
        dtype=torch.float32,
    )
    d = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(3))
    alpha = torch.ones(1)
    bias = torch.zeros(4, 4)
    got = g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, 1.0)
    r = raw.double().requires_grad_(True)
    out = _ref_sinkhorn(r, alpha, bias, 1.0)
    (out * d.double()).sum().backward()
    _assert_close(got, r.grad, FP32_REDUCTION)


def test_sinkhorn_uses_all_20_iterations():
    t, h = 4, 256
    x = _make_inputs(t, h, seed=48, logit_rms=10.0)
    raw, alpha, bias, scale = x["raw_res"], x["alpha_res"], x["bias_res"], x["scale"]
    h20 = g.mhc_res_sinkhorn(raw, alpha, bias, scale, iters=20, out_dtype=torch.float32)
    h19 = g.mhc_res_sinkhorn(raw, alpha, bias, scale, iters=19, out_dtype=torch.float32)
    assert (h20 - h19).abs().max() > 1e-4
    d = torch.randn(t, 4, 4, generator=torch.Generator().manual_seed(19))
    g20 = g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, scale, iters=20)
    g19 = g.mhc_res_sinkhorn_backward(d, raw, alpha, bias, scale, iters=19)
    assert (g20 - g19).abs().max() > 1e-6


def test_full_mhc_step_matches_fp64():
    t, h = 5, 256
    x = _make_inputs(t, h, seed=23, alphas=(0.7, 1.3, 0.9), logit_rms=1.5)
    got = _golden_step(x, out_dtype=torch.float32)
    hp, hpo, hr, attn_in, new_streams, d_streams, d_sub, draw_pre, draw_post, draw_res = got

    raw_pre = x["raw_pre"].double().requires_grad_(True)
    raw_post = x["raw_post"].double().requires_grad_(True)
    raw_res = x["raw_res"].double().requires_grad_(True)
    streams = x["streams"].double().requires_grad_(True)
    sub = x["sub"].double().requires_grad_(True)

    hpre_r = _ref_pre(raw_pre, x["alpha_pre"], x["bias_pre"], x["scale"])
    hpost_r = _ref_post(raw_post, x["alpha_post"], x["bias_post"], x["scale"])
    hres_r = _ref_sinkhorn(raw_res, x["alpha_res"], x["bias_res"], x["scale"])
    attn_r = _ref_apply_pre(hpre_r, streams)
    new_r = _ref_apply_post(streams, sub, hpost_r, hres_r)
    loss = (attn_r * x["dy"].double()).sum() + (new_r * x["dnew"].double()).sum()
    loss.backward()

    _assert_close(hp, hpre_r, FP32_ELEMENTWISE)
    _assert_close(hpo, hpost_r, FP32_ELEMENTWISE)
    _assert_close(hr, hres_r, FP32_REDUCTION)
    _assert_close(attn_in, attn_r, FP32_REDUCTION)
    _assert_close(new_streams, new_r, FP32_REDUCTION)
    _assert_close(d_streams, streams.grad, FP32_REDUCTION)
    _assert_close(d_sub, sub.grad, FP32_REDUCTION)
    _assert_close(draw_pre, raw_pre.grad, FP32_REDUCTION)
    _assert_close(draw_post, raw_post.grad, FP32_REDUCTION)
    _assert_close(draw_res, raw_res.grad, FP32_REDUCTION)


# --------------------------------------------------------------------------- invariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_recompute_and_packed_row_invariance(dtype):
    t, h = 70, 256
    full_x = _make_inputs(t, h, seed=29, stream_dtype=dtype)
    full = _golden_step(full_x, out_dtype=dtype)
    again = _golden_step(full_x, out_dtype=dtype)
    for a, b in zip(full, again):
        _same_bits(a, b)

    per_row = {"raw_pre", "raw_post", "raw_res", "streams", "sub", "dy", "dnew"}
    for lo, hi in ((0, 1), (13, 14), (20, 53)):
        part_x = {
            key: (val[lo:hi].contiguous() if key in per_row else val) for key, val in full_x.items()
        }
        part = _golden_step(part_x, out_dtype=dtype)
        for a, b in zip(full, part):
            _same_bits(a[lo:hi].contiguous(), b)

    extra = _make_inputs(5, h, seed=31, stream_dtype=dtype)
    mixed_x = {
        key: (torch.cat([full_x[key], extra[key]], dim=0) if key in per_row else full_x[key])
        for key in full_x
    }
    mixed = _golden_step(mixed_x, out_dtype=dtype)
    for a, b in zip(full, mixed):
        _same_bits(a, b[:t].contiguous())


# --------------------------------------------------------------------------- edge cases
def test_extreme_logits_are_finite():
    raw = torch.tensor(
        [
            [
                [1000.0, -1000.0, 500.0, 0.0],
                [-500.0, 0.0, 1000.0, -1000.0],
                [0.0, 1.0, -1.0, 0.0],
                [10.0, 10.0, 10.0, 10.0],
            ],
            [
                [-1e4, 1e4, 0.0, 3.0],
                [2.0, -2.0, 4.0, -4.0],
                [0.0, 0.0, 0.0, 0.0],
                [7.0, -3.0, 1.0, 2.0],
            ],
        ],
        dtype=torch.float32,
    )
    alpha = torch.ones(1)
    bias = torch.zeros(4, 4)
    hr = g.mhc_res_sinkhorn(raw, alpha, bias, 1.0, out_dtype=torch.float32)
    assert torch.isfinite(hr).all()
    assert ((hr >= 0) & (hr <= 1)).all()

    raw_bwd = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(0)) * 10.0
    hr_bwd = g.mhc_res_sinkhorn(raw_bwd, alpha, bias, 1.0, out_dtype=torch.float32)
    grad = g.mhc_res_sinkhorn_backward(torch.ones_like(hr_bwd), raw_bwd, alpha, bias, 1.0)
    assert torch.isfinite(grad).all()


def test_zero_tokens():
    t, h = 0, 128
    raw_pre = torch.zeros(t, 4)
    raw_post = torch.zeros(t, 4)
    raw_res = torch.zeros(t, 4, 4)
    alpha = torch.ones(1)
    bias_pre = torch.zeros(4)
    bias_res = torch.zeros(4, 4)
    scale = g.matmul_scale(h)
    hp = g.mhc_pre_affine(raw_pre, alpha, bias_pre, scale, out_dtype=torch.float32)
    hpo = g.mhc_post_affine(raw_post, alpha, bias_pre, scale, out_dtype=torch.float32)
    hr = g.mhc_res_sinkhorn(raw_res, alpha, bias_res, scale, out_dtype=torch.float32)
    streams = torch.zeros(t, 4, h)
    sub = torch.zeros(t, h)
    dnew = torch.zeros(t, 4, h)
    assert g.mhc_apply_pre(hp, streams).shape == (t, h)
    assert g.mhc_apply_post(streams, sub, hpo, hr).shape == (t, 4, h)
    d_streams, d_hpre = g.mhc_apply_pre_backward(torch.zeros(t, h), hp, streams)
    assert d_streams.shape == (t, 4, h) and d_hpre.shape == (t, 4)
    out = g.mhc_apply_post_backward(dnew, streams, sub, hpo, hr)
    assert [x.shape for x in out] == [(t, h), (t, 4, h), (t, 4), (t, 4, 4)]
    assert g.mhc_pre_affine_backward(torch.zeros(t, 4), raw_pre, alpha, bias_pre, scale).shape == (
        t,
        4,
    )
    assert g.mhc_res_sinkhorn_backward(
        torch.zeros(t, 4, 4), raw_res, alpha, bias_res, scale
    ).shape == (t, 4, 4)


def test_rejects_bad_shapes_and_dtypes():
    raw = torch.zeros(2, 4, dtype=torch.float32)
    alpha = torch.ones(1)
    bias = torch.zeros(4)
    with pytest.raises(ValueError, match="float32"):
        g.mhc_pre_affine(raw.double(), alpha, bias, 0.1)
    with pytest.raises(ValueError, match="bias"):
        g.mhc_pre_affine(raw, alpha, torch.zeros(5), 0.1)
    with pytest.raises(ValueError, match="streams"):
        g.mhc_apply_pre(
            torch.zeros(2, 4, dtype=torch.bfloat16),
            torch.zeros(2, 3, 8, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="multiple of 8"):
        g.mhc_apply_pre(
            torch.zeros(2, 4, dtype=torch.bfloat16),
            torch.zeros(2, 4, 12, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="iters"):
        g.mhc_res_sinkhorn(raw.new_zeros(2, 4, 4), alpha, torch.zeros(4, 4), 0.1, iters=0)
    with pytest.raises(ValueError, match="eps"):
        g.mhc_res_sinkhorn(raw.new_zeros(2, 4, 4), alpha, torch.zeros(4, 4), 0.1, eps=0.0)
