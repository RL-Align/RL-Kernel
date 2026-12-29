# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 482B mHC (RFC #1654 row 11).

Covers:
- Validation & fail-closed checks (formula mismatch, Preview affine args rejected in 482B mode,
  modality_ids required for M=3, shared bias shape, out-of-range modality IDs, unsupported M).
- FP64 oracle parity for forward and input backward (WS1 reduction tier):
  - Weightless FP32 RMSNorm + plain FP32 projection (M=1 shared and M=3 per-modality, unsorted)
    + ONE shared bias
  - Row softmax + 1e-12 + 20 Sinkhorn steps (columns then rows)
  - Three weight sets rounded to BF16 (h_pre, h_post, h_res)
  - Pre-mix and write-back in FP32, each rounded once to BF16
- RFC §3 pre-rounding FP32 checks (out_dtype=torch.float32) for pre-mix and write-back.
- RFC §3 changed-elements count (>= 10,000 elements vs FP64 oracle rounding at the same points,
  share <= 1%).
- Strict token invariance (T=1 vs T=17 vs T=129 vs permuted order, byte-for-byte on raw bits)
  for both forward and input backward.
- Global determinism flag independence (torch.use_deterministic_algorithms False vs True).
- Negative control A08: running the Preview formula on 482B weights/logits is detected both
  in WS1 tolerance and raw bytes.
- Strict profile readback integration with ``cuda.magi2.mhc_sinkhorn.triton``.
"""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import magi2_mhc as tr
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

# WS1 numerical standard tiers (atol, rtol).
FP32_REDUCTION = (1e-4, 1e-4)
BF16_REDUCTION = (5e-2, 2e-2)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.numel() == 0:
        return
    view = torch.int16 if a.element_size() == 2 else torch.int32
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _assert_close(got: torch.Tensor, want: torch.Tensor, tol: tuple[float, float]) -> None:
    torch.testing.assert_close(
        got.detach().double(), want.detach().double(), atol=tol[0], rtol=tol[1]
    )


def _normalize_rms(x: torch.Tensor) -> torch.Tensor:
    rms = x.double().square().mean().sqrt()
    return x if rms == 0 else (x.double() / rms).float()


def _make_v2_inputs(
    t: int,
    h: int,
    *,
    num_modalities: int = 1,
    seed: int = 0,
    stream_dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    unsorted: bool = True,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    k = g.HC * h
    streams = _normalize_rms(torch.randn(t, g.HC, h, generator=gen, device=device)).to(
        stream_dtype
    )
    sub = _normalize_rms(torch.randn(t, h, generator=gen, device=device)).to(stream_dtype)
    # Weight scaled by 1/sqrt(K) so projection logits have RMS ~ 1.
    proj_weight = (
        torch.randn(num_modalities * g.V2_NUM_LOGITS, k, generator=gen, device=device)
        / math.sqrt(k)
    ).to(torch.float32)
    bias = (torch.randn(g.V2_NUM_LOGITS, generator=gen, device=device) * 0.25).to(torch.float32)
    if num_modalities == 1:
        modality_ids = None
    else:
        if unsorted:
            modality_ids = torch.randint(0, num_modalities, (t,), generator=gen, device=device)
        else:
            counts = [t // num_modalities] * num_modalities
            counts[0] += t - sum(counts)
            modality_ids = torch.cat(
                [torch.full((c,), m, dtype=torch.int64, device=device) for m, c in enumerate(counts)]
            )
    return streams, sub, proj_weight, bias, modality_ids


# --------------------------------------------------------------------------- FP64 reference
def _fp64_v2_logits(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    modality_ids: torch.Tensor | None,
    *,
    norm_eps: float = g.V2_NORM_EPS,
) -> torch.Tensor:
    t, _, h = streams.shape
    k = g.HC * h
    x = streams.reshape(t, k).double()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm_eps)
    normed = x * rstd
    m = proj_weight.shape[0] // g.V2_NUM_LOGITS
    w3 = proj_weight.view(m, g.V2_NUM_LOGITS, k).double()
    out = torch.empty((t, g.V2_NUM_LOGITS), dtype=torch.float64, device=streams.device)
    if m == 1:
        out = normed @ w3[0].T
    else:
        assert modality_ids is not None
        for mod in range(m):
            mask = modality_ids == mod
            if mask.any():
                out[mask] = normed[mask] @ w3[mod].T
    return out + bias.double()[None, :]


def _fp64_v2_split_weights(
    logits: torch.Tensor,
    *,
    iters: int = g.SK_ITERS,
    eps: float = g.SK_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = logits.shape[0]
    raw_pre = logits[:, 0:4]
    raw_post = logits[:, 4:8]
    raw_res = logits[:, 8:24].view(t, 4, 4)
    h_pre = torch.sigmoid(raw_pre)
    h_post = 2.0 * torch.sigmoid(raw_post)
    m = torch.softmax(raw_res, dim=-1) + eps
    for _ in range(iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return h_pre, h_post, m


def _fp64_v2_forward_rounded(
    streams: torch.Tensor,
    sub: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    modality_ids: torch.Tensor | None,
):
    """FP64 math taking the same BF16 inputs and rounding at the exact contract points."""
    logits = _fp64_v2_logits(streams, proj_weight, bias, modality_ids)
    hp64, hpo64, hr64 = _fp64_v2_split_weights(logits)
    hp = hp64.to(torch.bfloat16)
    hpo = hpo64.to(torch.bfloat16)
    hr = hr64.to(torch.bfloat16)
    branch_in_f64 = torch.einsum("ti,tic->tc", hp.double(), streams.double())
    branch_in = branch_in_f64.to(torch.bfloat16)
    new_f64 = hpo.double()[:, :, None] * sub.double()[:, None, :] + torch.einsum(
        "tij,tjc->tic", hr.double(), streams.double()
    )
    new_streams = new_f64.to(torch.bfloat16)
    return logits, hp, hpo, hr, branch_in_f64, branch_in, new_f64, new_streams


# --------------------------------------------------------------------------- validation
def test_validation_fail_closed():
    streams, _, w, b, _ = _make_v2_inputs(4, 128, num_modalities=1, seed=1)
    raw = torch.randn(4, 4, 4)

    with pytest.raises(ValueError, match="formula must be one of"):
        g.mhc_res_sinkhorn(raw, formula="unknown")
    with pytest.raises(ValueError, match="does not accept alpha"):
        g.mhc_res_sinkhorn(
            raw, torch.tensor([1.0]), torch.zeros(4, 4), 0.1, formula="482b"
        )
    with pytest.raises(ValueError, match="requires alpha"):
        g.mhc_res_sinkhorn(raw, formula="preview")

    # Wrong modality count (2 instead of 1 or 3).
    bad_w = torch.randn(2 * g.V2_NUM_LOGITS, 4 * 128)
    with pytest.raises(ValueError, match="num_modalities"):
        g.mhc_v2_rmsnorm_proj(streams, bad_w, b)

    # Missing modality_ids for M=3.
    _, _, w3, b3, _ = _make_v2_inputs(4, 128, num_modalities=3, seed=2)
    with pytest.raises(ValueError, match="modality_ids is required"):
        g.mhc_v2_rmsnorm_proj(streams, w3, b3, None)

    # Out-of-range modality_ids.
    with pytest.raises(ValueError, match="modality_ids values"):
        g.mhc_v2_rmsnorm_proj(streams, w3, b3, torch.tensor([0, 1, 2, 3]))

    # Wrong bias shape (must be shared [24], not per-modality [3, 24]).
    with pytest.raises(ValueError, match="shared shape"):
        g.mhc_v2_rmsnorm_proj(streams, w3, torch.zeros(3, 24), torch.tensor([0, 1, 2, 0]))

    # Negative/zero shape accepted cleanly.
    s0, sub0, w0, b0, ids0 = _make_v2_inputs(0, 128, num_modalities=3, seed=3)
    bi, hpo, hr = g.mhc_v2_pre(s0, w0, b0, ids0)
    assert bi.shape == (0, 128) and hpo.shape == (0, 4) and hr.shape == (0, 4, 4)
    assert g.mhc_v2_post(s0, sub0, hpo, hr).shape == (0, 4, 128)
    assert g.mhc_res_sinkhorn(raw[:0], formula="482b").shape == (0, 4, 4)
    assert g.mhc_res_sinkhorn_backward(raw[:0], raw[:0], formula="482b").shape == (0, 4, 4)


# --------------------------------------------------------------------------- CPU golden vs FP64
@pytest.mark.parametrize("num_modalities", [1, 3])
@pytest.mark.parametrize("t,h", [(1, 128), (7, 256), (19, 1024)])
def test_golden_forward_and_pre_rounding_vs_fp64(t, h, num_modalities):
    streams, sub, w, b, ids = _make_v2_inputs(
        t, h, num_modalities=num_modalities, seed=t + h + num_modalities
    )
    logits = g.mhc_v2_rmsnorm_proj(streams, w, b, ids)
    hp, hpo, hr = g.mhc_v2_split_weights(logits, out_dtype=torch.bfloat16)
    bi_f32 = g.mhc_apply_pre(hp, streams, out_dtype=torch.float32)
    bi_bf16 = g.mhc_apply_pre(hp, streams)
    new_f32 = g.mhc_v2_post(streams, sub, hpo, hr, out_dtype=torch.float32)
    new_bf16 = g.mhc_v2_post(streams, sub, hpo, hr)

    ref_l, ref_hp, ref_hpo, ref_hr, ref_bi64, ref_bi16, ref_new64, ref_new16 = (
        _fp64_v2_forward_rounded(streams, sub, w, b, ids)
    )
    # Pre-rounding FP32 check of split weights and mix stages (with identical BF16 weights).
    hp_f32_tr = g.mhc_v2_split_weights(logits, out_dtype=torch.float32)
    ref_hp64, ref_hpo64, ref_hr64 = _fp64_v2_split_weights(ref_l)
    _assert_close(hp_f32_tr[0], ref_hp64, FP32_REDUCTION)
    _assert_close(hp_f32_tr[1], ref_hpo64, FP32_REDUCTION)
    _assert_close(hp_f32_tr[2], ref_hr64, FP32_REDUCTION)
    _assert_close(logits, ref_l, FP32_REDUCTION)
    _assert_close(hp, ref_hp, BF16_REDUCTION)
    _assert_close(hpo, ref_hpo, BF16_REDUCTION)
    _assert_close(hr, ref_hr, BF16_REDUCTION)
    # RFC §3 pre-rounding FP32 check of pre-mix and write-back (same BF16 inputs).
    bi_f32_same = g.mhc_apply_pre(ref_hp, streams, out_dtype=torch.float32)
    new_f32_same = g.mhc_v2_post(streams, sub, ref_hpo, ref_hr, out_dtype=torch.float32)
    _assert_close(bi_f32_same, ref_bi64, FP32_REDUCTION)
    _assert_close(new_f32_same, ref_new64, FP32_REDUCTION)
    _assert_close(bi_bf16, ref_bi16, BF16_REDUCTION)
    _assert_close(new_bf16, ref_new16, BF16_REDUCTION)
    _same_bits(bi_bf16, bi_f32.to(torch.bfloat16))
    _same_bits(new_bf16, new_f32.to(torch.bfloat16))


@pytest.mark.parametrize("num_modalities", [1, 3])
def test_golden_input_backward_vs_fp64_autograd(num_modalities):
    t, h = 9, 256
    streams, sub, w, b, ids = _make_v2_inputs(
        t, h, num_modalities=num_modalities, seed=101 + num_modalities, stream_dtype=torch.float32
    )
    gen = torch.Generator().manual_seed(202)
    d_logits = _normalize_rms(torch.randn(t, g.V2_NUM_LOGITS, generator=gen))
    d_pre = _normalize_rms(torch.randn(t, 4, generator=gen))
    d_post = _normalize_rms(torch.randn(t, 4, generator=gen))
    d_res = _normalize_rms(torch.randn(t, 4, 4, generator=gen))

    # End-to-end FP64 autograd on streams for RMSNorm + proj + split_weights.
    s64 = streams.double().requires_grad_(True)
    l64 = _fp64_v2_logits(s64, w, b, ids)
    hp64, hpo64, hr64 = _fp64_v2_split_weights(l64)
    loss = (
        (hp64 * d_pre.double()).sum()
        + (hpo64 * d_post.double()).sum()
        + (hr64 * d_res.double()).sum()
    )
    (ds_ref,) = torch.autograd.grad(loss, s64, retain_graph=True)
    (dl_ref,) = torch.autograd.grad(loss, l64)

    logits, rstd, y_nb = g.mhc_v2_rmsnorm_proj_with_stats(streams, w, b, ids)
    dl_got = g.mhc_v2_split_weights_backward(d_pre, d_post, d_res, logits)
    ds_got = g.mhc_v2_rmsnorm_proj_backward(
        dl_got, streams, w, ids, bias=b, rstd=rstd, y_nobias=y_nb
    )
    _assert_close(dl_got, dl_ref, FP32_REDUCTION)
    _assert_close(ds_got, ds_ref, FP32_REDUCTION)

    # Also verify standalone backward without cached stats.
    ds_nostats = g.mhc_v2_rmsnorm_proj_backward(d_logits, streams, w, ids)
    (ds_proj_ref,) = torch.autograd.grad(
        (_fp64_v2_logits(s64, w, b, ids) * d_logits.double()).sum(), s64
    )
    _assert_close(ds_nostats, ds_proj_ref, FP32_REDUCTION)


# --------------------------------------------------------------------------- Negative control A08
def test_negative_control_a08_preview_formula_detected():
    """RFC #1654 A08: Preview mHC formula on 482B weights/logits must be detected."""
    t, h = 16, 256
    streams, _, w, b, _ = _make_v2_inputs(t, h, num_modalities=1, seed=408)
    logits = g.mhc_v2_rmsnorm_proj(streams, w, b)
    raw_res = logits[:, 8:24].view(t, 4, 4)

    hr_482b = g.mhc_res_sinkhorn(raw_res, out_dtype=torch.float32, formula="482b")
    # 1) Full Preview formula applies matmul_scale(h) = 1 / sqrt(4 * H) before Sinkhorn.
    hr_preview_scaled = g.mhc_res_sinkhorn(
        raw_res,
        torch.tensor([1.0], dtype=torch.float32),
        torch.zeros(4, 4, dtype=torch.float32),
        g.matmul_scale(h),
        out_dtype=torch.float32,
        formula="preview",
    )
    max_diff_scaled = (hr_482b - hr_preview_scaled).abs().max().item()
    assert max_diff_scaled > 5e-2, f"A08 failed: scaled Preview vs 482B max_diff={max_diff_scaled}"
    with pytest.raises(AssertionError):
        _same_bits(hr_482b, hr_preview_scaled)

    # 2) Even with scale=1, row softmax + 1e-12 differs from global max exp(h - amax) when
    #    inter-row spread causes exp(h - amax) to underflow to 0.0 in FP32 (diff < -104).
    spread = torch.tensor(
        [
            [
                [40.0, 39.0, 41.0, 38.0],
                [0.0, 1.0, -1.0, 2.0],
                [5.0, 4.0, 6.0, 3.0],
                [-80.0, -79.0, -77.0, -78.0],
            ]
        ],
        dtype=torch.float32,
    )
    s_482b = g.mhc_res_sinkhorn(spread, out_dtype=torch.float32, formula="482b")
    s_prev = g.mhc_res_sinkhorn(
        spread,
        torch.tensor([1.0], dtype=torch.float32),
        torch.zeros(4, 4, dtype=torch.float32),
        1.0,
        out_dtype=torch.float32,
        formula="preview",
    )
    assert (s_482b - s_prev).abs().max().item() > 1e-2


def test_golden_token_invariance():
    t, h = 17, 256
    streams, sub, w, b, ids = _make_v2_inputs(t, h, num_modalities=3, seed=77, unsorted=True)
    logits_all = g.mhc_v2_rmsnorm_proj(streams, w, b, ids)
    perm = torch.randperm(t, generator=torch.Generator().manual_seed(99))
    logits_perm = g.mhc_v2_rmsnorm_proj(streams[perm], w, b, ids[perm])
    _same_bits(logits_all[perm], logits_perm)
    for idx in (0, 5, 16):
        logits_one = g.mhc_v2_rmsnorm_proj(streams[idx : idx + 1], w, b, ids[idx : idx + 1])
        _same_bits(logits_all[idx : idx + 1], logits_one)


# --------------------------------------------------------------------------- GPU Triton tests
@pytest.mark.skipif(not torch.cuda.is_available() or not tr.HAS_TRITON, reason="CUDA + Triton required")
class TestMagi2Mhc482bTriton:
    @pytest.mark.parametrize("num_modalities", [1, 3])
    @pytest.mark.parametrize("t,h", [(1, 6144), (17, 6144), (64, 6144), (129, 256)])
    def test_triton_forward_vs_fp64_and_pre_rounding(self, t, h, num_modalities):
        streams, sub, w, b, ids = _make_v2_inputs(
            t, h, num_modalities=num_modalities, seed=1000 + t + h + num_modalities, device="cuda"
        )
        logits_tr = tr.mhc_v2_rmsnorm_proj_triton(streams, w, b, ids)
        hp_f32_tr, hpo_f32_tr, hr_f32_tr = tr.mhc_v2_split_weights_triton(
            logits_tr, out_dtype=torch.float32
        )
        hp_tr, hpo_tr, hr_tr = tr.mhc_v2_split_weights_triton(
            logits_tr, out_dtype=torch.bfloat16
        )
        bi_bf16_tr = tr.mhc_apply_pre_triton(hp_tr, streams)
        new_bf16_tr = tr.mhc_v2_post_triton(streams, sub, hpo_tr, hr_tr)

        ref_l, ref_hp, ref_hpo, ref_hr, ref_bi64, ref_bi16, ref_new64, ref_new16 = (
            _fp64_v2_forward_rounded(streams, sub, w, b, ids)
        )
        ref_hp64, ref_hpo64, ref_hr64 = _fp64_v2_split_weights(ref_l)
        _assert_close(logits_tr, ref_l, FP32_REDUCTION)
        # RFC §3 pre-rounding FP32 check of the 3 weight sets.
        _assert_close(hp_f32_tr, ref_hp64, FP32_REDUCTION)
        _assert_close(hpo_f32_tr, ref_hpo64, FP32_REDUCTION)
        _assert_close(hr_f32_tr, ref_hr64, FP32_REDUCTION)
        _assert_close(hp_tr, ref_hp, BF16_REDUCTION)
        _assert_close(hpo_tr, ref_hpo, BF16_REDUCTION)
        _assert_close(hr_tr, ref_hr, BF16_REDUCTION)
        # RFC §3 pre-rounding FP32 check of pre-mix and write-back (same BF16 inputs).
        bi_f32_same = tr.mhc_apply_pre_triton(ref_hp, streams, out_dtype=torch.float32)
        new_f32_same = tr.mhc_v2_post_triton(streams, sub, ref_hpo, ref_hr, out_dtype=torch.float32)
        _assert_close(bi_f32_same, ref_bi64, FP32_REDUCTION)
        _assert_close(new_f32_same, ref_new64, FP32_REDUCTION)
        _assert_close(bi_bf16_tr, ref_bi16, BF16_REDUCTION)
        _assert_close(new_bf16_tr, ref_new16, BF16_REDUCTION)

    @pytest.mark.parametrize("num_modalities", [1, 3])
    def test_triton_sinkhorn_formula_482b_matches_golden_and_fp64(self, num_modalities):
        t, h = 33, 6144
        streams, _, w, b, ids = _make_v2_inputs(
            t, h, num_modalities=num_modalities, seed=2000 + num_modalities, device="cuda"
        )
        logits = tr.mhc_v2_rmsnorm_proj_triton(streams, w, b, ids)
        raw_res = logits[:, 8:24].view(t, 4, 4).contiguous()
        hr_tr_f32 = tr.mhc_res_sinkhorn_triton(raw_res, out_dtype=torch.float32, formula="482b")
        hr_g_f32 = g.mhc_res_sinkhorn(raw_res, out_dtype=torch.float32, formula="482b")
        _assert_close(hr_tr_f32, hr_g_f32, FP32_REDUCTION)

        # Negative control A08 on GPU Triton too (full Preview formula with matmul_scale).
        hr_prev = tr.mhc_res_sinkhorn_triton(
            raw_res,
            torch.tensor([1.0], device="cuda"),
            torch.zeros(4, 4, device="cuda"),
            g.matmul_scale(h),
            out_dtype=torch.float32,
            formula="preview",
        )
        assert (hr_tr_f32 - hr_prev).abs().max().item() > 5e-2

    @pytest.mark.parametrize("num_modalities", [1, 3])
    def test_triton_input_backward_and_autograd_vs_fp64(self, num_modalities):
        t, h = 19, 1024
        streams, sub, w, b, ids = _make_v2_inputs(
            t,
            h,
            num_modalities=num_modalities,
            seed=3000 + num_modalities,
            stream_dtype=torch.float32,
            device="cuda",
        )
        gen = torch.Generator(device="cuda").manual_seed(3100)
        dy_branch = _normalize_rms(torch.randn(t, h, generator=gen, device="cuda"))
        d_new = _normalize_rms(torch.randn(t, 4, h, generator=gen, device="cuda"))

        # Triton end-to-end autograd.
        s_tr = streams.clone().requires_grad_(True)
        sub_tr = sub.clone().requires_grad_(True)
        bi_tr, hpo_tr, hr_tr = tr.mhc_v2_pre(s_tr, w, b, ids)
        new_tr = tr.mhc_v2_post(s_tr, sub_tr, hpo_tr, hr_tr)
        loss_tr = (bi_tr * dy_branch).sum() + (new_tr * d_new).sum()
        ds_tr, dsub_tr = torch.autograd.grad(loss_tr, (s_tr, sub_tr))

        # FP64 end-to-end autograd (exact double math without intermediate BF16 casts since
        # stream_dtype=float32 here).
        s64 = streams.double().requires_grad_(True)
        sub64 = sub.double().requires_grad_(True)
        l64 = _fp64_v2_logits(s64, w, b, ids)
        hp64, hpo64, hr64 = _fp64_v2_split_weights(l64)
        bi64 = torch.einsum("ti,tic->tc", hp64, s64)
        new64 = hpo64[:, :, None] * sub64[:, None, :] + torch.einsum("tij,tjc->tic", hr64, s64)
        loss64 = (bi64 * dy_branch.double()).sum() + (new64 * d_new.double()).sum()
        ds_ref, dsub_ref = torch.autograd.grad(loss64, (s64, sub64))

        _assert_close(ds_tr, ds_ref, FP32_REDUCTION)
        _assert_close(dsub_tr, dsub_ref, FP32_REDUCTION)

    @pytest.mark.parametrize("num_modalities", [1, 3])
    def test_triton_changed_elements_share_under_1pct(self, num_modalities):
        """RFC §3: >=10,000 output elements vs FP64 rounding at the exact same points."""
        t, h = 16, 6144  # new_streams has 16*4*6144 = 393,216 elements, branch_in has 98,304
        streams, sub, w, b, ids = _make_v2_inputs(
            t,
            h,
            num_modalities=num_modalities,
            seed=4000 + num_modalities,
            stream_dtype=torch.bfloat16,
            device="cuda",
        )
        bi_tr, hpo_tr, hr_tr = tr.mhc_v2_pre_triton(streams, w, b, ids)
        new_tr = tr.mhc_v2_post_triton(streams, sub, hpo_tr, hr_tr)
        _, _, _, _, _, ref_bi16, _, ref_new16 = _fp64_v2_forward_rounded(streams, sub, w, b, ids)

        assert bi_tr.numel() >= 10_000 and new_tr.numel() >= 10_000
        bi_diff = (bi_tr.view(torch.int16) != ref_bi16.view(torch.int16)).float().mean().item()
        new_diff = (new_tr.view(torch.int16) != ref_new16.view(torch.int16)).float().mean().item()
        assert bi_diff <= 0.01, f"branch_in changed element share {bi_diff:.4%} > 1%"
        assert new_diff <= 0.01, f"new_streams changed element share {new_diff:.4%} > 1%"

    @pytest.mark.parametrize("num_modalities", [1, 3])
    def test_triton_token_invariance_fwd_and_bwd(self, num_modalities):
        t, h = 33, 6144
        streams, sub, w, b, ids = _make_v2_inputs(
            t,
            h,
            num_modalities=num_modalities,
            seed=5000 + num_modalities,
            stream_dtype=torch.bfloat16,
            device="cuda",
            unsorted=True,
        )
        gen = torch.Generator(device="cuda").manual_seed(5100)
        dy_branch = _normalize_rms(torch.randn(t, h, generator=gen, device="cuda"))
        d_new = _normalize_rms(torch.randn(t, 4, h, generator=gen, device="cuda"))

        def run(s, sb, md, dy, dn):
            s = s.clone().requires_grad_(True)
            sb = sb.clone().requires_grad_(True)
            bi, hpo, hr = tr.mhc_v2_pre(s, w, b, md)
            new = tr.mhc_v2_post(s, sb, hpo, hr)
            ds, dsb = torch.autograd.grad((bi.float() * dy).sum() + (new.float() * dn).sum(), (s, sb))
            return bi, hpo, hr, new, ds, dsb

        bi_all, hpo_all, hr_all, new_all, ds_all, dsb_all = run(streams, sub, ids, dy_branch, d_new)
        # Subset (T=1), odd batch (T=5), and reversed order must match raw bytes.
        for sl in (slice(0, 1), slice(17, 18), slice(32, 33), slice(10, 15)):
            bi_s, hpo_s, hr_s, new_s, ds_s, dsb_s = run(
                streams[sl],
                sub[sl],
                None if ids is None else ids[sl],
                dy_branch[sl],
                d_new[sl],
            )
            _same_bits(bi_all[sl], bi_s)
            _same_bits(hpo_all[sl], hpo_s)
            _same_bits(hr_all[sl], hr_s)
            _same_bits(new_all[sl], new_s)
            _same_bits(ds_all[sl], ds_s)
            _same_bits(dsb_all[sl], dsb_s)

        perm = torch.randperm(t, generator=torch.Generator(device="cuda").manual_seed(5200), device="cuda")
        bi_p, hpo_p, hr_p, new_p, ds_p, dsb_p = run(
            streams[perm],
            sub[perm],
            None if ids is None else ids[perm],
            dy_branch[perm],
            d_new[perm],
        )
        _same_bits(bi_all[perm], bi_p)
        _same_bits(hpo_all[perm], hpo_p)
        _same_bits(hr_all[perm], hr_p)
        _same_bits(new_all[perm], new_p)
        _same_bits(ds_all[perm], ds_p)
        _same_bits(dsb_all[perm], dsb_p)

    def test_triton_independent_of_global_determinism_flag(self):
        t, h = 19, 6144
        streams, sub, w, b, ids = _make_v2_inputs(
            t, h, num_modalities=3, seed=6000, device="cuda"
        )
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(False)
            bi0, hpo0, hr0 = tr.mhc_v2_pre_triton(streams, w, b, ids)
            new0 = tr.mhc_v2_post_triton(streams, sub, hpo0, hr0)

            torch.use_deterministic_algorithms(True)
            bi1, hpo1, hr1 = tr.mhc_v2_pre_triton(streams, w, b, ids)
            new1 = tr.mhc_v2_post_triton(streams, sub, hpo1, hr1)
        finally:
            torch.use_deterministic_algorithms(prev)

        _same_bits(bi0, bi1)
        _same_bits(hpo0, hpo1)
        _same_bits(hr0, hr1)
        _same_bits(new0, new1)

    def test_strict_profile_readback_triton_482b(self):
        with strict_backend_environment(MAGI2_CUDA_STRICT_PROFILE):
            request = mhc_sinkhorn_request(
                MAGI2_CUDA_STRICT_PROFILE,
                backend="triton",
                requested_dtype="bfloat16",
                input_dtype="bfloat16",
                compute_dtype="float32",
                layer=0,
            )
            streams, _, w, b, ids = _make_v2_inputs(16, 384, num_modalities=3, seed=7000, device="cuda")
            logits = tr.mhc_v2_rmsnorm_proj_triton(streams, w, b, ids)
            _, _, h_res = tr.mhc_v2_split_weights_triton(logits, out_dtype=torch.bfloat16)
            readback = mhc_sinkhorn_readback_from_execution(
                request,
                h_res,
                actual_backend_id=tr.triton_backend_id(h_res.device),
            )
            report = verify_strict_readback(
                MAGI2_CUDA_STRICT_PROFILE,
                provider=TorchRuntimeReadbackProvider(
                    topology=Magi2Topology(1, 1, 1),
                    operator_readbacks={MHC_SINKHORN_OPERATOR: readback},
                ),
                requests=(request,),
                shape=Magi2ShapeRequest(
                    hidden_size=384,
                    num_streams=4,
                    num_attention_heads=6,
                    head_dim=64,
                    moe_num_heads=12,
                    moe_num_experts=16,
                    moe_top_k=6,
                    seq_len=128,
                    batch_size=2,
                    dtype="bfloat16",
                ),
                expected_topology=Magi2Topology(1, 1, 1),
            )
            assert report.operators == (readback,)
