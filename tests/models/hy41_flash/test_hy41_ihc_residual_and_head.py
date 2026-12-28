# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash strict FP32 4-stream iHC and HyperHead (RFC #1408 row 09)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.hy41_flash.ihc import (
    HY41_HC_EPS,
    HY41_HC_MAGNITUDE,
    HY41_HC_MULT,
    HY41_HIDDEN_SIZE,
    HY41_RMS_NORM_EPS,
    HYV4FlashHyperConnection,
    HYV4FlashHyperHead,
    hy41_ihc_writeback,
    hyper_head_reference,
    ihc_premix_reference,
    ihc_writeback_reference,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _init_hc(mod: HYV4FlashHyperConnection, seed: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        mod.fn.copy_(torch.randn(mod.fn.shape, generator=g, device="cuda") * 0.05)
        mod.base.copy_(torch.randn(mod.base.shape, generator=g, device="cuda") * 0.1)
        mod.scale.copy_(torch.tensor([0.35, 0.42], device="cuda", dtype=torch.float32))


def _init_head(mod: HYV4FlashHyperHead, seed: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        mod.hc_fn.copy_(torch.randn(mod.hc_fn.shape, generator=g, device="cuda") * 0.05)
        mod.hc_base.copy_(torch.randn(mod.hc_base.shape, generator=g, device="cuda") * 0.1)
        mod.hc_scale.copy_(torch.tensor([0.38], device="cuda", dtype=torch.float32))


@pytest.mark.parametrize("hidden_size", [256, HY41_HIDDEN_SIZE])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_premix_autocast_bitwise_and_reference_parity(hidden_size: int, dtype: torch.dtype) -> None:
    g = torch.Generator(device="cuda").manual_seed(109)
    x = (torch.randn(2, 7, HY41_HC_MULT, hidden_size, generator=g, device="cuda") * 0.5).to(dtype)
    grad_post = torch.randn(2, 7, HY41_HC_MULT, generator=g, device="cuda", dtype=torch.float32)
    grad_bi = torch.randn(2, 7, hidden_size, generator=g, device="cuda", dtype=dtype)

    mod = HYV4FlashHyperConnection(hidden_size).cuda()
    _init_hc(mod, 209)

    def run(autocast_on: bool):
        mod.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
            post, bi = mod(xi)
            (post * grad_post).sum().add((bi.float() * grad_bi.float()).sum()).backward()
        return (
            post.detach(),
            bi.detach(),
            xi.grad.detach(),
            mod.fn.grad.detach(),
            mod.base.grad.detach(),
            mod.scale.grad.detach(),
        )

    out_off = run(False)
    out_on = run(True)
    for a, b in zip(out_off, out_on, strict=True):
        assert torch.equal(a, b)

    # Compare against independent FP32 reference.
    xr = x.clone().requires_grad_(True)
    fn_r = mod.fn.detach().clone().requires_grad_(True)
    base_r = mod.base.detach().clone().requires_grad_(True)
    scale_r = mod.scale.detach().clone().requires_grad_(True)
    post_r, bi_r = ihc_premix_reference(
        xr,
        fn_r,
        base_r,
        scale_r,
        hc_mult=HY41_HC_MULT,
        hc_magnitude=HY41_HC_MAGNITUDE,
        hc_eps=HY41_HC_EPS,
        rms_norm_eps=HY41_RMS_NORM_EPS,
    )
    (post_r * grad_post).sum().add((bi_r.float() * grad_bi.float()).sum()).backward()

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert (out_off[0] - post_r).abs().max().item() < 1e-5
    assert (out_off[1].float() - bi_r.float()).abs().max().item() < atol
    assert (out_off[2].float() - xr.grad.float()).abs().max().item() < atol
    assert (out_off[3] - fn_r.grad).abs().max().item() < 1e-3
    assert (out_off[4] - base_r.grad).abs().max().item() < 1e-4
    assert (out_off[5] - scale_r.grad).abs().max().item() < 1e-4


@pytest.mark.parametrize("hidden_size", [256, HY41_HIDDEN_SIZE])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_writeback_autocast_bitwise_and_reference_parity(
    hidden_size: int, dtype: torch.dtype
) -> None:
    g = torch.Generator(device="cuda").manual_seed(309)
    post = torch.rand(2, 5, HY41_HC_MULT, generator=g, device="cuda", dtype=torch.float32) * 2.0
    branch_out = (torch.randn(2, 5, hidden_size, generator=g, device="cuda") * 0.5).to(dtype)
    residual = (torch.randn(2, 5, HY41_HC_MULT, hidden_size, generator=g, device="cuda") * 0.5).to(
        dtype
    )
    grad_out = (torch.randn(2, 5, HY41_HC_MULT, hidden_size, generator=g, device="cuda") * 0.5).to(
        dtype
    )

    def run(autocast_on: bool):
        p = post.clone().requires_grad_(True)
        b = branch_out.clone().requires_grad_(True)
        r = residual.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
            y = hy41_ihc_writeback(p, b, r)
            y.backward(grad_out)
        return y.detach(), p.grad.detach(), b.grad.detach(), r.grad.detach()

    out_off = run(False)
    out_on = run(True)
    for a, b in zip(out_off, out_on, strict=True):
        assert torch.equal(a, b)

    pr = post.clone().requires_grad_(True)
    br = branch_out.clone().requires_grad_(True)
    rr = residual.clone().requires_grad_(True)
    yr = ihc_writeback_reference(pr, br, rr)
    yr.backward(grad_out)
    assert torch.equal(out_off[0], yr)
    assert (out_off[1] - pr.grad).abs().max().item() < 1e-4
    assert torch.equal(out_off[2], br.grad)
    assert torch.equal(out_off[3], rr.grad)


@pytest.mark.parametrize("hidden_size", [256, HY41_HIDDEN_SIZE])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hyper_head_autocast_bitwise_and_reference_parity(
    hidden_size: int, dtype: torch.dtype
) -> None:
    g = torch.Generator(device="cuda").manual_seed(409)
    x = (torch.randn(2, 6, HY41_HC_MULT, hidden_size, generator=g, device="cuda") * 0.5).to(dtype)
    grad_out = (torch.randn(2, 6, hidden_size, generator=g, device="cuda") * 0.5).to(dtype)

    head = HYV4FlashHyperHead(hidden_size).cuda()
    _init_head(head, 509)

    def run(autocast_on: bool):
        head.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_on):
            y = head(xi)
            y.backward(grad_out)
        return (
            y.detach(),
            xi.grad.detach(),
            head.hc_fn.grad.detach(),
            head.hc_base.grad.detach(),
            head.hc_scale.grad.detach(),
        )

    out_off = run(False)
    out_on = run(True)
    for a, b in zip(out_off, out_on, strict=True):
        assert torch.equal(a, b)

    xr = x.clone().requires_grad_(True)
    fn_r = head.hc_fn.detach().clone().requires_grad_(True)
    base_r = head.hc_base.detach().clone().requires_grad_(True)
    scale_r = head.hc_scale.detach().clone().requires_grad_(True)
    yr = hyper_head_reference(xr, fn_r, base_r, scale_r, hc_mult=HY41_HC_MULT, hc_eps=HY41_HC_EPS)
    yr.backward(grad_out)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert (out_off[0].float() - yr.float()).abs().max().item() < atol
    assert (out_off[1].float() - xr.grad.float()).abs().max().item() < atol
    assert (out_off[2] - fn_r.grad).abs().max().item() < 1e-3
    assert (out_off[3] - base_r.grad).abs().max().item() < 1e-4
    assert (out_off[4] - scale_r.grad).abs().max().item() < 1e-4


def test_row_permutation_and_batch_invariance_bitwise() -> None:
    g = torch.Generator(device="cuda").manual_seed(609)
    H = 256
    T = 13
    x = torch.randn(1, T, HY41_HC_MULT, H, generator=g, device="cuda", dtype=torch.bfloat16)
    perm = torch.randperm(T, generator=g, device="cuda")
    inv_perm = torch.argsort(perm)
    grad_post = torch.randn(1, T, HY41_HC_MULT, generator=g, device="cuda", dtype=torch.float32)
    grad_bi = torch.randn(1, T, H, generator=g, device="cuda", dtype=torch.bfloat16)

    mod = HYV4FlashHyperConnection(H).cuda()
    _init_hc(mod, 709)

    x1 = x.clone().requires_grad_(True)
    p1, b1 = mod(x1)
    (p1 * grad_post).sum().add((b1.float() * grad_bi.float()).sum()).backward()
    dx1 = x1.grad.detach()

    x2 = x[:, perm].clone().requires_grad_(True)
    p2, b2 = mod(x2)
    (p2 * grad_post[:, perm]).sum().add((b2.float() * grad_bi[:, perm].float()).sum()).backward()
    dx2 = x2.grad.detach()

    assert torch.equal(p1, p2[:, inv_perm])
    assert torch.equal(b1, b2[:, inv_perm])
    assert torch.equal(dx1, dx2[:, inv_perm])

    # Single-token invariance.
    xs = x[:, 5:6].clone().requires_grad_(True)
    ps, bs = mod(xs)
    assert torch.equal(p1[:, 5:6], ps)
    assert torch.equal(b1[:, 5:6], bs)


def test_negative_controls_and_validation() -> None:
    g = torch.Generator(device="cuda").manual_seed(809)
    H = 128
    x = torch.randn(2, 4, HY41_HC_MULT, H, generator=g, device="cuda", dtype=torch.float32)
    mod = HYV4FlashHyperConnection(H).cuda()
    _init_hc(mod, 909)

    post_ref, bi_ref = mod(x)

    # (a) Early BF16 cast inside iHC provably diverges from strict FP32.
    post_bf16, bi_bf16 = ihc_premix_reference(
        x.bfloat16(), mod.fn.detach(), mod.base.detach(), mod.scale.detach()
    )
    assert (post_ref - post_bf16).abs().max().item() > 1e-4
    assert (bi_ref - bi_bf16.float()).abs().max().item() > 1e-3

    # (b) Swapped stream indices fail parity.
    swapped = x[:, :, [1, 0, 2, 3], :].contiguous()
    post_sw, bi_sw = mod(swapped)
    assert not torch.equal(post_ref, post_sw)
    assert not torch.equal(bi_ref, bi_sw)

    # (c) Validation checks.
    with pytest.raises(ValueError, match="hc_mult=4"):
        HYV4FlashHyperConnection(H, hc_mult=2)
    with pytest.raises(ValueError, match="hc_mult=4"):
        HYV4FlashHyperHead(H, hc_mult=3)
    with pytest.raises(ValueError, match="stream dim"):
        mod(torch.zeros(2, 4, 2, H, device="cuda"))
    with pytest.raises(TypeError, match="float32"):
        ihc_premix_reference(x, mod.fn.detach().bfloat16(), mod.base.detach(), mod.scale.detach())
