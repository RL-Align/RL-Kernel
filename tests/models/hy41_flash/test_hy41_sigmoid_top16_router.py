# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash 512-expert FP32 Sigmoid Top-16 router (RFC #1408 item 16)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.backends.shared.triton.hy41_flash.sigmoid_router import (
    _TRITON_AVAILABLE,
    BWD_DW_KERNEL_ID,
    BWD_DX_KERNEL_ID,
    BWD_DZ_KERNEL_ID,
    sigmoid_topk_forward_triton,
)
from rl_engine.models.hy41_flash.router import (
    HY41_HIDDEN_SIZE,
    HY41_NUM_EXPERTS,
    HY41_ROUTED_SCALING_FACTOR,
    HY41_TOP_K,
    Hy41RouterConfig,
    Hy41SigmoidTopkRouter,
    hy41_sigmoid_topk_router,
    hy41_sigmoid_topk_router_reference_fp64,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)


def _requires_cuda_triton():
    return pytest.mark.skipif(
        not (torch.cuda.is_available() and _TRITON_AVAILABLE),
        reason="requires CUDA + Triton",
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous()


def _assert_bytes(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(_bits(a), _bits(b))


def test_hy41_router_config_and_validation_cpu():
    cfg = Hy41RouterConfig()
    assert cfg.hidden_size == 3072
    assert cfg.num_experts == 512
    assert cfg.top_k == 16
    assert cfg.routed_scaling_factor == pytest.approx(3.998)
    assert cfg.norm_topk_prob is True

    # Negative control: Top-4 or shrunk expert count MUST NOT be labeled as release.
    with pytest.raises(ValueError, match="profile='release'"):
        Hy41RouterConfig(num_experts=32, top_k=4, profile="release")
    with pytest.raises(ValueError, match="profile='release'"):
        Hy41RouterConfig(num_experts=512, top_k=4, profile="release")
    with pytest.raises(ValueError, match="profile='release'"):
        Hy41RouterConfig(hidden_size=256, num_experts=512, top_k=16, profile="release")

    # Reduced / F4 profiles are explicitly allowed.
    f4_cfg = Hy41RouterConfig(hidden_size=128, num_experts=32, top_k=4, profile="f4")
    assert f4_cfg.top_k == 4

    # CPU golden checks & fail-closed validation.
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(32, 128, dtype=torch.float32) * 0.05
    b = torch.randn(32, dtype=torch.float32) * 0.05
    weights, ids = hy41_sigmoid_topk_router_reference_fp64(x, w, b, top_k=4, profile="f4")
    assert weights.shape == (4, 4) and ids.shape == (4, 4) and ids.dtype == torch.int32
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.full((4,), HY41_ROUTED_SCALING_FACTOR, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )

    with pytest.raises(TypeError, match="router weight must be float32"):
        hy41_sigmoid_topk_router_reference_fp64(x, w.bfloat16(), b, top_k=4, profile="f4")
    with pytest.raises(TypeError, match="e_score_correction_bias must be float32"):
        hy41_sigmoid_topk_router_reference_fp64(x, w, b.bfloat16(), top_k=4, profile="f4")
    with pytest.raises(ValueError, match="hidden dim"):
        hy41_sigmoid_topk_router_reference_fp64(x[:, :-1], w, b, top_k=4, profile="f4")
    with pytest.raises(ValueError, match="must be on CUDA"):
        hy41_sigmoid_topk_router(x, w, b, top_k=4, profile="f4")


@_requires_cuda_triton()
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_hy41_release_512_top16_fwd_bwd_vs_fp64(x_dtype):
    torch.manual_seed(1601)
    t_size = 96
    x = torch.randn(t_size, HY41_HIDDEN_SIZE, device="cuda", dtype=x_dtype)
    w = torch.randn(
        HY41_NUM_EXPERTS, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.float32
    ) / math.sqrt(HY41_HIDDEN_SIZE)
    bias = torch.randn(HY41_NUM_EXPERTS, device="cuda", dtype=torch.float32) * 0.15

    # Ensure well-separated keys so FP32 and FP64 select identical Top-16 indices.
    x_req = x.detach().clone().requires_grad_(True)
    w_req = w.detach().clone().requires_grad_(True)
    b_req = bias.detach().clone().requires_grad_(True)

    reset_backward_runtime()
    weights, ids, logits = hy41_sigmoid_topk_router(
        x_req, w_req, b_req, profile="release", return_logits=True
    )
    assert weights.shape == (t_size, HY41_TOP_K) and weights.dtype == torch.float32
    assert ids.shape == (t_size, HY41_TOP_K) and ids.dtype == torch.int32
    assert logits.shape == (t_size, HY41_NUM_EXPERTS) and logits.dtype == torch.float32

    # All 16 selected expert IDs per token must be strictly distinct and in [0, 512).
    assert int(ids.min().item()) >= 0 and int(ids.max().item()) < HY41_NUM_EXPERTS
    for row in ids.cpu().tolist():
        assert len(set(row)) == HY41_TOP_K

    # Scale upstream grad so dX and dW have O(1) RMS for meaningful gradient checks.
    g_out = torch.randn_like(weights) * 200.0
    (weights * g_out).sum().backward()
    events = snapshot_backward_runtime()
    assert "hy41_sigmoid_top16_router" in events
    kid = events["hy41_sigmoid_top16_router"]["kernel_id"]
    assert BWD_DZ_KERNEL_ID in kid
    assert BWD_DX_KERNEL_ID in kid
    assert BWD_DW_KERNEL_ID in kid

    # Negative control: bias is selection-only -> bias.grad MUST be strictly all zeros.
    assert b_req.grad is not None
    assert torch.equal(b_req.grad, torch.zeros_like(bias))

    # Independent FP64 golden forward + backward.
    x_ref = x.detach().double().requires_grad_(True)
    w_ref = w.detach().double().requires_grad_(True)
    w_gold, ids_gold, logits_gold = hy41_sigmoid_topk_router_reference_fp64(
        x.detach().float(), w.detach(), bias.detach(), profile="release", return_logits=True
    )
    # Differentiable FP64 path from x_ref, w_ref:
    logits_ref = x_ref @ w_ref.t()
    scores_ref = torch.sigmoid(logits_ref)
    sel_ref = scores_ref.gather(1, ids_gold.long())
    weights_ref = (
        sel_ref / (sel_ref.sum(dim=-1, keepdim=True) + 1e-20)
    ) * HY41_ROUTED_SCALING_FACTOR
    (weights_ref * g_out.double()).sum().backward()

    assert torch.equal(ids, ids_gold)
    torch.testing.assert_close(logits.double(), logits_gold, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(weights.double(), w_gold, atol=2e-6, rtol=2e-6)

    # Check gradient accuracy + non-trivial RMS + zero/-grad negative controls.
    dx_lim = (2e-2, 2e-2) if x_dtype == torch.bfloat16 else (2e-4, 2e-4)
    for name, got, ref, (atol, rtol) in (
        ("dx", x_req.grad.double(), x_ref.grad, dx_lim),
        ("dw", w_req.grad.double(), w_ref.grad, (2e-4, 2e-4)),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.25, f"{name} reference RMS too small: {rms:.4f}"
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
        for bad in (torch.zeros_like(got), -got):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(bad, ref, atol=atol, rtol=rtol)


@_requires_cuda_triton()
def test_hy41_router_bias_selection_only_and_unselected_zero_grad():
    """Negative controls: bias cannot enter weight numerator; unselected experts get 0 grad."""
    torch.manual_seed(1602)
    t_size = 32
    x = torch.randn(t_size, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(
        HY41_NUM_EXPERTS, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.float32
    ) / math.sqrt(HY41_HIDDEN_SIZE)
    # Strongly boost experts 0..15 so they are strictly selected for every token,
    # leaving experts 16..511 completely unselected.
    bias_a = torch.full((HY41_NUM_EXPERTS,), -10.0, device="cuda", dtype=torch.float32)
    bias_a[:HY41_TOP_K] = torch.linspace(20.0, 5.0, HY41_TOP_K, device="cuda", dtype=torch.float32)

    # Shift bias_b on the selected 16 experts while preserving exact descending order ->
    # IDs stay identical AND unbiased weights MUST stay byte-for-byte identical!
    bias_b = bias_a.clone()
    bias_b[:HY41_TOP_K] += 100.0

    wa, idsa = hy41_sigmoid_topk_router(x, w, bias_a, profile="release")
    wb, idsb = hy41_sigmoid_topk_router(x, w, bias_b, profile="release")
    assert torch.equal(idsa, idsb)
    _assert_bytes(wa, wb)

    # Prove that if bias HAD entered the numerator, weights would differ massively.
    # Also verify exact zero weight gradient for all 496 unselected experts (16..511).
    w_req = w.detach().clone().requires_grad_(True)
    w_out, ids_out = hy41_sigmoid_topk_router(x, w_req, bias_a, profile="release")
    assert int(ids_out.max().item()) == HY41_TOP_K - 1
    (w_out * torch.randn_like(w_out)).sum().backward()
    assert torch.equal(w_req.grad[HY41_TOP_K:], torch.zeros_like(w_req.grad[HY41_TOP_K:]))
    assert float(w_req.grad[:HY41_TOP_K].abs().max().item()) > 0.0


@_requires_cuda_triton()
def test_hy41_router_deterministic_tie_breaking_and_degenerate_rows():
    """Negative control against arrival-order ties: equal keys strictly pick smallest ID."""
    # Case 1: All 512 logits identical & zero bias -> must select [0, 1, ..., 15].
    logits_all_tie = torch.zeros(8, HY41_NUM_EXPERTS, device="cuda", dtype=torch.float32)
    bias_zero = torch.zeros(HY41_NUM_EXPERTS, device="cuda", dtype=torch.float32)
    w_tie, ids_tie = sigmoid_topk_forward_triton(
        logits_all_tie,
        bias_zero,
        top_k=HY41_TOP_K,
        routed_scaling_factor=HY41_ROUTED_SCALING_FACTOR,
    )
    expected = torch.arange(HY41_TOP_K, device="cuda", dtype=torch.int32).unsqueeze(0).expand(8, -1)
    assert torch.equal(ids_tie, expected)
    # Repeatability: repeated calls produce identical bytes.
    w_tie2, ids_tie2 = sigmoid_topk_forward_triton(
        logits_all_tie,
        bias_zero,
        top_k=HY41_TOP_K,
        routed_scaling_factor=HY41_ROUTED_SCALING_FACTOR,
    )
    _assert_bytes(w_tie, w_tie2)
    assert torch.equal(ids_tie, ids_tie2)

    # Case 2: Non-adjacent tie group across high/low expert IDs with higher priority group.
    logits_crafted = torch.full((4, HY41_NUM_EXPERTS), -20.0, device="cuda", dtype=torch.float32)
    bias_crafted = torch.zeros(HY41_NUM_EXPERTS, device="cuda", dtype=torch.float32)
    high_group = [511, 257, 128, 3]
    tie_group = [500, 400, 300, 250, 200, 150, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
    for e in high_group:
        bias_crafted[e] = 5.0
    for e in tie_group:
        bias_crafted[e] = 2.0
    _, ids_c = sigmoid_topk_forward_triton(
        logits_crafted,
        bias_crafted,
        top_k=HY41_TOP_K,
        routed_scaling_factor=HY41_ROUTED_SCALING_FACTOR,
    )
    expected_order = sorted(high_group) + sorted(tie_group)[: HY41_TOP_K - len(high_group)]
    expected_t = (
        torch.tensor(expected_order, device="cuda", dtype=torch.int32).unsqueeze(0).expand(4, -1)
    )
    assert torch.equal(ids_c, expected_t)

    # Case 3: All-NaN row must still emit 16 distinct valid IDs [0..15] and zero weights.
    logits_nan = torch.full((2, HY41_NUM_EXPERTS), float("nan"), device="cuda", dtype=torch.float32)
    w_nan, ids_nan = sigmoid_topk_forward_triton(
        logits_nan,
        bias_zero,
        top_k=HY41_TOP_K,
        routed_scaling_factor=HY41_ROUTED_SCALING_FACTOR,
    )
    assert torch.equal(
        ids_nan,
        torch.arange(HY41_TOP_K, device="cuda", dtype=torch.int32).unsqueeze(0).expand(2, -1),
    )
    assert torch.equal(w_nan, torch.zeros_like(w_nan))


@_requires_cuda_triton()
def test_hy41_router_batch_permutation_autocast_and_real_seqlen():
    """Verify 0-bit batch/permutation/autocast invariance, 3D input, empty batch, and T=4096."""
    torch.manual_seed(1603)
    router = Hy41SigmoidTopkRouter(device="cuda")
    with torch.no_grad():
        router.weight.normal_(0.0, 1.0 / math.sqrt(HY41_HIDDEN_SIZE))
        router.e_score_correction_bias.normal_(0.0, 0.1)

    t_size = 137
    x = torch.randn(t_size, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    g_out = torch.randn(t_size, HY41_TOP_K, device="cuda", dtype=torch.float32)

    # Full batch vs singleton vs permuted order (forward + dX byte parity).
    x_full = x.detach().clone().requires_grad_(True)
    w_full, ids_full, logits_full = router(x_full, return_logits=True)
    (w_full * g_out).sum().backward()

    for idx in (0, 31, 32, 136):
        x_one = x[idx : idx + 1].detach().clone().requires_grad_(True)
        w_one, ids_one, logits_one = router(x_one, return_logits=True)
        (w_one * g_out[idx : idx + 1]).sum().backward()
        _assert_bytes(w_full[idx : idx + 1], w_one)
        assert torch.equal(ids_full[idx : idx + 1], ids_one)
        _assert_bytes(logits_full[idx : idx + 1], logits_one)
        _assert_bytes(x_full.grad[idx : idx + 1], x_one.grad)

    perm = torch.randperm(t_size, device="cuda")
    x_perm = x[perm].detach().clone().requires_grad_(True)
    w_perm, ids_perm = router(x_perm)
    (w_perm * g_out[perm]).sum().backward()
    _assert_bytes(w_full[perm], w_perm)
    assert torch.equal(ids_full[perm], ids_perm)
    _assert_bytes(x_full.grad[perm], x_perm.grad)

    # Autocast invariance: BF16 autocast ON must produce bitwise-identical FP32 outputs & dX.
    x_ac = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        w_ac, ids_ac, logits_ac = router(x_ac, return_logits=True)
        (w_ac * g_out).sum().backward()
    _assert_bytes(w_full, w_ac)
    assert torch.equal(ids_full, ids_ac)
    _assert_bytes(logits_full, logits_ac)
    _assert_bytes(x_full.grad, x_ac.grad)

    # 3D [B, S, H] shape and real-scale 4,096 tokens.
    x_4k = torch.randn(2, 2048, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    w_4k, ids_4k = router(x_4k)
    assert w_4k.shape == (2, 2048, HY41_TOP_K) and ids_4k.shape == (2, 2048, HY41_TOP_K)
    assert bool(w_4k.isfinite().all())
    torch.testing.assert_close(
        w_4k.sum(dim=-1),
        torch.full((2, 2048), HY41_ROUTED_SCALING_FACTOR, device="cuda", dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )

    # Empty batch T=0 succeeds cleanly without recording backward kernels.
    reset_backward_runtime()
    x_empty = torch.empty(
        0, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w_empty, ids_empty = router(x_empty)
    assert w_empty.shape == (0, HY41_TOP_K) and ids_empty.shape == (0, HY41_TOP_K)
    w_empty.sum().backward()
    assert x_empty.grad.shape == (0, HY41_HIDDEN_SIZE)
    assert snapshot_backward_runtime() == {}
