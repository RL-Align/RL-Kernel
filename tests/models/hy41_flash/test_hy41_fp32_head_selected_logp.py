# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash final norm, FP32 lm_head, and selected logprob (RFC #1408 row 20)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.hy41_flash.fp32_head_logp import (
    HY41_DEFAULT_NUM_VOCAB_TILES,
    HY41_HIDDEN_SIZE,
    HY41_RMS_NORM_EPS,
    HY41_VOCAB_SIZE,
    HYV4FlashFP32LMHead,
    hy41_final_norm_fp32_head_selected_logp,
    hy41_fp32_lm_head,
    hy41_vocab_parallel_selected_logp,
    prepare_shifted_targets,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _run_end_to_end(
    hidden: torch.Tensor,
    norm_w: torch.Tensor,
    head_w: torch.Tensor,
    targets: torch.Tensor,
    active_mask: torch.Tensor,
    grad_logp: torch.Tensor,
    *,
    tp_world: int,
    real_vocab_size: int = HY41_VOCAB_SIZE,
):
    h_in = hidden.clone().requires_grad_(True)
    nw_in = norm_w.clone().requires_grad_(True)
    chunks = list(head_w.chunk(tp_world, dim=0))
    w_shards = [c.clone().detach().requires_grad_(True) for c in chunks]
    logp, lse = hy41_final_norm_fp32_head_selected_logp(
        h_in,
        nw_in,
        w_shards,
        targets,
        active_mask,
        real_vocab_size=real_vocab_size,
        num_vocab_tiles=HY41_DEFAULT_NUM_VOCAB_TILES,
        rms_norm_eps=HY41_RMS_NORM_EPS,
    )
    (logp * grad_logp).sum().backward()
    dw_full = torch.cat([w.grad.detach() for w in w_shards], dim=0)
    return logp.detach(), lse.detach(), h_in.grad.detach(), nw_in.grad.detach(), dw_full


@pytest.mark.parametrize("padded_vocab", [HY41_VOCAB_SIZE, 122_880])
def test_real_vocab_tp_invariance_bitwise_and_fp64_parity(padded_vocab: int) -> None:
    """TP=1 vs TP=2/4/8 strict bitwise equality at H=3072, real V=120,832 (unpadded & padded)."""
    g = torch.Generator(device="cuda").manual_seed(2026)
    rows = 6
    hidden = (torch.randn(rows, HY41_HIDDEN_SIZE, generator=g, device="cuda") * 0.2).float()
    norm_w = (1.0 + torch.randn(HY41_HIDDEN_SIZE, generator=g, device="cuda") * 0.05).float()
    head_w = (
        torch.randn(padded_vocab, HY41_HIDDEN_SIZE, generator=g, device="cuda") * 0.02
    ).float()
    targets = torch.tensor([0, 17, 60_000, HY41_VOCAB_SIZE - 1, 123, 5], device="cuda")
    active = torch.tensor([True, True, True, True, False, True], device="cuda")
    grad_logp = torch.randn(rows, generator=g, device="cuda", dtype=torch.float32)

    ref_tp1 = _run_end_to_end(hidden, norm_w, head_w, targets, active, grad_logp, tp_world=1)

    for tp_world in (2, 4, 8):
        out = _run_end_to_end(hidden, norm_w, head_w, targets, active, grad_logp, tp_world=tp_world)
        for name, a, b in zip(
            ("selected_logp", "lse", "grad_hidden", "grad_norm_w", "grad_head_w"),
            ref_tp1,
            out,
            strict=True,
        ):
            assert torch.equal(
                a, b
            ), f"TP={tp_world} mismatch on {name} (padded_vocab={padded_vocab})"

    # Inactive row selected_logp must be strictly zero.
    assert ref_tp1[0][4].item() == 0.0

    # Compare forward logprob/LSE against independent FP64 reference.
    h64 = hidden.double()
    nw64 = norm_w.double()
    rms = torch.rsqrt(h64.square().mean(-1, keepdim=True) + HY41_RMS_NORM_EPS)
    hn64 = h64 * rms * nw64
    logits64 = hn64 @ head_w[:HY41_VOCAB_SIZE].double().t()
    lse64 = torch.logsumexp(logits64, dim=-1)
    logp64 = torch.where(
        active, logits64.gather(1, targets.unsqueeze(1)).squeeze(1) - lse64, torch.zeros_like(lse64)
    )
    assert (ref_tp1[0].double() - logp64).abs().max().item() < 1e-4
    assert (ref_tp1[1].double() - lse64).abs().max().item() < 1e-4


def test_padded_vocab_adversarial_winner_isolated() -> None:
    """Adversarial +1e4 logits in padding columns >= 120,832 must have zero effect."""
    g = torch.Generator(device="cuda").manual_seed(2027)
    rows = 4
    padded_vocab = 122_880
    real_logits = (torch.randn(rows, HY41_VOCAB_SIZE, generator=g, device="cuda") * 2.0).float()
    pad_clean = torch.zeros(
        rows, padded_vocab - HY41_VOCAB_SIZE, device="cuda", dtype=torch.float32
    )
    pad_evil = torch.full(
        (rows, padded_vocab - HY41_VOCAB_SIZE), 1e4, device="cuda", dtype=torch.float32
    )

    logits_clean = torch.cat([real_logits, pad_clean], dim=1)
    logits_evil = torch.cat([real_logits, pad_evil], dim=1)
    targets = torch.tensor([1, 5000, HY41_VOCAB_SIZE - 1, 42], device="cuda")
    active = torch.tensor([True, True, True, False], device="cuda")
    g_logp = torch.ones(rows, device="cuda", dtype=torch.float32)

    s_clean = list(logits_clean.chunk(4, dim=1))
    s_clean = [s.detach().clone().requires_grad_(True) for s in s_clean]
    lp_c, lse_c = hy41_vocab_parallel_selected_logp(s_clean, targets, active)
    (lp_c * g_logp).sum().backward()

    s_evil = list(logits_evil.chunk(4, dim=1))
    s_evil = [s.detach().clone().requires_grad_(True) for s in s_evil]
    lp_e, lse_e = hy41_vocab_parallel_selected_logp(s_evil, targets, active)
    (lp_e * g_logp).sum().backward()

    assert torch.equal(lp_c, lp_e)
    assert torch.equal(lse_c, lse_e)
    for i in range(4):
        assert torch.equal(s_clean[i].grad, s_evil[i].grad)

    # Padding columns and inactive row must receive strictly zero gradient.
    grad_full = torch.cat([s.grad for s in s_evil], dim=1)
    assert torch.all(grad_full[:, HY41_VOCAB_SIZE:] == 0)
    assert torch.all(grad_full[3] == 0)

    # Negative control: naive unmasked log-softmax IS corrupted by the padded winner.
    naive_lse = torch.logsumexp(logits_evil, dim=-1)
    assert (naive_lse - lse_e).abs().min().item() > 9000.0


def test_shifted_targets_and_eos_masking() -> None:
    eos_id = 2
    input_ids = torch.tensor(
        [
            [10, 11, eos_id, 13, 14],
            [20, 21, 22, 23, eos_id],
        ],
        device="cuda",
    )
    attn_mask = torch.ones_like(input_ids)
    resp_mask = torch.tensor(
        [
            [0, 1, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ],
        device="cuda",
    )
    targets, active = prepare_shifted_targets(
        input_ids,
        attention_mask=attn_mask,
        response_mask=resp_mask,
        eos_token_id=eos_id,
    )
    assert torch.equal(targets, input_ids[:, 1:])
    # Row 0: [11(True), EOS(True), 13(False after EOS), 14(False)]
    # Row 1: [21(False by resp_mask), 22(True), 23(True), EOS(True)]
    expected_active = torch.tensor(
        [
            [True, True, False, False],
            [False, True, True, True],
        ],
        device="cuda",
    )
    assert torch.equal(active, expected_active)

    # Negative control: unshifted targets (off-by-one) disagree with shifted targets.
    assert not torch.equal(targets, input_ids[:, :-1])

    # Padded target ID >= vocab_size rejected.
    bad_ids = torch.tensor([[10, HY41_VOCAB_SIZE]], device="cuda")
    with pytest.raises(ValueError, match="padded or negative"):
        prepare_shifted_targets(bad_ids)


def test_bf16_logits_and_head_controls_rejected() -> None:
    h = torch.randn(2, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, HY41_HIDDEN_SIZE, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="enable_lm_head_fp32=True"):
        hy41_fp32_lm_head(h, w, enable_lm_head_fp32=False)
    with pytest.raises(ValueError, match="enable_lm_head_fp32=True"):
        HYV4FlashFP32LMHead(HY41_HIDDEN_SIZE, 128, enable_lm_head_fp32=False)

    bf16_shard = torch.randn(4, 122_880, device="cuda", dtype=torch.bfloat16)
    targets = torch.tensor([0, 1, 2, 3], device="cuda")
    active = torch.ones(4, device="cuda", dtype=torch.bool)
    with pytest.raises(TypeError, match="float32"):
        hy41_vocab_parallel_selected_logp([bf16_shard], targets, active)

    # Confirm BF16 truncation provably diverges from strict FP32 logits.
    fp32_logits = torch.randn(
        4, 4096, generator=torch.Generator(device="cuda").manual_seed(99), device="cuda"
    )
    lp_f32 = torch.log_softmax(fp32_logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    lp_bf16 = (
        torch.log_softmax(fp32_logits.bfloat16().float(), dim=-1)
        .gather(1, targets.unsqueeze(1))
        .squeeze(1)
    )
    assert not torch.equal(lp_f32, lp_bf16)
    assert (lp_f32 - lp_bf16).abs().max().item() > 1e-4

    # Padded target ID directly rejected by vocab-parallel op.
    fp32_shard = torch.randn(2, 122_880, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="padded-vocab winner"):
        hy41_vocab_parallel_selected_logp(
            [fp32_shard],
            torch.tensor([HY41_VOCAB_SIZE, 0], device="cuda"),
            torch.tensor([True, True], device="cuda"),
        )
