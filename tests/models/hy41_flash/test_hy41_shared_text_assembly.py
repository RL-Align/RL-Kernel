# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash provider-neutral shared text assembly (RFC #1408 row 21)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.hy41_flash.text_assembly import (
    CONTRACT,
    HYV4FlashTextModel,
    build_eager_reference_providers,
    build_strict_provider_slots,
    validate_assembly_invariants,
)


@pytest.mark.parametrize("pattern,engram", [("SSWW", (1,)), ("SSWWWSWWWSWW", (1, 11))])
def test_f4_and_f12_assembly_fwd_bwd_and_mock_strict_parity(
    pattern: str, engram: tuple[int, ...]
) -> None:
    assert CONTRACT == "hy41-shared-text-assembly-v1"
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eager_model = HYV4FlashTextModel(
        layer_pattern=pattern,
        vocab_size=128,
        hidden_size=64,
        mlp_dim=128,
        engram_layers_0based=engram,
        providers=build_eager_reference_providers(),
    ).to(dev)
    strict_model = HYV4FlashTextModel(
        layer_pattern=pattern,
        vocab_size=128,
        hidden_size=64,
        mlp_dim=128,
        engram_layers_0based=engram,
        providers=build_strict_provider_slots(),
    ).to(dev)
    strict_model.load_state_dict(eager_model.state_dict())

    ids = torch.randint(0, 128, (10,), device=dev, dtype=torch.int64)
    ple_mask = torch.ones(10, device=dev, dtype=torch.bool)
    ple_mask[2:4] = False
    deltas = {idx: torch.randn(10, 4, 64, device=dev, dtype=torch.float32) for idx in engram}

    logits_e = eager_model(ids, engram_deltas=deltas, ple_mask=ple_mask)
    logits_s = strict_model(ids, engram_deltas=deltas, ple_mask=ple_mask)
    assert logits_e.dtype == torch.float32
    assert torch.equal(logits_e, logits_s)

    logits_e.sum().backward()
    logits_s.sum().backward()
    for (ne, pe), (ns, ps) in zip(
        eager_model.named_parameters(), strict_model.named_parameters(), strict=True
    ):
        assert ne == ns
        assert pe.grad is not None and ps.grad is not None
        assert torch.equal(pe.grad, ps.grad)


def test_negative_missing_post_norm_alias_and_mixed_mode() -> None:
    model = HYV4FlashTextModel(
        layer_pattern="SSWW",
        vocab_size=64,
        hidden_size=32,
        mlp_dim=64,
        engram_layers_0based=(1,),
    )
    validate_assembly_invariants(model)

    # Missing post_fc2_norm on layer 0.
    orig = model.layers[0].post_fc2_norm
    model.layers[0].post_fc2_norm = None
    with pytest.raises(ValueError, match=r"\[missing_post_norm\]"):
        validate_assembly_invariants(model)
    model.layers[0].post_fc2_norm = orig

    # Missing combine_output_norm on layer 1.
    orig_c = model.layers[1].combine_output_norm
    model.layers[1].combine_output_norm = None
    with pytest.raises(ValueError, match=r"\[missing_post_norm\]"):
        validate_assembly_invariants(model)
    model.layers[1].combine_output_norm = orig_c

    # Unintended weight alias between embed_tokens and lm_head.
    orig_lm = model.lm_head
    model.lm_head = model.embed_tokens
    with pytest.raises(ValueError, match=r"\[unintended_weight_alias\]"):
        validate_assembly_invariants(model)
    model.lm_head = orig_lm

    # Mixed provider mode rejection.
    with pytest.raises(ValueError, match=r"\[mixed_provider_mode\]"):
        build_strict_provider_slots(slot_modes={"rmsnorm": "strict", "dense_mlp": "eager"})

    # Forbid disabling FP32 lm_head.
    with pytest.raises(ValueError, match="enable_lm_head_fp32=True"):
        HYV4FlashTextModel(
            layer_pattern="SSWW",
            vocab_size=64,
            hidden_size=32,
            mlp_dim=64,
            enable_lm_head_fp32=False,
        )
