# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash-INT4 release reader and dequantization (RFC #1408 row 39)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.hy41_flash.int4_release_reader import (
    CONTRACT,
    POLICY_BLOCK128_FP8,
    POLICY_GROUP128_INT4_FP8,
    POLICY_IGNORED_BF16_FP32,
    TensorInventoryEntry,
    dequantize_block128_fp8,
    dequantize_block128_fp8_ref,
    dequantize_group128_int4,
    dequantize_group128_int4_ref,
    dequantize_per_token_fp8,
    pack_compressed_tensors_int4_lsb,
    resolve_hy41_int4_tensor_policy,
    validate_int4_checkpoint_inventory,
)


def test_policy_classification_and_inventory_validation() -> None:
    assert CONTRACT == "hy41-int4-release-reader-v1"
    assert resolve_hy41_int4_tensor_policy("model.layers.0.self_attn.o_proj.weight") == (
        POLICY_IGNORED_BF16_FP32
    )
    assert resolve_hy41_int4_tensor_policy("lm_head.weight") == POLICY_IGNORED_BF16_FP32
    assert resolve_hy41_int4_tensor_policy("visual.blocks.0.attn.qkv.weight") == (
        POLICY_IGNORED_BF16_FP32
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.5.mlp.engram.weight") == (
        POLICY_IGNORED_BF16_FP32
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.5.self_attn.linear_gate.weight") == (
        POLICY_BLOCK128_FP8
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.12.self_attn.o_proj.weight") == (
        POLICY_BLOCK128_FP8
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.41.self_attn.q_b_proj.weight") == (
        POLICY_BLOCK128_FP8
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.3.mlp.routed_expert_down_proj.weight") == (
        POLICY_GROUP128_INT4_FP8
    )
    assert resolve_hy41_int4_tensor_policy("model.layers.3.mlp.shared_experts.gate_up_proj") == (
        POLICY_GROUP128_INT4_FP8
    )

    valid_inv = [
        TensorInventoryEntry("lm_head.weight", (120832, 3072), "float32", False),
        TensorInventoryEntry("model.layers.0.self_attn.o_proj.weight", (3072, 8192), "bf16", False),
        TensorInventoryEntry(
            "model.layers.1.self_attn.o_proj.weight",
            (3072, 8192),
            "float8_e4m3fn",
            True,
            POLICY_BLOCK128_FP8,
            (24, 64),
        ),
        TensorInventoryEntry(
            "model.layers.1.mlp.routed_expert_down_proj.weight",
            (1536, 192),  # 192 * 8 = 1536 -> 12 groups of 128
            "int32",
            True,
            POLICY_GROUP128_INT4_FP8,
            (1536, 12),
        ),
    ]
    res = validate_int4_checkpoint_inventory(valid_inv)
    assert res["model.layers.1.self_attn.o_proj.weight"] == POLICY_BLOCK128_FP8

    # Mandatory negative: quantized excluded layer (layer 0, lm_head, ViT).
    for name in (
        "model.layers.0.self_attn.o_proj.weight",
        "lm_head.weight",
        "visual.blocks.0.attn.proj.weight",
    ):
        with pytest.raises(ValueError, match=r"\[quantized_excluded_layer\]"):
            validate_int4_checkpoint_inventory(
                [TensorInventoryEntry(name, (256, 256), "float8_e4m3fn", True, POLICY_BLOCK128_FP8)]
            )

    # Mandatory negative: bad scale shape.
    with pytest.raises(ValueError, match=r"\[invalid_scale_shape\]"):
        validate_int4_checkpoint_inventory(
            [
                TensorInventoryEntry(
                    "model.layers.2.self_attn.o_proj.weight",
                    (256, 256),
                    "float8_e4m3fn",
                    True,
                    POLICY_BLOCK128_FP8,
                    (1, 1),
                )
            ]
        )


def test_negative_nibble_order_and_out_of_range_int4() -> None:
    q = torch.randint(0, 16, (8, 128), dtype=torch.int32)
    packed = pack_compressed_tensors_int4_lsb(q)
    scales = torch.rand((8, 1), dtype=torch.float32) + 0.1

    with pytest.raises(ValueError, match=r"\[wrong_nibble_order\]"):
        dequantize_group128_int4(packed, scales, nibble_order="msb")
    with pytest.raises(ValueError, match=r"\[wrong_nibble_order\]"):
        dequantize_group128_int4_ref(packed, scales, nibble_order="msb")

    bad_q = q.clone()
    bad_q[0, 0] = 16
    with pytest.raises(ValueError, match=r"\[out_of_range_int4\]"):
        pack_compressed_tensors_int4_lsb(bad_q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_dequant_bitwise_equal_to_fp32_ref() -> None:
    torch.manual_seed(0)
    # 1. 128x128 block FP8 (including ragged non-multiple shape).
    M, N = 300, 520
    q_fp8 = (torch.randn(M, N, device="cuda") * 2.0).to(torch.float8_e4m3fn)
    block_scales = torch.rand((3, 5), device="cuda", dtype=torch.float32) + 0.05
    got_fp8 = dequantize_block128_fp8(q_fp8, block_scales, block_size=128)
    ref_fp8 = dequantize_block128_fp8_ref(q_fp8.cpu(), block_scales.cpu(), block_size=128)
    assert torch.equal(got_fp8.cpu(), ref_fp8)

    # 2. Group-128 INT4 LSB-first (symmetric and asymmetric zero-point).
    rows, K = 64, 1536
    q_u4 = torch.randint(0, 16, (rows, K), device="cuda", dtype=torch.int32)
    packed = pack_compressed_tensors_int4_lsb(q_u4)
    g_scales = torch.rand((rows, K // 128), device="cuda", dtype=torch.float32) + 0.01
    zp = torch.randint(0, 16, (rows, K // 128), device="cuda", dtype=torch.float32)

    got_sym = dequantize_group128_int4(packed, g_scales, None, group_size=128)
    ref_sym = dequantize_group128_int4_ref(packed.cpu(), g_scales.cpu(), None, group_size=128)
    assert torch.equal(got_sym.cpu(), ref_sym)

    got_asym = dequantize_group128_int4(packed, g_scales, zp, group_size=128)
    ref_asym = dequantize_group128_int4_ref(packed.cpu(), g_scales.cpu(), zp.cpu(), group_size=128)
    assert torch.equal(got_asym.cpu(), ref_asym)

    # 3. Per-token FP8 dequant.
    q_tok = (torch.randn(rows, K, device="cuda") * 1.5).to(torch.float8_e4m3fn)
    r_scales = torch.rand((rows,), device="cuda", dtype=torch.float32) + 0.02
    got_tok = dequantize_per_token_fp8(q_tok, r_scales)
    ref_tok = q_tok.cpu().to(torch.float32) * r_scales.cpu().unsqueeze(-1)
    assert torch.equal(got_tok.cpu(), ref_tok)
